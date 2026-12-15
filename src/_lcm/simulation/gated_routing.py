"""Forward-simulation value router for gated edges.

The forward-simulation counterpart to the solve-side gated-edge fold
(`_lcm.regime_building.gated_edges`). pylcm's forward simulation recomputes
argmaxes against the stored solution rather than storing policies; a source
regime with gated edges needs two things this module provides, both
built from the ALREADY-SOLVED next-period arrays (no new solve-time work):

1. **Value substitution** (`substitute_gated_edge_continuations`) — exactly
   mirrors the solve-side kernel's `_with_edge_substitution`: a source's
   OWN action choice this period must be informed by the gated continuation
   `Wbar`, not the target's raw (ungated) value, or the simulated argmax
   would systematically differ from the one the solved V embeds.
2. **Regime routing** (`route_gated_edges`) — genuinely new relative to
   solve: forward simulation must decide, for each REALIZED agent, which
   regime it actually occupies next period and with what states. The gate is
   RECOMPUTED at the agent's candidate target-state draw
   (the states `calculate_next_states` already computed for the target via
   the source's ordinary regime law — a gated edge's target is
   always ALSO an ordinary Markov transition target, so those candidate
   states already exist): the SAME predicate the solve-side fold uses is
   re-applied at that realized point — never by interpolating the fold's baked boolean
   `gate` array and thresholding the interpolated float, which does not
   commute with a nonlinear predicate (see `_lcm.regime_building.gated_edges
   .get_edge_simulate_gate_evaluator`'s docstring for the full rationale).
   The agent is routed to the target when the recomputed gate is open,
   or to a leg's FALLBACK regime when closed; the non-taken branch's
   coordinates are discarded.

**Scope fence: one agent row stays one agent row.** A COLLECTIVE
source's gated edge (e.g. a married couple's dissolution edge) declares one
leg per member, each with its OWN fallback regime (wife -> her own
single regime, husband -> his). pylcm's forward simulation is a single
fixed-size population pass: one agent ROW cannot occupy two regimes at
once, so a dissolution does NOT split a row into two independently tracked
rows. That splitting behaviour — LINKED mode, in which both partners
are separately tracked rows that unlink from each other on dissolution — is
not available; it would be a future engine feature.

What this router does implement, faithfully and tested, is SYNTHETIC mode:
it recomputes the gate at the realized state, computes EVERY leg's own
fallback state coordinates via each leg's `fallback_state_projector` and
writes each into its OWN fallback regime's per-agent state slot (so a
dissolving couple's row-level record of "what regime and state would each
partner have started at" is complete and correct for every member),
and then picks ONE of them as the row's OWN continuing regime membership:
the leg whose `source_member` is the role THAT ROW carries. The role
is per agent — seeded in the initial conditions, and set from the branch
each gated edge actually takes — so one population may hold wives and
husbands side by side, each following her or his own dissolution path. What
stays synthetic is the partner: a dissolution writes every leg's fallback
coordinates but continues only the row's own, so the partner's regime and
states are imputed rather than tracked as a row of its own. Two separately tracked
rows that must unlink into each other on dissolution are what LINKED mode
would add.

**Absent: a generic between-period state-reassignment hook.** A collective
lifecycle model may want to rewrite designated state components between
simulated periods from auxiliaries that only simulation tracks — children
ageing out of the household, say. This router offers no such callback. The
row-splitting fence above is the piece that actually blocks a faithful
full-scale collective simulate, and a GENERIC reassignment-hook API
designed in isolation — without a second, independent consumer to validate
its shape against — risks guessing wrong about what such a hook needs (e.g.
whether the externally tracked auxiliary is itself subject to the same
row-per-couple vs. row-per-member question the fence above raises).
Adding one waits on the row-reallocation question being settled; a
particular study's child-age bookkeeping belongs in that study's
replication code either way, not in this generic engine layer.
"""

from collections.abc import Callable
from functools import partial
from inspect import signature
from typing import TypeIs, cast
from weakref import WeakKeyDictionary

import jax
import jax.numpy as jnp
from dags.tree import tree_path_from_qname

from _lcm.engine import Regime, StateActionSpace
from _lcm.params.edges import (
    edge_params,
    edge_user_path,
    regime_kernel_params,
    user_path,
)
from _lcm.regime_building.collective import role_code
from _lcm.regime_building.gated_edges import (
    SOURCE_PARAMS,
    TARGET_PARAMS,
    EdgeArgProvenance,
    ResolvedMemberRoute,
    bind_edge_period_context,
    build_reference_params_mapping_for_fold,
    build_same_period_mapping_for_fold,
    edge_may_fold_at_period,
)
from _lcm.regime_building.Q_and_F import SAME_PERIOD_V_ARG
from _lcm.simulation.operand_placement import place_simulation_arguments
from _lcm.simulation.output_types import (
    is_nested_mapping_of,
    mapping_of,
    nested_mapping_of,
)
from _lcm.simulation.transitions import _advance_states_for_agents
from _lcm.simulation.value_placement import simulation_value_sharding
from _lcm.solution.backward_induction import (
    FoldAge,
    _evaluate_edge_fold,
    _states_for_period,
)
from _lcm.typing import (
    ArrayTree,
    FlatParams,
    ParamsLeaf,
    PeriodToRegimeToVArr,
    PytreeValue,
    RegimeName,
    RegimeNamesToIds,
    StatesPerRegime,
)
from lcm.typing import (
    Bool1D,
    ContinuousState,
    DiscreteState,
    Float1D,
    FloatND,
    Int1D,
    ReferenceName,
    StateName,
)

# One gated edge's route delta: the rows its gate turned away under `"closed"`,
# and every leg's projected fallback states under `"projected"`.
type GatedRouteDelta = frozendict[
    str, Bool1D | frozendict[RegimeName, frozendict[StateName, Float1D | Int1D]]
]

# What a call-local residency observer receives: the substituted continuation
# values under `"next_values"` and the same-period fold mappings under
# `"same_period_mappings"`, whichever are live.
type DerivedResidency = frozendict[
    str,
    frozendict[RegimeName, FloatND]
    | frozendict[RegimeName, frozendict[RegimeName, FloatND]],
]

# An edge callable the router maps over a population: a gate evaluator or a
# fallback-state projector, called with keyword arguments.
type _EdgeCallable = Callable[..., ArrayTree]

# A population call: the per-agent and the shared keyword pools, positionally.
type _PopulationArguments = frozendict[ReferenceName, PytreeValue]
type _PopulationCall = Callable[
    [_PopulationArguments, _PopulationArguments],
    ArrayTree,
]


def simulation_gate_fold(
    *,
    regime: Regime,
    regime_name: RegimeName,
    regimes: frozendict[RegimeName, Regime],
    period: int,
    next_regime_to_V_arr: frozendict[RegimeName, FloatND],
    base_state_action_spaces: frozendict[RegimeName, StateActionSpace],
    target_states_by_target: frozendict[
        RegimeName, frozendict[str, ContinuousState | DiscreteState]
    ]
    | None = None,
    edge_values: frozendict[RegimeName, frozendict[RegimeName, FloatND]],
    flat_params: FlatParams,
    fold_age: FoldAge = None,
    agent_devices: tuple[jax.Device, ...] = (),
    on_derived: Callable[[DerivedResidency], None] | None = None,
) -> frozendict[RegimeName, FloatND]:
    """Fold raw, already-acquired V at its declared paths.

    The fold's float interpolation mapping is temporary. An optional call-local
    observer receives replacement snapshots of derived residency, then only the
    substituted values once the fold is ready. Without that observer the usual
    whole-unit commit barrier owns readiness, preserving asynchronous dispatch.
    """
    landing_values = {
        reference: array
        for references in edge_values.values()
        for reference, array in references.items()
    }
    substituted, mappings = substitute_gated_edge_continuations(
        regime=regime,
        regime_name=regime_name,
        regimes=regimes,
        period=period,
        next_regime_to_V_arr=next_regime_to_V_arr,
        base_state_action_spaces=base_state_action_spaces,
        target_states_by_target=target_states_by_target,
        period_to_regime_to_V_arr=frozendict({period + 1: frozendict(landing_values)}),
        flat_params=flat_params,
        fold_age=fold_age,
        agent_devices=agent_devices,
        on_derived=on_derived,
    )
    if on_derived is not None:
        jax.block_until_ready(substituted)
        del mappings
        on_derived(frozendict({"next_values": substituted}))
    return substituted


def simulation_gate_route(
    *,
    regime: Regime,
    fold_period: int,
    edge_values: frozendict[RegimeName, frozendict[RegimeName, FloatND]],
    next_states: StatesPerRegime,
    regime_names_to_ids: RegimeNamesToIds,
    new_agent_regime_ids: Int1D,
    agents_in_regime: Bool1D,
    flat_params: FlatParams,
    own_member: Int1D,
    new_own_member: Int1D,
    fold_age: FoldAge = None,
    agent_devices: tuple[jax.Device, ...] = (),
    agent_width: int | None = None,
    on_derived: Callable[[DerivedResidency], None] | None = None,
) -> tuple[StatesPerRegime, Int1D, Int1D, frozendict[RegimeName, Bool1D]]:
    """Route from raw V, reusing its owned destination copies.

    The observer sees replacement mapping snapshots, then an empty snapshot
    after all route outputs are ready; no callback or mapping is cached here.
    """
    mappings: dict[RegimeName, frozendict[RegimeName, FloatND]] = {}
    for target, edge in regime.gated_edges.items():
        if target not in edge_values:
            continue
        mappings[target] = build_same_period_mapping_for_fold(
            edge=edge,
            period_solution=edge_values[target],
        )
        if on_derived is not None:
            on_derived(frozendict({"same_period_mappings": frozendict(mappings)}))
    outputs = route_gated_edges(
        regime=regime,
        fold_period=fold_period,
        same_period_mappings=frozendict(mappings),
        next_states=next_states,
        regime_names_to_ids=regime_names_to_ids,
        new_agent_regime_ids=new_agent_regime_ids,
        agents_in_regime=agents_in_regime,
        flat_params=flat_params,
        own_member=own_member,
        new_own_member=new_own_member,
        fold_age=fold_age,
        agent_devices=agent_devices,
        agent_width=agent_width,
    )
    if on_derived is not None:
        jax.block_until_ready(outputs)
        mappings.clear()
        on_derived(frozendict())
    return outputs


def gated_route_candidates[T](
    *, regime: Regime, next_states: frozendict[RegimeName, T]
) -> frozendict[RegimeName, T]:
    """Retain only target candidates and fallback carriers read by gated routing."""
    names = {
        name
        for target, edge in regime.gated_edges.items()
        for name in (target, *(leg.realized_fallback.regime for leg in edge.legs))
    }
    return frozendict({name: next_states[name] for name in names})


def simulation_gate_route_delta(
    *,
    regime: Regime,
    fold_period: int,
    edge_values: frozendict[RegimeName, frozendict[RegimeName, FloatND]],
    candidate_states: StatesPerRegime,
    regime_names_to_ids: RegimeNamesToIds,
    new_agent_regime_ids: Int1D,
    agents_in_regime: Bool1D,
    flat_params: FlatParams,
    own_member: Int1D,
    new_own_member: Int1D,
    fold_age: FoldAge = None,
    agent_width: int | None = None,
) -> tuple[frozendict[RegimeName, GatedRouteDelta], Int1D, Int1D]:
    """Publish fixed-shape route deltas instead of a duplicate state carrier."""
    routed, routed_ids, routed_roles, closed_masks = simulation_gate_route(
        regime=regime,
        fold_period=fold_period,
        edge_values=edge_values,
        next_states=candidate_states,
        regime_names_to_ids=regime_names_to_ids,
        new_agent_regime_ids=new_agent_regime_ids,
        agents_in_regime=agents_in_regime,
        flat_params=flat_params,
        own_member=own_member,
        new_own_member=new_own_member,
        fold_age=fold_age,
        agent_width=agent_width,
    )
    delta: dict[RegimeName, GatedRouteDelta] = {}
    for target, edge in regime.gated_edges.items():
        if target not in edge_values:
            continue
        delta[target] = frozendict(
            {
                "closed": closed_masks[target],
                "projected": frozendict(
                    {
                        leg.realized_fallback.regime: routed[
                            leg.realized_fallback.regime
                        ]
                        for leg in edge.legs
                    }
                ),
            }
        )
    return frozendict(delta), routed_ids, routed_roles


def gated_route_delta(value: PytreeValue) -> frozendict[RegimeName, GatedRouteDelta]:
    """Return a gate route program's published delta, checked entry by entry."""
    if not _is_gated_route_delta(value):
        msg = (
            "A gate route must publish a frozendict of closed masks and projected "
            f"states per target regime, got {type(value).__name__}."
        )
        raise TypeError(msg)
    return value


def _is_gated_route_delta(
    value: PytreeValue,
) -> TypeIs[frozendict[RegimeName, GatedRouteDelta]]:
    return isinstance(value, frozendict) and all(
        isinstance(target, str)
        and isinstance(edge, frozendict)
        and isinstance(edge.get("closed"), jax.Array)
        and is_nested_mapping_of(edge.get("projected"), leaf=jax.Array)
        for target, edge in value.items()
    )


def commit_gated_route_delta(
    *,
    delta: frozendict[RegimeName, GatedRouteDelta],
    next_states: StatesPerRegime,
) -> StatesPerRegime:
    """Merge every profiled fallback projection into the existing carrier."""
    result = {name: dict(states) for name, states in next_states.items()}
    for edge_delta in delta.values():
        closed = cast("Bool1D", edge_delta["closed"])
        projected_rows = nested_mapping_of(edge_delta["projected"], leaf=jax.Array)
        for fallback, projected in projected_rows.items():
            result[fallback] = {
                state: jnp.where(closed, projected[state], old)
                for state, old in result[fallback].items()
            }
    return frozendict({name: frozendict(states) for name, states in result.items()})


def substitute_gated_edge_continuations(
    *,
    regime: Regime,
    regime_name: RegimeName,
    regimes: frozendict[RegimeName, Regime],
    period: int,
    next_regime_to_V_arr: frozendict[RegimeName, FloatND],
    base_state_action_spaces: frozendict[RegimeName, StateActionSpace],
    target_states_by_target: frozendict[
        RegimeName, frozendict[str, ContinuousState | DiscreteState]
    ]
    | None = None,
    period_to_regime_to_V_arr: PeriodToRegimeToVArr,
    flat_params: FlatParams,
    fold_age: FoldAge = None,
    agent_devices: tuple[jax.Device, ...] = (),
    on_derived: Callable[[DerivedResidency], None] | None = None,
) -> tuple[
    frozendict[RegimeName, FloatND],
    frozendict[RegimeName, frozendict[RegimeName, FloatND]],
]:
    """Substitute each declared edge's `Wbar` for the raw target V.

    A no-op (returns `next_regime_to_V_arr` unchanged and no same-period
    mappings) when `regime` declares no `gated_edges` — the default
    simulate path is untouched.

    `period_to_regime_to_V_arr` is the
    SPARSE per-period solution `backward_induction.solve` returns (only the
    regimes actually active — i.e. solved — in that period; see
    `solution[period] = frozendict(period_solution)` there). A
    REPEATING edge (the source active over a range of ages, not just a
    single "one-shot" period) folds at every period it is active, including
    the source's own last active period — whose `period + 1` may not include
    the target at all, e.g. a self-looping edge whose target IS the source,
    past the last period at which the source is solved.

    Whether each edge fires is `edge_may_fold_at_period`'s answer, the same
    one backward induction's roll consults. A target not solved at
    `period + 1` skips (no substitution, no gate) — a one-shot edge's target
    is always present there, that being the point of a one-shot edge. A
    reference regime (a leg's `fallback`) missing
    while the target is present is rejected rather than silently falling back
    to the raw (ungated) target V, which would leave the edge's routing
    undetectably disabled. Backward induction tolerates that same absence at
    a period whose `Wbar` no source reads; this call site never can, because
    the source reading it is the very regime being simulated at `period`.

    The fold lands on the target regime's grid at the period whose value it
    folds, `period + 1`. For a target carrying an `AgeSpecializedGrid` state
    that grid moves with age while keeping its number of nodes, so the
    representative axis of `base_state_action_spaces` has the right shape at
    every period and the wrong nodes at all but one: gate and projection would
    be evaluated at coordinates the target was never solved on, and every
    shape check would still pass. `_states_for_period` overrides the
    age-varying axes with period `t + 1`'s nodes, exactly as backward
    induction does for its own fold.

    Args:
        regime: The source regime declaring the edges.
        regime_name: Name of the source regime.
        regimes: Every regime, for the target's own period-`t + 1` state axes.
        period: The source's period; the fold reads `period + 1`'s arrays.
        next_regime_to_V_arr: The continuation values the source's decision
            reads, whose edge targets are substituted.
        base_state_action_spaces: Every regime's params-completed state-action
            space.
        period_to_regime_to_V_arr: Value arrays per period and regime.
        flat_params: Model parameters for all regimes.
        fold_age: Age corresponding to `period + 1`, supplied only to edge
            callables that declare `age`.

    Raises:
        ModelInitializationError: A declared edge's target is solved at
            `period + 1` but one or more of its reference regimes
            (fallbacks) are not.

    Returns:
        Tuple `(substituted_next_regime_to_V_arr, same_period_mappings)` —
        the first has every declared edge target's slot replaced by `Wbar`
        (for edges that fired this period); the second maps target regime
        name to the SAME same-period value mapping the fold itself was
        evaluated on (target V and every reference regime's V —
        `build_same_period_mapping_for_fold`'s output), whose keys tell
        `route_gated_edges` which edges fired.
    """
    if not regime.gated_edges:
        return frozendict(next_regime_to_V_arr), frozendict({})
    next_period_V = period_to_regime_to_V_arr.get(period + 1, frozendict({}))
    substituted = dict(next_regime_to_V_arr)
    same_period_mappings: dict[RegimeName, frozendict[RegimeName, FloatND]] = {}
    for target_name, edge in regime.gated_edges.items():
        if not edge_may_fold_at_period(
            edge=edge,
            source_name=regime_name,
            fold_period=period + 1,
            solved_regimes=next_period_V,
            # `_simulate_regime_in_period` reaches this only for a regime active
            # at `period`, so the source is always there to read the `period + 1`
            # fold. Backward induction has to ask whether its own consumer exists;
            # here the caller IS that consumer, which is why an unsolved reference
            # can never be the boundary no-op it is on the solve side.
            source_reads_wbar=True,
        ):
            continue
        same_period_mapping = build_same_period_mapping_for_fold(
            edge=edge,
            period_solution=frozendict(next_period_V),
        )
        # Publish the float mapping before the fold can consume it.
        same_period_mappings[target_name] = same_period_mapping
        if on_derived is not None:
            on_derived(
                frozendict(
                    {
                        "same_period_mappings": frozendict(same_period_mappings),
                        "next_values": frozendict(substituted),
                    }
                )
            )
        wbar = _evaluate_edge_fold(
            # The fold compiled for `period + 1` — the period whose arrays it
            # folds, one ahead of the source standing at `period`. The leg
            # fallbacks are interpolated on their own
            # regimes' grids as of that period, which an `AgeSpecializedGrid`
            # moves without changing their shape.
            fold=edge.fold_at(period=period + 1),
            fold_period=period + 1,
            fold_age=fold_age,
            target_states=(
                target_states_by_target[target_name]
                if target_states_by_target is not None
                else _states_for_period(
                    regime=regimes[target_name],
                    state_action_space=base_state_action_spaces[target_name],
                    period=period + 1,
                )
            ),
            same_period_mapping=same_period_mapping,
            source_flat_params=edge_params(flat_params, source=regime_name),
            reference_flat_params=build_reference_params_mapping_for_fold(
                edge=edge, flat_params=flat_params
            ),
            shared_sharding=(
                simulation_value_sharding(
                    stored_sharding=jax.sharding.make_single_device_sharding(
                        agent_devices[0]
                    ),
                    devices=agent_devices,
                )
                if agent_devices
                else None
            ),
        )
        substituted[target_name] = wbar
        # The fold's own boolean `gate` output is deliberately not captured:
        # `route_gated_edges` recomputes the gate itself from this SAME
        # same-period mapping, at the realized candidate state.
        if on_derived is not None:
            on_derived(
                frozendict(
                    {
                        "same_period_mappings": frozendict(same_period_mappings),
                        "next_values": frozendict(substituted),
                    }
                )
            )
    return frozendict(substituted), frozendict(same_period_mappings)


def route_gated_edges(
    *,
    regime: Regime,
    fold_period: int,
    same_period_mappings: frozendict[RegimeName, frozendict[RegimeName, FloatND]],
    next_states: StatesPerRegime,
    regime_names_to_ids: RegimeNamesToIds,
    new_agent_regime_ids: Int1D,
    agents_in_regime: Bool1D,
    flat_params: FlatParams,
    own_member: Int1D,
    new_own_member: Int1D,
    fold_age: FoldAge = None,
    agent_devices: tuple[jax.Device, ...] = (),
    agent_width: int | None = None,
) -> tuple[StatesPerRegime, Int1D, Int1D, frozendict[RegimeName, Bool1D]]:
    """Route each agent through its regime's declared gated edges.

    A no-op (returns the inputs unchanged) when `regime` declares no
    `gated_edges`.

    For each declared edge: RECOMPUTES the gate at the
    candidate target states `calculate_next_states` already computed for the
    target (the source's ordinary regime law always
    structurally reaches a gated edge's target — see module docstring) via
    the edge's own `simulate_gate_evaluator` — which re-applies the SAME
    predicate the solve-side fold uses at that realized point — never by
    interpolating the
    fold's baked boolean `gate` array and thresholding the result, which does
    not commute with a nonlinear predicate (see
    `_lcm.regime_building.gated_edges.get_edge_simulate_gate_evaluator`'s
    docstring). An agent is eligible for the edge when it is
    `agents_in_regime` AND its ORDINARY next-regime draw
    (`new_agent_regime_ids`, snapshotted before any edge is processed)
    selected this edge's target. For each eligible agent the router then:

    - sets its own continuing regime membership to the target (gate open) or
      to its OWN leg's fallback (gate closed) — the leg is the one whose
      `source_member` is the role the row itself carries;
    - sets the role the row carries onward: the leg's `target_member` on
      an open branch, its fallback's `member` on a closed one, and the
      no-role sentinel wherever the destination is a singleton regime;
    - writes every leg's own projected fallback state coordinates into that
      leg's fallback regime, for the eligible agents the gate TURNED AWAY
      only. A gate-open row continues in the target and enters no fallback
      regime, so its fallback state slots keep the values they held.

    A row whose ordinary draw selected a different regime — this edge's
    target was never reached — keeps that draw untouched by this edge: this
    is also what makes several gated edges declared on one source
    order-independent, since each edge's eligibility is decided from the same
    pre-loop snapshot rather than from the (successively overwritten) routing
    result of an earlier-processed edge.

    Args:
        fold_period: The period whose value arrays `same_period_mappings`
            holds, i.e. the source's `period + 1` — one AHEAD of the period
            the source is being simulated in, because the gate is decided on
            the state the agent would enter next period. It selects the
            edge's gate evaluator compiled for that period.
        fold_age: Age corresponding to `fold_period`, supplied only to edge
            callables that declare `age`.
        own_member: Each agent's role THIS period, as a code in the
            model's role vocabulary, or the no-role sentinel for an agent
            occupying none. A collective source's legs carry roles, so this is
            what decides which leg a row follows — the wife's fallback for her,
            the husband's for him, in one cohort.
        new_own_member: The next period's roles as accumulated by the
            regimes already routed this period, written into for the agents
            this edge moves. Mirrors `new_agent_regime_ids`: one array is
            filled in regime by regime, so a later regime never resets an
            earlier one's rows.

    Returns:
        Routed states, regime IDs, roles, and the actual closed-branch mask
        for each evaluated edge. Regime-ID equality does not identify a branch.
    """
    if not regime.gated_edges:
        return (
            next_states,
            new_agent_regime_ids,
            new_own_member,
            frozendict({}),
        )

    # An IMMUTABLE snapshot of the ordinary (gate-blind) draw, taken
    # BEFORE the edge loop below ever writes into `routed_ids`. Each edge's
    # mask below reads THIS snapshot, never the successively-updated
    # `routed_ids` — so which rows an edge is even eligible to touch does not
    # depend on what an EARLIER-processed edge did, making multiple edges
    # declaration-order-independent (see the routing-mask comment below).
    ordinary_draw_ids = new_agent_regime_ids

    closed_masks: dict[RegimeName, Bool1D] = {}
    states = next_states
    routed_ids = new_agent_regime_ids
    routed_roles = new_own_member
    role_ids = regime.member_names_to_ids
    for target_name, edge in regime.gated_edges.items():
        # `same_period_mappings` only carries
        # an entry for a target `substitute_gated_edge_continuations`
        # actually folded this period — absent for a REPEATING edge's target
        # that is not itself solved at `period + 1` (e.g. a self-looping
        # edge past the last period at which the source is solved; see that
        # function's docstring). The edge cannot possibly gate into a target
        # that does not exist next period, so it is a no-op here too: the ordinary
        # (ungated) transition draw and candidate states already computed
        # upstream stand, unrouted and unoverridden. Byte-identical for
        # every one-shot edge, whose target is always present at
        # `period + 1`.
        if target_name not in same_period_mappings:
            continue
        candidate_target_states = next_states[target_name]

        # Recompute the gate at the realized candidate state, instead of
        # interpolating the fold's baked boolean `gate` array and thresholding
        # it. Every param the evaluator needs is bound from the regime that
        # OWNS it, as recorded argument by argument in the evaluator's
        # published `arg_provenance`.
        simulate_gate_evaluator = edge.simulate_gate_evaluator_at(period=fold_period)
        gate_bool = jnp.asarray(
            _call_vmapped_with_accepted_kwargs(
                func=simulate_gate_evaluator,
                batched_kwargs=candidate_target_states,
                static_kwargs=frozendict(
                    {
                        **bind_provenance_params(
                            provenance=simulate_gate_evaluator.arg_provenance,  # ty: ignore[missing-attribute]
                            flat_params=flat_params,
                            source_name=regime.name,
                            target_name=target_name,
                        ),
                        **bind_edge_period_context(
                            func=simulate_gate_evaluator,
                            fold_period=fold_period,
                            fold_age=fold_age,
                        ),
                    }
                ),
                # A stateless target leaves `batched_kwargs` empty; `vmap`
                # cannot infer a batch size from nothing.
                axis_size=int(agents_in_regime.shape[0]),
                agent_devices=agent_devices,
                agent_width=agent_width,
            )
        )

        target_id = regime_names_to_ids[target_name]
        # Only a row whose ORDINARY draw actually selected THIS
        # edge's target is eligible for this edge's gate at all — a row
        # whose ordinary draw picked some other (edge-unrelated, or another
        # edge's target) regime must keep that draw untouched, not be
        # force-routed through a gate it never reached. Reading the
        # immutable `ordinary_draw_ids` snapshot (not `routed_ids`) is what
        # makes multiple edges from one source order-independent: each
        # edge's eligibility is decided from the SAME pre-loop draw,
        # regardless of what an earlier edge in this loop already wrote.
        edge_mask = agents_in_regime & (ordinary_draw_ids == target_id)

        legs = edge.legs
        # Which leg a row follows is the row's own business: the wife's
        # fallback for her, the husband's for his, in one cohort. A singleton
        # source's sole leg carries no role and answers for every row.
        own_fallback_id, open_role, closed_role = _per_row_leg_outcomes(
            legs=legs,
            own_member=own_member,
            regime_names_to_ids=regime_names_to_ids,
            role_ids=role_ids,
        )
        candidate_id = jnp.where(gate_bool, target_id, own_fallback_id)
        routed_ids = jnp.where(edge_mask, candidate_id, routed_ids)
        candidate_role = jnp.where(gate_bool, open_role, closed_role)
        routed_roles = jnp.where(edge_mask, candidate_role, routed_roles)

        # The rows this edge sends into a leg's fallback regime: eligible for
        # the edge AND turned away by the gate. A row whose gate OPENED
        # continues in the target regime and dissolves into nothing, so no
        # leg's projected coordinates belong in its record — its fallback
        # slots keep whatever they held. Making the write itself gated keeps
        # that invariant local, rather than resting on a later regime-draw
        # overwrite that never reaches the state slots.
        dissolving_mask = edge_mask & jnp.logical_not(gate_bool)
        closed_masks[target_name] = dissolving_mask

        for leg in legs:
            projector = leg.fallback_state_projector
            # The projector's free parameters are bound from the regime
            # that owns them — the SOURCE for a source-declared projection, as
            # recorded in `arg_provenance` — never from the target by merging
            # its params in wholesale. The solve-side fold projects
            # this very coordinate with `flat_params[source]`
            # (`backward_induction._evaluate_edge_fold`), so any other binding
            # writes the row into the right fallback REGIME at a STATE the
            # solved policy never priced, and carries it into the next period.
            projector_provenance = projector.arg_provenance  # ty: ignore[missing-attribute]
            # A projection is an ordinary model function, written for ONE
            # agent's scalar state — the solve-side fold evaluates it at one
            # target grid cell — so the population is mapped over, exactly as the
            # gate evaluator above is. Handing it the whole state column instead
            # agrees only for an elementwise projection; a table lookup
            # (`transfer[health]`) or any other rank-changing read returns one
            # number for the whole cohort.
            fallback_states = mapping_of(
                _call_vmapped_with_accepted_kwargs(
                    func=projector,
                    batched_kwargs=candidate_target_states,
                    static_kwargs=frozendict(
                        {
                            **bind_provenance_params(
                                provenance=projector_provenance,
                                flat_params=flat_params,
                                source_name=regime.name,
                                target_name=target_name,
                            ),
                            **bind_edge_period_context(
                                func=projector,
                                fold_period=fold_period,
                                fold_age=fold_age,
                            ),
                        }
                    ),
                    axis_size=int(agents_in_regime.shape[0]),
                    agent_devices=agent_devices,
                ),
                leaf=jax.Array,
            )
            states = _advance_states_for_agents(
                states_per_regime=states,
                next_states_per_regime=frozendict(
                    {leg.realized_fallback.regime: frozendict(fallback_states)}
                ),
                agent_indices=dissolving_mask,
            )

    return states, routed_ids, routed_roles, frozendict(closed_masks)


def _per_row_leg_outcomes(
    *,
    legs: tuple[ResolvedMemberRoute, ...],
    own_member: Int1D,
    regime_names_to_ids: RegimeNamesToIds,
    role_ids: frozendict[str, int],
) -> tuple[Int1D, Int1D, Int1D]:
    """Read each row's own leg and both of that leg's complete destinations.

    A leg owns four facts about where its rows go — the open branch's regime
    and role, and the closed branch's — and all four have to travel together:
    routing a row to the right regime while leaving it carrying the role it had
    in the regime it just left makes its next dissolution follow the wrong
    partner's leg.

    A singleton source declares one role-less leg, which answers for every row.

    Args:
        legs: The edge's resolved legs, in source member order.
        own_member: Each agent's role code.
        regime_names_to_ids: Immutable mapping of regime names to codes.
        role_ids: The model's role vocabulary.

    Returns:
        Tuple of each agent's closed-branch regime id, its open-branch role,
        and its closed-branch role.
    """
    first = legs[0]
    fallback_id = jnp.full_like(
        own_member, regime_names_to_ids[first.realized_fallback.regime]
    )
    open_role = jnp.full_like(
        own_member, _role_code(name=first.target_member, role_ids=role_ids)
    )
    closed_role = jnp.full_like(
        own_member,
        _role_code(name=first.realized_fallback.member, role_ids=role_ids),
    )
    for leg in legs[1:]:
        mine = own_member == _role_code(name=leg.source_member, role_ids=role_ids)
        fallback_id = jnp.where(
            mine, regime_names_to_ids[leg.realized_fallback.regime], fallback_id
        )
        open_role = jnp.where(
            mine,
            _role_code(name=leg.target_member, role_ids=role_ids),
            open_role,
        )
        closed_role = jnp.where(
            mine,
            _role_code(name=leg.realized_fallback.member, role_ids=role_ids),
            closed_role,
        )
    return fallback_id, open_role, closed_role


def bind_provenance_params(
    *,
    provenance: EdgeArgProvenance,
    flat_params: FlatParams,
    source_name: RegimeName,
    target_name: RegimeName,
) -> frozendict[ReferenceName, ParamsLeaf]:
    """Bind an edge callable's params, each from the namespace that OWNS it.

    The router holds every regime's flat params and the realized candidate
    target states; `provenance` (published by the callable's builder in
    `_lcm.regime_building.gated_edges`) is what says which of them resolves a
    given argument. A source parameter is a slot of the source's edges,
    `flat_params["edges"][source]`; a target parameter is the target regime's
    own. Both merge orders of two name-filtered dicts are wrong — one
    keyword cannot carry two regimes' identically named arrays, and the target
    and the source genuinely can contribute the same qname (`x__points` for a
    state `x` on a runtime irregular grid, in both regimes) — so nothing is
    merged here: each exposed leaf is looked up in exactly one namespace.

    Raises:
        KeyError: A namespace does not carry a qname the callable declares.
    """
    params_of_namespace = {
        SOURCE_PARAMS: edge_params(flat_params, source=source_name),
        TARGET_PARAMS: regime_kernel_params(flat_params, regime_name=target_name),
    }
    bound: dict[ReferenceName, ParamsLeaf] = {}
    for exposed, (namespace, qname) in provenance.params.items():
        namespace_params = params_of_namespace[namespace]
        if qname not in namespace_params:
            where = (
                edge_user_path(source=source_name, key=qname)
                if namespace == SOURCE_PARAMS
                else user_path(path=(target_name, *tree_path_from_qname(qname)))
            )
            msg = (
                f"A gated edge '{source_name}' -> '{target_name}' needs the "
                f"{namespace} parameter {where}, which is not supplied (present: "
                f"{sorted(namespace_params)})."
            )
            raise KeyError(msg)
        bound[exposed] = namespace_params[qname]
    return frozendict(bound)


def _call_vmapped_with_accepted_kwargs(
    *,
    func: _EdgeCallable,
    batched_kwargs: _PopulationArguments,
    static_kwargs: _PopulationArguments,
    axis_size: int,
    agent_devices: tuple[jax.Device, ...] = (),
    agent_width: int | None = None,
) -> ArrayTree:
    """Call a per-agent-scalar `func` over a whole population via `vmap`.

    `func` here is always a `_lcm.regime_building.V.get_V_interpolator`
    product (discrete-index lookup + `map_coordinates` interpolation): it is
    written to be evaluated at a single agent's SCALAR discrete indices and
    continuous coordinates, then `vmap`-ped or `productmap`-ped by its
    caller — the same idiom `_lcm.simulation.transitions
    .calculate_next_states` uses for `regime.simulation.next_state`. Calling
    it directly on whole-population `(n_agents,)` arrays only happens to
    work when the target has zero discrete state axes (`map_coordinates`
    natively batches over query points when `len(coordinates) ==
    input.ndim`); the moment the target has >=1 discrete axis, the discrete
    lookup's fancy indexing collapses those axes into a leading batch
    dimension while leaving the continuous axes trailing, which breaks that
    invariant. `vmap`-ing here makes every call genuinely scalar-per-agent
    for both discrete and continuous axes, which is correct in both cases.

    `batched_kwargs` (mapped over agent axis 0 — e.g. the candidate target
    states) and `static_kwargs` (held fixed across agents — e.g. regime
    params and the raw grid-level array being read) are filtered down to the
    names `func` accepts; on a name collision, `static_kwargs` wins. That
    precedence is safe here: `static_kwargs` carries the provenance-bound
    params, whose exposed names are namespace-qualified and so cannot collide
    with a target state name.

    `axis_size` is REQUIRED, not inferred. A STATELESS gated target (no
    continuous or discrete states of its own — e.g. a terminal scrap-value
    regime) leaves `batched` empty after filtering, and `vmap` cannot infer
    a batch size from zero batched arguments: it raises "vmap wrapped
    function must be passed at least one argument containing an array".
    Passing the population size explicitly makes the stateless case a
    legal broadcast instead of a crash.
    """
    batched, static = split_population_call_args(
        func=func, batched_kwargs=batched_kwargs, static_kwargs=static_kwargs
    )
    if agent_devices:
        placed = place_simulation_arguments(
            arguments=frozendict(
                {
                    **batched,
                    **{
                        name: value
                        for name, value in static.items()
                        if name != SAME_PERIOD_V_ARG
                    },
                }
            ),
            agent_arg_names=tuple(
                name for name in signature(func).parameters if name in batched
            ),
            value_reads=(),
            devices=agent_devices,
        )
        # Value arrays were acquired by the period owner; preserve those exact
        # copies even when their mesh has a different named-axis structure.
        batched = frozendict({name: placed[name] for name in batched})
        static = frozendict(
            {
                name: value if name == SAME_PERIOD_V_ARG else placed[name]
                for name, value in static.items()
            }
        )
    return population_call(func=func, axis_size=axis_size, agent_width=agent_width)(
        batched, static
    )


def split_population_call_args(
    *,
    func: _EdgeCallable,
    batched_kwargs: _PopulationArguments,
    static_kwargs: _PopulationArguments,
) -> tuple[_PopulationArguments, _PopulationArguments]:
    """Filter both kwarg pools down to what `func` accepts, `static` winning.

    JAX distinguishes a dict from a frozendict. Pass two frozen tables to
    the compiled function whether or not we move arrays to another device.
    """
    accepted = _accepted_arg_names(func)
    static = frozendict(
        {name: value for name, value in static_kwargs.items() if name in accepted}
    )
    batched = frozendict(
        {
            name: value
            for name, value in batched_kwargs.items()
            if name in accepted and name not in static
        }
    )
    return batched, static


# What each edge callable was built once and for all with. Weakly keyed, so a
# model's compiled artifacts are released together with the model.
_ACCEPTED_ARG_NAMES: WeakKeyDictionary[_EdgeCallable, frozenset[str]] = (  # noqa: IMM001, IMM004 - cache: process-wide signature memo, filled once per edge callable without a lock
    WeakKeyDictionary()
)
_POPULATION_CALLS: WeakKeyDictionary[  # noqa: IMM001, IMM004 - cache: process-wide compiled population calls, filled with setdefault without a lock
    _EdgeCallable, dict[tuple[int, int | None], _PopulationCall]
] = WeakKeyDictionary()


def _accepted_arg_names(func: _EdgeCallable) -> frozenset[str]:
    """Return the argument names `func` accepts, read off its signature once.

    An edge callable's signature is fixed at model build, while the router asks
    for it once per edge per period per agent chunk.
    """
    accepted = _ACCEPTED_ARG_NAMES.get(func)
    if accepted is None:
        accepted = frozenset(signature(func).parameters)
        _ACCEPTED_ARG_NAMES[func] = accepted
    return accepted


def _role_code(*, name: str | None, role_ids: frozendict[str, int]) -> int:
    """Return the role code of a member name; `NO_ROLE` for a role-less leg.

    The member `"self"` occupies no role either, as `role_code` defines.
    """
    return role_code(name=name, role_ids=role_ids)


def population_call(
    *, func: _EdgeCallable, axis_size: int, agent_width: int | None = None
) -> _PopulationCall:
    """Return `func` mapped over a population of `axis_size` agents, compiled.

    Built ONCE per `(func, axis_size, agent_width)` and reused for every later call.
    Rebuilding it per call would leave the compiled executable unreachable —
    `jax.jit` keys its cache on the wrapped function object, so a fresh
    closure each time recompiles each time — and every period and every
    agent chunk calls the same edge callable again over the same population
    size.

    The per-agent and the shared arguments enter as two POSITIONAL
    arguments, because `in_axes` addresses positional arguments only: a
    keyword argument is always mapped along axis 0, which is exactly what the
    shared arguments (regime params, whole-grid value arrays) must not be.
    Passing them through rather than closing over them is what makes the built
    call reusable across periods, whose params and value arrays differ.

    `jax.jit` wraps the `vmap` rather than the scalar function, so the whole
    population is one compiled executable and one dispatch instead of an
    op-by-op eager traversal per call. Its cache keys on the arguments'
    shapes, dtypes and pytree structure, all of which are properties of the
    model rather than of the period or chunk, so the compilation is paid once.
    """
    per_axis_size = _POPULATION_CALLS.setdefault(func, {})
    key = (axis_size, agent_width)
    call = per_axis_size.get(key)
    if call is None:
        if agent_width is None:
            mapped = jax.vmap(
                partial(_call_one_agent, func=func),
                in_axes=(0, None),
                axis_size=axis_size,
            )
        else:
            mapped = partial(
                _map_agent_tiles,
                func=func,
                agent_width=agent_width,
                axis_size=axis_size,
            )
        call = jax.jit(mapped)
        per_axis_size[key] = call
    return call


# keyword-only-exempt: library-callback=jax.jit
def _map_agent_tiles(
    batched_kwargs: _PopulationArguments,
    shared_kwargs: _PopulationArguments,
    *,
    func: _EdgeCallable,
    agent_width: int,
    axis_size: int,
) -> ArrayTree:
    """Tile stateful rows and preserve explicit extent for stateless rows."""
    if not jax.tree.leaves(batched_kwargs):
        # No mapped input carries N. This is a broadcast of shared/scalar work,
        # not an agent-sized expensive branch hidden behind a mask.
        return jax.vmap(
            partial(_call_one_agent, func=func),
            in_axes=(0, None),
            axis_size=axis_size,
        )(batched_kwargs, shared_kwargs)
    return jax.lax.map(
        partial(_call_one_agent_with_shared, func=func, shared=shared_kwargs),
        batched_kwargs,
        batch_size=agent_width,
    )


# keyword-only-exempt: library-callback=jax.lax.map
def _call_one_agent_with_shared(
    one_agent_kwargs: _PopulationArguments,
    *,
    func: _EdgeCallable,
    shared: _PopulationArguments,
) -> ArrayTree:
    """Invoke one gate evaluator or projector with shared dynamic operands."""
    return func(**one_agent_kwargs, **shared)


# keyword-only-exempt: library-callback=jax.vmap
def _call_one_agent(
    one_agent_kwargs: _PopulationArguments,
    shared_kwargs: _PopulationArguments,
    *,
    func: _EdgeCallable,
) -> ArrayTree:
    """Call `func` for one agent with its own and the shared keyword arguments."""
    return func(**one_agent_kwargs, **shared_kwargs)
