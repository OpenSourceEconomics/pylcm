"""Per-agent evaluation of a gated edge's leg fallback projector.

A leg's fallback projection is an ordinary model function: the solve-side fold
evaluates it at ONE target grid cell's scalar state coordinates, and forward
simulation must evaluate the same function at ONE agent's scalar realized
coordinates. The two then agree by construction, which is the whole point of
building both from the same projection declaration — a household enters its
fallback regime at the state the solved policy priced.

The projection here is deliberately NOT elementwise: it indexes a transfer
table with the target's `health` state and totals that row's components. Such a
function returns one number per household when it is given one household's
scalar state, and one number for the whole population when it is handed the
population's whole state column instead. An elementwise projection cannot tell
those two evaluations apart, so only a non-elementwise one pins the contract.
"""

import gc
import weakref
from dataclasses import replace
from functools import partial

import cloudpickle
import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_array_almost_equal as aaae

from _lcm.certainty_equivalent import LinearExpectation
from _lcm.engine import Regime as EngineRegime
from _lcm.regime_building.collective import NO_ROLE
from _lcm.regime_building.finalize import finalize_regimes
from _lcm.regime_building.processing import process_regimes
from _lcm.regime_building.Q_and_F import (
    EDGE_CHANNELS_ARG,
    EDGE_REF_PARAMS_ARG,
    EDGE_REF_V_ARG,
    evaluate_projected_readers,
)
from _lcm.regime_law import RegimeLaws
from _lcm.simulation.gated_routing import (
    route_gated_edges,
    substitute_gated_edge_continuations,
)
from _lcm.solution.backward_induction import solve
from _lcm.solution.contract import values_not_on_disk
from _lcm.solution.fingerprint import _semantic_fingerprint
from _lcm.typing import PeriodToRegimeToVArr, QualifiedName, RegimeNamesToIds
from _lcm.utils.dispatchers import productmap
from _lcm.utils.functools import get_union_of_args
from _lcm.utils.logging import get_logger
from lcm import (
    AgeRange,
    ByAge,
    DiscreteGrid,
    Gate,
    LinSpacedGrid,
    MemberRoute,
    ProjectedRegimeValue,
    Regime,
    Transition,
    categorical,
)
from lcm.ages import AgeGrid
from lcm.koopmans_aggregation import LinearAggregator
from lcm.transition import StochasticTransition
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    RegimeName,
    ScalarInt,
)
from tests.conftest import (
    DECIMAL_PRECISION,
    bind_laws,
    build_prepared_structure,
)

_BETA = 0.95

# Two periods: the source is active at age 0, its target and fallback from age 1.
_AGES = AgeGrid(start=0, inclusive_stop=2, step="Y")

# Transferable transfer components (housing, pension), one row per health state.
_SETTLEMENT_COMPONENTS = ((1.0, 2.0), (3.0, 4.0))

# What each health state's row totals to, i.e. the transfer the projection
# owes each household: 3.0 for the frail one, 7.0 for the robust one.
_SETTLEMENT_BY_HEALTH = (3.0, 7.0)

# The transfer carried in the fallback regime's slot before the edge is
# routed, so a row the router never writes is visible as such.
_UNWRITTEN_SETTLEMENT = -1.0


@categorical(ordered=True)
class Work:
    """The source regime's single binary action."""

    leisure: ScalarInt  # code 0
    work: ScalarInt  # code 1


@categorical(ordered=False)
class Health:
    """The health status the transfer table is indexed by."""

    frail: ScalarInt  # code 0
    robust: ScalarInt  # code 1


def _prob_one(age: FloatND) -> FloatND:
    return jnp.ones_like(age, dtype=float)


def _next_health(health: DiscreteState) -> DiscreteState:
    """Health carries over into the target regime unchanged."""
    return health


def _utility_source(work: DiscreteAction) -> FloatND:
    """Flow payoff of the source period, flat in the action."""
    return work * 0.0


def _utility_target(health: DiscreteState) -> FloatND:
    """Target payoff; the gate below never opens, so it is never collected."""
    return health * 1.0 + 1.0


def _utility_fallback(transfer: ContinuousState) -> FloatND:
    """`V_fallback(transfer) = transfer`.

    Linear, hence interpolated exactly on the fallback's grid, so the fold's
    `Wbar` under a closed gate IS the coordinate the fold projected — read off
    the solved arrays rather than recomputed by the test.
    """
    return transfer


def _gate_dissolves_everywhere(health: DiscreteState) -> BoolND:
    """A gate that is closed on the whole target grid.

    No health code is negative, so this predicate is false at every cell and
    every household takes the leg's fallback.
    """
    return health < 0


def _transfer_from_health(health: DiscreteState) -> FloatND:
    """Wealth the leaving partner keeps: her health row's components, totalled.

    Written for one household, like every model function — `health` is that
    household's own scalar state and `_SETTLEMENT_COMPONENTS[health]` its own
    row of transferable components, so the total is that household's own
    transfer rather than the population's.
    """
    components = jnp.asarray(_SETTLEMENT_COMPONENTS)
    return jnp.sum(components[health])


def _make_regimes() -> dict[str, Regime]:
    """Source with a dissolution edge, its target, and the leg's fallback."""
    source = Regime(
        states={"health": DiscreteGrid(category_class=Health)},
        state_transitions={"health": _next_health},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={"utility": _utility_source},
    )
    target = Regime(
        states={"health": DiscreteGrid(category_class=Health)},
        functions={"utility": _utility_target},
    )
    fallback = Regime(
        states={"transfer": LinSpacedGrid(start=0.0, stop=10.0, n_points=11)},
        functions={"utility": _utility_fallback},
    )
    return {"src": source, "target": target, "fallback": fallback}


def _laws() -> RegimeLaws:
    """The regimes' laws, bound as `Model(edges=...)` would bind them."""
    return bind_laws(
        {
            "src": Transition(
                law=ByAge(
                    cases={
                        AgeRange(exclusive_stop=1): {
                            "target": StochasticTransition(func=_prob_one)
                        }
                    }
                ),
                gates={
                    "target": Gate(
                        predicate=_gate_dissolves_everywhere,
                        routes={
                            "own": MemberRoute(
                                fallback=ProjectedRegimeValue(
                                    regime="fallback",
                                    projection={"transfer": _transfer_from_health},
                                )
                            )
                        },
                    )
                },
            ),
            "target": None,
            "fallback": None,
        }
    )


def _flat_params() -> frozendict[RegimeName, frozendict[QualifiedName, FloatND]]:
    return frozendict(
        {
            "src": frozendict(
                {"koopmans_aggregator__discount_factor": jnp.asarray(_BETA)}
            ),
            "target": frozendict(),
            "fallback": frozendict(),
        }
    )


def _solve_fixture() -> tuple[
    frozendict[RegimeName, EngineRegime],
    RegimeNamesToIds,
    frozendict[RegimeName, frozendict[QualifiedName, FloatND]],
    PeriodToRegimeToVArr,
]:
    """Process and solve the three regimes, kernel-level."""
    regimes_dict = _make_regimes()
    laws = _laws()
    regime_names_to_ids = frozendict(
        {
            name: jnp.int32(index)
            for index, name in enumerate(("src", "target", "fallback"))
        }
    )
    finalized = finalize_regimes(
        user_regimes=frozendict(regimes_dict),
        derived_categoricals=frozendict(),
        koopmans_aggregator=LinearAggregator(),
        certainty_equivalent=LinearExpectation(),
        laws=laws,
    )
    regimes = process_regimes(
        prepared_structure=build_prepared_structure(
            regime_order=tuple(
                sorted(
                    regime_names_to_ids, key=lambda name: int(regime_names_to_ids[name])
                )
            ),
            user_regimes=finalized,
            laws=laws,
            ages=_AGES,
        ),
        user_regimes=finalized,
        ages=_AGES,
        regime_names_to_ids=regime_names_to_ids,
        enable_jit=False,
    )
    flat_params = _flat_params()
    solution = solve(
        program_fingerprint="test_leg_projector_vmap",
        flat_params=flat_params,
        ages=_AGES,
        regimes=regimes,
        logger=get_logger(log_level="off"),
        enable_jit=False,
    ).value_functions
    assert values_not_on_disk(solution)
    return regimes, regime_names_to_ids, flat_params, solution


def _fold_output(
    *,
    regimes: frozendict[RegimeName, EngineRegime],
    flat_params: frozendict[RegimeName, frozendict[QualifiedName, FloatND]],
    solution: PeriodToRegimeToVArr,
) -> tuple[FloatND, frozendict[RegimeName, frozendict[RegimeName, FloatND]]]:
    """The edge's `Wbar` at the target's own nodes, and the value mappings.

    The substituted leaf holds the edge's operand channels, which the source
    reads at the point it lands on and gates there. A target grid node IS such
    a point, so applying the edge's own combiner at the nodes is that same read.
    """
    base_state_action_spaces = {
        name: regime.solution.state_action_space(regime_params=flat_params[name])
        for name, regime in regimes.items()
    }
    substituted, mappings = substitute_gated_edge_continuations(
        regime=regimes["src"],
        regime_name="src",
        regimes=regimes,
        period=0,
        next_regime_to_V_arr=frozendict(solution[1]),
        base_state_action_spaces=frozendict(base_state_action_spaces),
        period_to_regime_to_V_arr=solution,
        flat_params=flat_params,
    )
    edge = regimes["src"].gated_edges["target"]
    # The engine folds on the target's device, where its declared reads bring
    # every operand; with several devices the regimes' values sit on different
    # ones, so this hand-assembled fold brings its operands there itself.
    (target_device,) = substituted["target"].sharding.device_set
    supplied = jax.device_put(
        {
            **base_state_action_spaces["target"].states,
            **flat_params["src"],
            "period": jnp.int32(1),
            "age": jnp.asarray(_AGES.period_to_age(1)),
        },
        target_device,
    )
    engine_values = {
        **supplied,
        EDGE_REF_V_ARG: jax.device_put(frozendict(solution[1]), target_device),
        EDGE_REF_PARAMS_ARG: jax.device_put(flat_params, target_device),
    }
    edge_fold = edge.fold_at(period=1).combine
    combine = edge_fold.combine
    # A projected reference is read AT one landing point, and a projection is
    # written for one household — its state is that household's own scalar.
    # The source's kernel supplies the point because it already runs per cell;
    # reproducing the fold at every target node therefore means mapping each
    # reader over the target's grid, which is what production's own dispatcher
    # does around it.
    mapped_readers = tuple(
        replace(
            reader,
            reader=productmap(
                func=reader.reader,
                variables=reader.state_args,
                batch_sizes=frozendict.fromkeys(reader.state_args, 0),
            ),
        )
        for reader in edge_fold.projected_readers
    )
    projected = evaluate_projected_readers(
        readers=mapped_readers,
        landing_states=frozendict(
            {
                arg: supplied[arg]
                for reader in edge_fold.projected_readers
                for arg in reader.state_args
            }
        ),
        other_values=frozendict(
            {
                arg: engine_values[arg]
                for reader in edge_fold.projected_readers
                for arg in reader.other_args
            }
        ),
    )
    wbar = combine(
        **{EDGE_CHANNELS_ARG: substituted["target"]},
        **projected,
        **{
            name: supplied[name]
            for name in get_union_of_args(combine)
            if name != EDGE_CHANNELS_ARG and name not in projected
        },
    )
    return wbar, mappings


def test_solve_side_fold_projects_one_transfer_per_health_state() -> None:
    """The fold projects each target grid cell's own transfer.

    With the gate closed on the whole target grid and
    `V_fallback(transfer) = transfer`, the folded `Wbar` at a cell is the
    transfer that cell's health state projects to: 3.0 at `frail`, 7.0 at
    `robust`. A projection collapsed across the grid would report one number
    at both cells, so this also establishes that the fixture discriminates.
    """
    regimes, _ids, flat_params, solution = _solve_fixture()
    wbar, _mappings = _fold_output(
        regimes=regimes, flat_params=flat_params, solution=solution
    )
    aaae(
        np.asarray(wbar)[..., 0],
        np.asarray(_SETTLEMENT_BY_HEALTH),
        decimal=DECIMAL_PRECISION,
    )


def test_router_writes_each_agent_its_own_projected_fallback_state() -> None:
    """Each dissolving household enters the fallback at its own transfer.

    Two households whose realized target health differs project to different
    transfers, and each must be written into the fallback regime's state slot
    with its own — the same coordinate the solve-side fold priced that
    household's dissolution at.
    """
    regimes, regime_names_to_ids, flat_params, solution = _solve_fixture()
    wbar, mappings = _fold_output(
        regimes=regimes, flat_params=flat_params, solution=solution
    )
    next_states = frozendict(
        {
            "target": frozendict(
                {"health": jnp.array([Health.frail, Health.robust], dtype=jnp.int32)}
            ),
            "fallback": frozendict({"transfer": jnp.full((2,), _UNWRITTEN_SETTLEMENT)}),
        }
    )
    states, _routed_ids, _routed_roles, _closed_masks = route_gated_edges(
        # The source is simulated at period 0, so the gate is decided on
        # the value it would enter at period 1.
        fold_period=1,
        regime=regimes["src"],
        same_period_mappings=mappings,
        next_states=next_states,
        regime_names_to_ids=regime_names_to_ids,
        new_agent_regime_ids=jnp.full(
            (2,), regime_names_to_ids["target"], dtype=jnp.int32
        ),
        agents_in_regime=jnp.array([True, True]),
        flat_params=flat_params,
        own_member=jnp.full_like(jnp.array([True, True]), NO_ROLE, dtype=jnp.int32),
        new_own_member=jnp.full_like(jnp.array([True, True]), NO_ROLE, dtype=jnp.int32),
    )
    aaae(
        np.asarray(states["fallback"]["transfer"]),
        np.asarray(wbar)[..., 0],
        decimal=DECIMAL_PRECISION,
    )


def test_router_sends_every_dissolving_household_to_the_fallback_regime() -> None:
    """A closed gate routes both households out of the target regime.

    The transfer equality above is only a statement about the coordinate a
    dissolving household enters with, so the routing decision it presupposes is
    asserted here on its own, exactly.
    """
    regimes, regime_names_to_ids, flat_params, solution = _solve_fixture()
    _wbar, mappings = _fold_output(
        regimes=regimes, flat_params=flat_params, solution=solution
    )
    next_states = frozendict(
        {
            "target": frozendict(
                {"health": jnp.array([Health.frail, Health.robust], dtype=jnp.int32)}
            ),
            "fallback": frozendict({"transfer": jnp.full((2,), _UNWRITTEN_SETTLEMENT)}),
        }
    )
    _states, routed_ids, _routed_roles, _closed_masks = route_gated_edges(
        # The source is simulated at period 0, so the gate is decided on
        # the value it would enter at period 1.
        fold_period=1,
        regime=regimes["src"],
        same_period_mappings=mappings,
        next_states=next_states,
        regime_names_to_ids=regime_names_to_ids,
        new_agent_regime_ids=jnp.full(
            (2,), regime_names_to_ids["target"], dtype=jnp.int32
        ),
        agents_in_regime=jnp.array([True, True]),
        flat_params=flat_params,
        own_member=jnp.full_like(jnp.array([True, True]), NO_ROLE, dtype=jnp.int32),
        new_own_member=jnp.full_like(jnp.array([True, True]), NO_ROLE, dtype=jnp.int32),
    )
    np.testing.assert_array_equal(
        np.asarray(routed_ids),
        np.full((2,), int(regime_names_to_ids["fallback"])),
    )


def _route_both_households(
    *,
    regimes: frozendict[RegimeName, EngineRegime],
    regime_names_to_ids: RegimeNamesToIds,
    flat_params: frozendict[RegimeName, frozendict[QualifiedName, FloatND]],
    mappings: frozendict[RegimeName, frozendict[RegimeName, FloatND]],
) -> None:
    next_states = frozendict(
        {
            "target": frozendict(
                {"health": jnp.array([Health.frail, Health.robust], dtype=jnp.int32)}
            ),
            "fallback": frozendict({"transfer": jnp.full((2,), _UNWRITTEN_SETTLEMENT)}),
        }
    )
    route_gated_edges(
        fold_period=1,
        regime=regimes["src"],
        same_period_mappings=mappings,
        next_states=next_states,
        regime_names_to_ids=regime_names_to_ids,
        new_agent_regime_ids=jnp.full(
            (2,), regime_names_to_ids["target"], dtype=jnp.int32
        ),
        agents_in_regime=jnp.array([True, True]),
        flat_params=flat_params,
        own_member=jnp.full((2,), NO_ROLE, dtype=jnp.int32),
        new_own_member=jnp.full((2,), NO_ROLE, dtype=jnp.int32),
    )


def test_the_edge_owns_its_population_calls_and_releases_them() -> None:
    """The gate's and the leg's compiled calls live on the edge and die with it.

    A second routing over the same population reuses both calls instead of
    compiling them again, and dropping the edge frees them.
    """
    regimes, regime_names_to_ids, flat_params, solution = _solve_fixture()
    _wbar, mappings = _fold_output(
        regimes=regimes, flat_params=flat_params, solution=solution
    )
    edge = regimes["src"].gated_edges["target"]
    identity = (_semantic_fingerprint(edge), hash(edge))
    twin = replace(edge)
    route = partial(
        _route_both_households,
        regimes=regimes,
        regime_names_to_ids=regime_names_to_ids,
        flat_params=flat_params,
        mappings=mappings,
    )
    route()
    built = edge.population_calls.entries
    assert {key[0] for key in built} == {
        edge.simulate_gate_evaluator_at(period=1),
        edge.legs[0].fallback_state_projector,
    }
    route()
    assert edge.population_calls.entries == built
    assert (_semantic_fingerprint(edge), hash(edge)) == (identity)
    assert edge == twin
    assert replace(edge).population_calls.entries == frozendict()
    restored = cloudpickle.loads(cloudpickle.dumps(edge))
    assert restored.population_calls.entries == frozendict()

    released = [weakref.ref(call) for call in built.values()]
    del regimes, edge, route, built, mappings, solution
    gc.collect()
    assert all(ref() is None for ref in released)
