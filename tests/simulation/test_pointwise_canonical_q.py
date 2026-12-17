"""Pointwise canonical Q evaluation for off-grid action scoring.

The grid route decides discrete branches by maximizing the canonical
state-action value `Q`. On the action grid that maximization is
`argmax_and_max_Q_over_a`; off the grid a candidate continuous action needs the
*same* `Q` evaluated at one action value per agent.
`regime.simulation.Q_and_F[period]` is that pointwise evaluator: it shares the
model DAG, transitions, constraints, aggregators, params, and next-period value
arrays with the grid maximization, so a value it reports is comparable with the
grid winner's value.
"""

import dataclasses
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.params.edges import regime_kernel_params
from _lcm.simulation.runtime import SimulationRuntime
from _lcm.simulation.simulate import _lookup_values_from_indices
from _lcm.utils.containers import key_by_names, values_in_order
from lcm import (
    AgeGrid,
    DiscreteGrid,
    ExecutionConfig,
    LogSpacedGrid,
    Model,
    categorical,
)
from lcm.regime import Regime as UserRegime
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    FloatND,
    IntND,
    ScalarInt,
)
from tests.envelope_configs import envelope_config
from tests.test_models.deterministic import retirement_only
from tests.test_models.deterministic.dcegm_variants import (
    DCEGM_SOLVER,
    dcegm_retirement,
    get_graph_only_retirement_params,
)

_DISCOUNT_FACTOR = 0.98
_BONUS = 10.0
_EFFORT_COST = 0.57


@categorical(ordered=False)
class BonusChoice:
    skip: ScalarInt
    take: ScalarInt


def _bonus_utility(
    *, consumption: ContinuousAction, take_bonus: DiscreteAction
) -> FloatND:
    return jnp.log(consumption) - _EFFORT_COST * take_bonus


def _bonus_resources(*, wealth: ContinuousState, take_bonus: DiscreteAction) -> FloatND:
    return wealth + _BONUS * take_bonus


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


def _inverse_marginal_utility(marginal_continuation: FloatND) -> FloatND:
    return 1.0 / marginal_continuation


def _bequest_utility(*, wealth: ContinuousState, age: float) -> FloatND:
    return (age / 50.0) * jnp.log(wealth)


def _bonus_model() -> Model:
    solver = dataclasses.replace(DCEGM_SOLVER, envelope=envelope_config("exact"))
    alive = dcegm_retirement.replace(
        solver=solver,
        liquid=dataclasses.replace(dcegm_retirement.liquid, resources="resources"),
        actions={
            "take_bonus": DiscreteGrid(category_class=BonusChoice),
            "consumption": dcegm_retirement.actions["consumption"],
        },
        functions={
            "utility": _bonus_utility,
            "resources": _bonus_resources,
            "savings": _savings,
            "inverse_marginal_utility": _inverse_marginal_utility,
        },
    )
    bequest_dead = UserRegime(
        states={"wealth": LogSpacedGrid(start=0.25, stop=400.0, n_points=400)},
        functions={"utility": _bequest_utility},
    )
    return Model(
        regimes={"retirement": alive, "dead": bequest_dead},
        ages=AgeGrid(start=40, inclusive_stop=50, step="10Y"),
        regime_id_class=retirement_only.RetirementOnlyRegimeId,
        initial_nodes={40: "retirement"},
        # Direct dispatch here carries no live residency context.
        execution_config=ExecutionConfig(device_memory_bytes=None),
        edges={"retirement": {"dead": 40}},
    )


def test_pointwise_canonical_q_at_the_grid_argmax_action_reproduces_its_value() -> None:
    """`Q_and_F` at the grid-argmax action returns that action's grid value.

    The pointwise evaluator and the grid maximization must agree on the value of
    one and the same state-action pair; otherwise an off-grid candidate scored
    pointwise could not be compared with the grid winner.
    """
    model = _bonus_model()
    params = get_graph_only_retirement_params(
        n_periods=2, discount_factor=_DISCOUNT_FACTOR
    )
    period_to_regime_to_V_arr = model.solve(params=params, log_level="debug").values

    regime = model._regimes["retirement"]
    period = 0
    assert model.ages is not None
    age = jnp.asarray(model.ages.period_to_age(period))
    wealth = jnp.asarray([12.0, 37.5, 88.25, 210.0])

    flat_params = regime_kernel_params(
        flat_params=model._process_params(params=params), regime_name="retirement"
    )
    # The flat argmax index is unravelled against the canonical action order
    # (discrete actions first), so the grid mapping must follow that order.
    action_names = regime.solution.state_action_space(
        regime_params=flat_params
    ).action_names
    action_grids = frozendict(
        {
            name: jnp.asarray(regime.simulation.grids[name].to_jax())
            for name in action_names
        }
    )
    next_regime_to_V_arr = frozendict(period_to_regime_to_V_arr[period + 1])

    executor = SimulationRuntime(
        execution=model._execution,
        enable_jit=model.enable_jit,
        agent_devices=(jax.devices()[0],),
    )
    dispatched = executor.dispatch(
        program=regime.simulation.programs.decision[period],
        period=period,
        n_agents=len(wealth),
        arguments=frozendict(
            {
                "wealth": wealth,
                **action_grids,
                "next_regime_to_V_arr": next_regime_to_V_arr,
                **flat_params,
                "period": jnp.int32(period),
                "age": age,
            }
        ),
    )
    grid_indices, grid_values = cast("tuple[IntND, FloatND]", dispatched)
    grid_actions = key_by_names(
        names=action_names,
        values=_lookup_values_from_indices(
            flat_indices=grid_indices,
            grids=values_in_order(mapping=action_grids, names=action_names),
        ),
    )

    pointwise_values, feasible = cast(
        "tuple[FloatND, BoolND]",
        regime.simulation.Q_and_F[period](
            wealth=wealth,
            **grid_actions,
            next_regime_to_V_arr=next_regime_to_V_arr,
            **flat_params,
            period=jnp.int32(period),
            age=age,
        ),
    )

    assert bool(jnp.all(feasible))
    np.testing.assert_allclose(
        np.asarray(pointwise_values), np.asarray(grid_values), rtol=1e-6
    )
