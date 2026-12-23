"""Which allocation a couple with unequal discount factors chooses."""

from itertools import product

import jax.numpy as jnp
import pytest

from lcm import (
    CollectiveUtility,
    DiscreteGrid,
    InitialNodes,
    LinearAggregator,
    Model,
    ParetoObjective,
    PeriodRange,
    Regime,
    categorical,
)
from lcm.typing import (
    BoolND,
    DiscreteAction,
    DiscreteState,
    FloatND,
    Period,
    ScalarInt,
)

_N_PERIODS = 3
_WEALTH = 8
_DISCOUNT_FACTORS = {"f": 0.95, "m": 0.5}


@categorical(ordered=False)
class _RegimeId:
    couple: ScalarInt
    couple_end: ScalarInt


def _utility_f(consumption_f: DiscreteAction) -> FloatND:
    return jnp.sqrt(consumption_f)


def _utility_m(consumption_m: DiscreteAction) -> FloatND:
    return jnp.sqrt(consumption_m)


def _within_budget(
    *,
    wealth: DiscreteState,
    consumption_f: DiscreteAction,
    consumption_m: DiscreteAction,
) -> BoolND:
    return consumption_f + consumption_m <= wealth


def _next_wealth(
    *,
    wealth: DiscreteState,
    consumption_f: DiscreteAction,
    consumption_m: DiscreteAction,
) -> DiscreteState:
    return wealth - consumption_f - consumption_m


def _weight_f(*, period: Period, discount_factor_f: FloatND) -> FloatND:
    return discount_factor_f**period


def _weight_m(*, period: Period, discount_factor_m: FloatND) -> FloatND:
    return discount_factor_m**period


def _objective_at_start(*, drifting_weights: bool) -> float:
    """The sum of both members' lifetime values in period 0 at full wealth."""
    amounts = DiscreteGrid(values=jnp.arange(_WEALTH + 1))
    couple = Regime(
        states={"wealth": amounts},
        state_transitions={"wealth": _next_wealth},
        actions={"consumption_f": amounts, "consumption_m": amounts},
        constraints={"within_budget": _within_budget},
        functions={
            "utility": CollectiveUtility(
                utilities={"f": _utility_f, "m": _utility_m},
                tie_order=("f", "m"),
                objective=ParetoObjective(
                    weights={"f": _weight_f, "m": _weight_m}
                    if drifting_weights
                    else {"f": 1.0, "m": 1.0}
                ),
            )
        },
        koopmans_aggregator={"f": LinearAggregator(), "m": LinearAggregator()},
    )
    model = Model(
        n_periods=_N_PERIODS,
        regimes={
            "couple": couple,
            "couple_end": couple.replace(
                state_transitions={}, koopmans_aggregator=None
            ),
        },
        regime_id_class=_RegimeId,
        initial_nodes=InitialNodes(by_period={0: "couple"}),
        edges={
            "couple": {
                "couple": PeriodRange(exclusive_stop=_N_PERIODS - 2),
                "couple_end": PeriodRange(
                    start=_N_PERIODS - 2, exclusive_stop=_N_PERIODS - 1
                ),
            }
        },
    )
    weight_params = {
        f"discount_factor_{member}": value
        for member, value in _DISCOUNT_FACTORS.items()
    }
    pareto = {"pareto_objective": weight_params} if drifting_weights else {}
    solution = model.solve(
        params={
            "couple": pareto
            | {
                f"koopmans_aggregator_{member}": {"discount_factor": value}
                for member, value in _DISCOUNT_FACTORS.items()
            },
            "couple_end": pareto,
        },
        log_level="off",
    )
    return float(solution.values[0]["couple"][_WEALTH].sum())


def _committed_optimum() -> float:
    """The best plan for both members' lifetime values, chosen once in period 0."""
    weights = [
        discount_factor**period
        for discount_factor in _DISCOUNT_FACTORS.values()
        for period in range(_N_PERIODS)
    ]
    return max(
        sum(w * c**0.5 for w, c in zip(weights, plan, strict=True))
        for plan in product(range(_WEALTH + 1), repeat=len(weights))
        if sum(plan) == _WEALTH
    )


def test_weights_that_drift_with_the_discount_factors_give_the_committed_plan() -> None:
    """The couple carries out the plan that is best in period 0."""
    assert _objective_at_start(drifting_weights=True) == pytest.approx(
        _committed_optimum(), rel=1e-6
    )


def test_constant_weights_fall_short_of_the_committed_plan() -> None:
    """The couple decides anew each period and does not reach the best plan."""
    assert _objective_at_start(drifting_weights=False) < _committed_optimum() - 1e-3
