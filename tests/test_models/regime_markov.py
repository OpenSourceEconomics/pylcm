"""Model with StochasticTransition on regime transitions."""

from lcm import (
    AgeGrid,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.regime import Regime as UserRegime
from lcm.typing import (
    ContinuousState,
    DiscreteState,
    FloatND,
    Period,
    ScalarInt,
)


@categorical(ordered=True)
class Health:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class RegimeId:
    alive: ScalarInt
    dead: ScalarInt


def _next_regime_probs(
    *,
    period: Period,
    health: DiscreteState,
    probs_array: FloatND,
) -> FloatND:
    return probs_array[period, health]


def _keep_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _utility(*, wealth: ContinuousState, health: DiscreteState) -> FloatND:
    return wealth + health


def _dead_utility() -> float:
    return 0.0


alive = UserRegime(
    states={
        "wealth": LinSpacedGrid(start=0, stop=100, n_points=5, off_grid="extrapolate"),
        "health": DiscreteGrid(category_class=Health),
    },
    state_transitions={
        "wealth": _keep_wealth,
        "health": fixed_transition("health"),
    },
    functions={"utility": _utility},
)

dead = UserRegime(
    functions={"utility": _dead_utility},
)


# Graph and law of the model: survival at 60 is drawn from `probs_array`.
EDGES = {
    "alive": Transition(
        targets={"alive": 60, "dead": (60, 61)},
        law=StochasticTransition(func=_next_regime_probs),
    ),
}


def get_model() -> Model:
    """Create a model with StochasticTransition on regime transitions."""
    return Model(
        edges=EDGES,
        regimes={"dead": dead, "alive": alive},
        ages=AgeGrid(start=60, inclusive_stop=62, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={60: "alive"},
    )
