"""Checks of the transition laws reuse their compiled programs across solves."""

import jax.numpy as jnp

from lcm import (
    DiscreteGrid,
    InitialNodes,
    JointTransition,
    Model,
    PeriodRange,
    Regime,
    categorical,
)
from lcm.typing import DiscreteState, FloatND, IntND, ScalarInt

_N_PERIODS = 5
_N_STATES = 4


@categorical(ordered=False)
class _RegimeId:
    active: ScalarInt
    done: ScalarInt


def _utility(x: DiscreteState) -> FloatND:
    return 1.0 * x


def _support() -> frozendict[str, IntND]:
    return frozendict(jump=jnp.arange(2))


def _probabilities(chance: FloatND) -> FloatND:
    return jnp.stack([1.0 - chance, chance])


def test_a_second_solve_does_not_trace_the_law_of_a_joint_draw_again() -> None:
    """New parameter values run through the checks that the first solve compiled."""
    traces = []

    def next_x(*, draw: frozendict[str, IntND], x: DiscreteState) -> DiscreteState:
        traces.append(None)
        return jnp.minimum(x + draw["jump"], _N_STATES - 1).astype(jnp.int32)

    grid = DiscreteGrid(values=jnp.arange(_N_STATES))
    draw = JointTransition(
        support_size=2,
        support=_support,
        probabilities=_probabilities,
        outputs={"x": next_x},
    )
    model = Model(
        n_periods=_N_PERIODS,
        regimes={
            "active": Regime(
                states={"x": grid},
                functions={"utility": _utility},
                joint_transitions={
                    "active": {"draw": draw},
                    "done": {"draw": draw},
                },
            ),
            "done": Regime(states={"x": grid}, functions={"utility": _utility}),
        },
        regime_id_class=_RegimeId,
        initial_nodes=InitialNodes(by_period={0: "active"}),
        edges={
            "active": {
                "active": PeriodRange(exclusive_stop=_N_PERIODS - 2),
                "done": PeriodRange(
                    start=_N_PERIODS - 2, exclusive_stop=_N_PERIODS - 1
                ),
            }
        },
    )

    model.solve(params={"discount_factor": 0.9, "chance": 0.5}, log_level="off")
    n_traces_of_first_solve = len(traces)
    model.solve(params={"discount_factor": 0.9, "chance": 0.4}, log_level="off")

    assert n_traces_of_first_solve > 0
    assert len(traces) == n_traces_of_first_solve
