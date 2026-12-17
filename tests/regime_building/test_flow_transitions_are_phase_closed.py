"""The FLOW half of the simulate-phase Q is closed under the simulate phase.

The simulate-phase Q is built from two phase-closed halves:

    flow         = simulate transitions + simulate function pool
    continuation = solve transitions    + solve function pool

The agent acts on its beliefs about the FUTURE and lives in the TRUTH NOW, so the
belief prices only the continuation. `test_perceived_stochastic_transitions.py` pins the
continuation half; this module pins the flow half.

The flow half is observable because a within-period utility may read the stock chosen
this period -- `new_stock`, an ordinary function of this period's states and actions,
which the state law then carries forward (the NEGM service-flow pattern). Both the flow
and the law read that one function, so which POOL resolves it is what the flow's phase
closure decides. Here the continuation is made FLAT in
the state, so E[V] is identical across actions and the argmax is decided purely by the
law the FLOW resolves. That isolates the flow: a build that took the flow's outer
`next_<state>` from the solve bundle chooses the opposite action.
"""

from collections.abc import Mapping

import jax.numpy as jnp
import pandas as pd

from lcm import (
    AgeGrid,
    DeterministicTransition,
    DiscreteGrid,
    Model,
    Phased,
    Regime,
    Transition,
    categorical,
)
from lcm.regime import FunctionEntry, StateTransitionEntry
from lcm.typing import (
    DiscreteAction,
    DiscreteState,
    FloatND,
    FunctionName,
    Period,
    ScalarInt,
    StateName,
)


@categorical(ordered=True)
class Move:
    stay: ScalarInt
    switch: ScalarInt


@categorical(ordered=True)
class Stock:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class RegimeId:
    live: ScalarInt
    last: ScalarInt


def service_flow(
    *, new_stock: FloatND, move: DiscreteAction, stock: DiscreteState
) -> FloatND:
    """Within-period utility reading the CHOSEN stock (NEGM service flow).

    `new_stock` is an ordinary function of this period's states and actions, not a
    `next_<state>`: the stock chosen NOW is a within-period quantity, and the law
    merely carries it forward. Utility and the law both read that one function.

    Flat in `move` and in the CURRENT `stock` (both enter with a zero weight, only so
    that every state and action is used), so the action is decided purely by
    `new_stock` -- i.e. by whichever variant the flow sub-DAG resolves.
    """
    return 1.0 * new_stock + 0.0 * move + 0.0 * stock


def carry_new_stock(new_stock: FloatND) -> FloatND:
    """The law: next period's stock is the one chosen this period."""
    return new_stock


def flat_utility(*, stock: DiscreteState, move: DiscreteAction) -> FloatND:
    """Terminal utility FLAT in the state, so continuation cannot drive the argmax."""
    return 0.0 * stock + 0.0 * move


def new_stock_belief(move: DiscreteAction) -> FloatND:
    """BELIEF: `stay` leads to good."""
    return jnp.where(move == Move.stay, Stock.good, Stock.bad)


def new_stock_actual(move: DiscreteAction) -> FloatND:
    """TRUTH: exactly the opposite -- `switch` leads to good."""
    return jnp.where(move == Move.stay, Stock.bad, Stock.good)


def _next_regime(period: Period) -> ScalarInt:
    return jnp.where(period >= 1, RegimeId.last, RegimeId.live)


PARAMS = {"discount_factor": 0.95, "live": {}, "last": {}}
IC = pd.DataFrame({"regime_name": "live", "age": 0, "stock": ["bad"] * 8})


def _simulate(
    *,
    live_functions: Mapping[FunctionName, FunctionEntry],
    state_transitions: Mapping[StateName, StateTransitionEntry],
) -> pd.DataFrame:
    live = Regime(
        state_transitions=state_transitions,
        states={"stock": DiscreteGrid(category_class=Stock)},
        actions={"move": DiscreteGrid(category_class=Move)},
        functions=live_functions,
    ).replace()
    last = Regime(
        state_transitions={},
        states={"stock": DiscreteGrid(category_class=Stock)},
        actions={"move": DiscreteGrid(category_class=Move)},
        functions={"utility": flat_utility},
    ).replace()
    model = Model(
        regimes={"live": live, "last": last},
        edges={
            "live": Transition(
                targets={"live": 0, "last": (0, 1)},
                law=DeterministicTransition(func=_next_regime),
            )
        },
        ages=AgeGrid(exact_values=(0, 1, 2)),
        regime_id_class=RegimeId,
        description="phase closure of the flow sub-DAG",
        initial_nodes={0: "live"},
    )
    V = model.solve(params=PARAMS, log_level="debug")
    return (
        model.simulate(
            params=PARAMS,
            initial_conditions=IC,
            solution=V,
            log_level="debug",
            seed=1,
        )
        .to_dataframe()
        .reset_index()
    )


def test_flow_reads_the_simulate_variant_of_a_phased_chosen_stock() -> None:
    """A `Phased` `new_stock` read by utility resolves to its simulate variant.

    The stock chosen this period is a deterministic consequence of the agent's own
    action, so it is known when the action is taken. Period utility therefore values
    the current service flow under the rule the agent lives in, not the one it only
    believes, and the agent chooses `switch`.
    """
    df = _simulate(
        live_functions={
            "utility": service_flow,
            "new_stock": Phased(solve=new_stock_belief, simulate=new_stock_actual),
        },
        state_transitions={"stock": carry_new_stock},
    )
    assert (df[df["period"] == 0]["move"] == "switch").all(), (
        "the FLOW must value the chosen next state under the SIMULATE law"
    )
    assert (df[df["period"] == 1]["stock"] == "good").all(), (
        "the realized draw must follow the SIMULATE law"
    )


def test_flow_reads_the_simulate_variant_of_a_phased_helper() -> None:
    """The flow sub-DAG is closed: a `Phased` HELPER under `new_stock` is simulate too.

    Complements the chosen-stock case: here `new_stock` is a single bare function and
    the belief/truth wedge lives entirely in the helper it reads. A flow that mixed the
    solve chosen stock with simulate helpers -- or vice versa -- is not phase-closed.
    """

    def stay_target_belief() -> FloatND:
        return jnp.array(Stock.good)

    def stay_target_actual() -> FloatND:
        return jnp.array(Stock.bad)

    def new_stock(*, move: DiscreteAction, stay_target: FloatND) -> FloatND:
        # Stays integral: the stock indexes a DiscreteGrid.
        return jnp.where(move == Move.stay, stay_target, 1 - stay_target)

    df = _simulate(
        live_functions={
            "utility": service_flow,
            "new_stock": new_stock,
            "stay_target": Phased(
                solve=stay_target_belief, simulate=stay_target_actual
            ),
        },
        state_transitions={"stock": carry_new_stock},
    )
    assert (df[df["period"] == 0]["move"] == "switch").all(), (
        "the FLOW must read the SIMULATE variant of a Phased helper"
    )
    assert (df[df["period"] == 1]["stock"] == "good").all(), (
        "the realized draw must read the SIMULATE variant of a Phased helper"
    )
