"""`next_<name>` names a value, never a parameter.

Next-period values exist inside a transition law and inside whatever feeds one. Every
other function — utility, a constraint, the Koopmans aggregator, a helper only those
reach — is evaluated on this period's state-action grid, ahead of the transitions, so
an argument spelled that way has nothing behind it there. Binding it to a parameter
would answer a next-period question with a constant supplied at solve time, which is
silent rather than wrong-looking, so the model rejects it at construction.

A constraint on next-period assets is therefore written on this period's variables —
`assets - consumption >= 0` — and a law reading a sibling law's output is unaffected.
"""

from collections.abc import Mapping

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    AgeGrid,
    InitialNodes,
    JointNormalIIDProcess,
    LinSpacedGrid,
    Model,
    NormalIIDProcess,
    QuasiArithmeticMean,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import (
    GridInitializationError,
    InvalidNameError,
    ModelInitializationError,
)
from lcm.phased import Phased
from lcm.regime import FunctionEntry, StateEntry, StateTransitionEntry
from lcm.typing import (
    ContinuousState,
    FunctionName,
    ScalarFloat,
    ScalarInt,
    StateName,
    UserFunction,
)

_WEALTH = LinSpacedGrid(start=0.0, stop=4.0, n_points=5)
_SHOCK = NormalIIDProcess(n_points=3, gauss_hermite=False, mu=1.0, sigma=0.5, n_std=2.0)


@categorical(ordered=False)
class RegimeId:
    source: ScalarInt
    target: ScalarInt


def _keep_wealth(wealth: ContinuousState) -> ScalarFloat:
    return wealth


def _wealth_and_shock(
    *, wealth: ContinuousState, shock: ContinuousState
) -> ScalarFloat:
    return wealth + shock


def _build(
    *,
    functions: Mapping[FunctionName, FunctionEntry],
    koopmans_aggregator: UserFunction | Phased | None = None,
    states: Mapping[StateName, StateEntry] | None = None,
    state_transitions: Mapping[StateName, StateTransitionEntry] | None = None,
) -> Model:
    """Two-regime model whose source is configurable, target always terminal."""
    return Model(
        edges={"source": {"target": (20, 21)}},
        regimes={
            "target": Regime(
                states={"wealth": _WEALTH, "shock": _SHOCK},
                functions={"utility": _wealth_and_shock},
            ),
            "source": Regime(
                states={"wealth": _WEALTH} if states is None else states,
                state_transitions=(
                    {"wealth": {"target": _keep_wealth}}
                    if state_transitions is None
                    else state_transitions
                ),
                functions=functions,
                koopmans_aggregator=koopmans_aggregator,
            ),
        },
        ages=AgeGrid(start=20, inclusive_stop=22, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={20: "source"},
    )


def _utility_of_a_moved_state(
    *, wealth: ContinuousState, next_wealth: ScalarFloat
) -> ScalarFloat:
    return wealth + next_wealth


def _utility_of_a_target_only_draw(next_shock: ScalarFloat) -> ScalarFloat:
    return next_shock


def _utility_of_a_helper(helper: ScalarFloat) -> ScalarFloat:
    return helper


def _helper_reading_a_next_name(next_shock: ScalarFloat) -> ScalarFloat:
    return next_shock


def _constraint_of_a_next_name(next_shock: ScalarFloat) -> ScalarFloat:
    return next_shock > 0


def _plain_utility(wealth: ContinuousState) -> ScalarFloat:
    return wealth


@pytest.mark.parametrize(
    ("functions", "offender"),
    [
        ({"utility": _utility_of_a_target_only_draw}, "utility"),
        (
            {"utility": _utility_of_a_helper, "helper": _helper_reading_a_next_name},
            "helper",
        ),
    ],
    ids=["directly", "through_a_helper"],
)
def test_a_value_belonging_to_a_target_may_not_be_read_outside_a_transition(
    *, functions: Mapping[FunctionName, FunctionEntry], offender: FunctionName
) -> None:
    """The offending consumer is named, and the message says where the value lives."""
    with pytest.raises(InvalidNameError, match=offender):
        _build(functions=functions)


def test_a_state_this_regime_moves_is_also_rejected_outside_a_transition() -> None:
    """Declaring the law does not put its output in scope before it runs.

    Utility and constraints are evaluated on this period's state-action grid,
    ahead of the transitions, so `next_wealth` has no value there even though the
    regime computes one later in the period.
    """
    with pytest.raises(InvalidNameError, match="next_wealth"):
        _build(
            functions={"utility": _utility_of_a_moved_state},
            state_transitions={"wealth": _keep_wealth},
        )


def test_a_constraint_may_not_read_a_targets_draw() -> None:
    """A constraint is evaluated before any target is entered."""
    with pytest.raises(InvalidNameError, match="next_shock"):
        Model(
            edges={"source": {"target": (20, 21)}},
            regimes={
                "target": Regime(
                    states={"wealth": _WEALTH, "shock": _SHOCK},
                    functions={"utility": _wealth_and_shock},
                ),
                "source": Regime(
                    states={"wealth": _WEALTH},
                    state_transitions={"wealth": {"target": _keep_wealth}},
                    functions={"utility": _plain_utility},
                    constraints={"affordable": _constraint_of_a_next_name},
                ),
            },
            ages=AgeGrid(start=20, inclusive_stop=22, step="Y"),
            regime_id_class=RegimeId,
            initial_nodes={20: "source"},
        )


def _aggregator_reading_a_next_name(
    *, utility: ScalarFloat, CE: ScalarFloat, next_wealth: ScalarFloat
) -> ScalarFloat:
    return utility + CE + next_wealth


@pytest.mark.parametrize(
    "aggregator",
    [
        _aggregator_reading_a_next_name,
        Phased(
            solve=_aggregator_reading_a_next_name,
            simulate=_aggregator_reading_a_next_name,
        ),
    ],
    ids=["plain", "phased"],
)
def test_a_koopmans_aggregator_may_not_read_a_next_name(
    aggregator: UserFunction | Phased,
) -> None:
    """The aggregator combines this period's utility with an already-formed CE."""
    with pytest.raises(InvalidNameError, match="koopmans_aggregator"):
        _build(functions={"utility": _plain_utility}, koopmans_aggregator=aggregator)


def _next_aime(wealth: ContinuousState) -> ScalarFloat:
    return 0.1 * wealth


def _next_wealth_reading_a_sibling(
    *, wealth: ContinuousState, next_aime: ScalarFloat
) -> ScalarFloat:
    return 0.5 * wealth + next_aime


def _wealth_and_aime(*, wealth: ContinuousState, aime: ContinuousState) -> ScalarFloat:
    return wealth + aime


def test_a_transition_law_may_still_read_a_next_name() -> None:
    """A law reading a sibling law's output is the case the prefix exists for.

    At the top corner `wealth = 4, aime = 1` the source pays `4 + 1 = 5`, hands over
    `next_aime = 0.4` and `next_wealth = 0.5 * 4 + 0.4 = 2.4`, and the target pays
    `2.4 + 0.4 = 2.8` on those values — both inside their grids, so no
    extrapolation enters.
    """
    aime = LinSpacedGrid(start=0.0, stop=1.0, n_points=3)
    model = Model(
        edges={"source": {"target": (20, 21)}},
        regimes={
            "target": Regime(
                states={"wealth": _WEALTH, "aime": aime},
                functions={"utility": _wealth_and_aime},
            ),
            "source": Regime(
                states={"wealth": _WEALTH, "aime": aime},
                state_transitions={
                    "wealth": {"target": _next_wealth_reading_a_sibling},
                    "aime": {"target": _next_aime},
                },
                functions={"utility": _wealth_and_aime},
            ),
        },
        ages=AgeGrid(start=20, inclusive_stop=22, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={20: "source"},
    )

    V = model.solve(
        params={"source": {"koopmans_aggregator": {"discount_factor": 1.0}}},
        log_level="off",
    ).values

    np.testing.assert_allclose(
        np.asarray(V[0]["source"]).max(), np.array(5.0 + 2.8), atol=1e-5
    )


def _law_reading_a_shared_helper(shared: ScalarFloat) -> ScalarFloat:
    return shared


def _utility_of_a_shared_helper(
    *, shared: ScalarFloat, wealth: ContinuousState
) -> ScalarFloat:
    return shared + wealth


def test_a_helper_feeding_a_law_may_not_also_be_read_by_this_period() -> None:
    """Permission belongs to the path, not to the helper's name.

    A helper reading a target's draw is legitimate where a law reaches it, since
    the law is evaluated on the target's nodes. Utility reaching the same helper
    is not, and one verdict per helper name would let the legitimate path license
    the other silently.
    """
    with pytest.raises(InvalidNameError, match="utility"):
        _build(
            functions={
                "utility": _utility_of_a_shared_helper,
                "shared": _helper_reading_a_next_name,
            },
            state_transitions={"wealth": {"target": _law_reading_a_shared_helper}},
        )


def _outer_helper(inner: ScalarFloat) -> ScalarFloat:
    return inner


def _utility_of_an_outer_helper(outer: ScalarFloat) -> ScalarFloat:
    return outer


def test_a_next_name_is_found_however_deep_the_helper_chain() -> None:
    """Depth does not hide the read; the message names the route to it."""
    with pytest.raises(InvalidNameError, match=r"outer.*inner|inner"):
        _build(
            functions={
                "utility": _utility_of_an_outer_helper,
                "outer": _outer_helper,
                "inner": _helper_reading_a_next_name,
            },
        )


def _plain_helper(wealth: ContinuousState) -> ScalarFloat:
    return wealth


def test_a_phased_helper_is_checked_in_each_phase_separately() -> None:
    """A variant that reads a next-period value is rejected in its own phase.

    The solve variant reads only this period's wealth, so a check that looked at
    solve alone would accept the model and leave simulation reading a value that
    does not exist there.
    """
    with pytest.raises(InvalidNameError, match="utility"):
        _build(
            functions={
                "utility": _utility_of_a_helper,
                "helper": Phased(
                    solve=_plain_helper, simulate=_helper_reading_a_next_name
                ),
            },
        )


def _probability_reading_a_next_name(next_wealth: ScalarFloat) -> ScalarFloat:
    return jnp.where(next_wealth >= 0.0, 1.0, 1.0)


@categorical(ordered=False)
class _TwoTargetRegimeId:
    source: ScalarInt
    target: ScalarInt
    composition_action: ScalarInt


def _never_separates() -> ScalarFloat:
    return jnp.float32(0)


def _no_utility() -> ScalarFloat:
    return jnp.float32(0)


def test_a_regime_probability_may_not_read_a_next_name() -> None:
    """The regime transition picks the target before that target's laws run.

    Which regime next period's state belongs to is settled first; the state
    itself is handed over afterwards. A probability reading `next_wealth` asks
    for a value whose destination it is still choosing.
    """
    with pytest.raises(InvalidNameError, match=r"next_regime|next_wealth"):
        Model(
            edges={
                "source": Transition(
                    targets={"target": (20, 21), "composition_action": (20, 21)},
                    law={
                        "target": StochasticTransition(
                            func=_probability_reading_a_next_name
                        ),
                        "composition_action": StochasticTransition(
                            func=_never_separates
                        ),
                    },
                )
            },
            regimes={
                "source": Regime(
                    states={"wealth": _WEALTH},
                    state_transitions={"wealth": {"target": _keep_wealth}},
                    functions={"utility": _plain_utility},
                ),
                "target": Regime(
                    states={"wealth": _WEALTH, "shock": _SHOCK},
                    functions={"utility": _wealth_and_shock},
                ),
                "composition_action": Regime(functions={"utility": _no_utility}),
            },
            ages=AgeGrid(start=20, inclusive_stop=22, step="Y"),
            regime_id_class=_TwoTargetRegimeId,
            initial_nodes={20: "source"},
        )


def _transform_reading_a_next_name(
    *, value: ScalarFloat, next_wealth: ScalarFloat
) -> ScalarFloat:
    return value + 0.0 * next_wealth


def test_a_certainty_equivalent_may_not_declare_a_next_prefixed_parameter() -> None:
    """A certainty equivalent averages an already-formed lottery.

    Its declared parameters are supplied at solve time like any other, so one
    spelled `next_wealth` would hand the user a constant wearing the name of a
    next-period value.
    """
    with pytest.raises(InvalidNameError, match=r"certainty_equivalent|next_wealth"):
        Model(
            edges={"source": {"target": (20, 21)}},
            regimes={
                "target": Regime(
                    states={"wealth": _WEALTH, "shock": _SHOCK},
                    functions={"utility": _wealth_and_shock},
                ),
                "source": Regime(
                    states={"wealth": _WEALTH},
                    state_transitions={"wealth": {"target": _keep_wealth}},
                    functions={"utility": _plain_utility},
                    certainty_equivalent=QuasiArithmeticMean(
                        transform=_transform_reading_a_next_name,
                        inverse=_transform_reading_a_next_name,
                    ),
                ),
            },
            ages=AgeGrid(start=20, inclusive_stop=22, step="Y"),
            regime_id_class=RegimeId,
            initial_nodes={20: "source"},
        )


def _one_period_model(regime: Regime) -> Model:
    return Model(
        n_periods=1,
        regimes={"target": regime},
        regime_id_class=_OneRegimeId,
        initial_nodes=InitialNodes(by_period={0: ("target",)}),
        edges={},
    )


@categorical(ordered=False)
class _OneRegimeId:
    target: ScalarInt


def _constant_utility() -> ScalarFloat:
    return jnp.asarray(1.0)


@pytest.mark.parametrize(
    "regime",
    [
        Regime(states={"self": _WEALTH}, functions={"utility": _constant_utility}),
        Regime(actions={"self": _WEALTH}, functions={"utility": _constant_utility}),
        Regime(functions={"utility": _constant_utility, "self": _constant_utility}),
    ],
    ids=["state", "action", "function"],
)
def test_a_state_action_or_function_named_self_is_refused(regime: Regime) -> None:
    """The simulated panel cannot take a column of that name."""
    with pytest.raises(ModelInitializationError, match="cannot be named 'self'"):
        _one_period_model(regime)


def test_a_joint_shock_named_self_is_refused() -> None:
    """Each named shock of a joint process is a state."""
    with pytest.raises(GridInitializationError, match="cannot be named 'self'"):
        JointNormalIIDProcess(states=("income", "self"), n_points=3, gauss_hermite=True)
