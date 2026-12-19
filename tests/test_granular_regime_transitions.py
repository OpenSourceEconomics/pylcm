"""Per-target stochastic regime transition laws.

The granular form of a `Transition` law declares each target regime's
transition probability as its own function. The law's keys at each source
age name the source's destinations there.
"""

from collections.abc import Mapping
from typing import Unpack, cast

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.regime_law import bind_regime_law
from _lcm.user_regime_validation import validate_regime_law
from lcm import (
    AgeGrid,
    ByAge,
    LinSpacedGrid,
    Model,
    Phased,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import (
    InvalidRegimeTransitionProbabilitiesError,
    ModelInitializationError,
    RegimeInitializationError,
)
from lcm.regime import Regime as UserRegime
from lcm.regime import RegimeReplacement
from lcm.transition import AgeSelector
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    FloatND,
    ScalarFloat,
    ScalarInt,
    UserFacingRegimeParamsTemplate,
)


@categorical(ordered=False)
class _RegimeId:
    work: ScalarInt
    retired: ScalarInt
    dead: ScalarInt


def _utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _prob_work(age: int) -> ScalarFloat:
    return jnp.where(age < 1, 0.5, 0.0)


def _prob_retired(age: int) -> ScalarFloat:
    return jnp.where(age < 1, 0.5, 1.0) * 0.5


def _prob_dead(age: int) -> ScalarFloat:
    return jnp.asarray(1.0 - _prob_work(age) - _prob_retired(age))


def _retired_stay_prob(age: int) -> ScalarFloat:
    return jnp.where(age < 2, 0.5, 0.0)


def _retired_dead_prob(age: int) -> ScalarFloat:
    return jnp.where(age < 2, 0.5, 1.0)


def _zero_utility() -> float:
    return 0.0


def _probability_zero() -> ScalarFloat:
    return jnp.asarray(0.0)


def _probability_three_tenths() -> ScalarFloat:
    return jnp.asarray(0.3)


def _probability_half() -> ScalarFloat:
    return jnp.asarray(0.5)


def _probability_seven_tenths() -> ScalarFloat:
    return jnp.asarray(0.7)


def _probability_one() -> float:
    return 1.0


def _fixed_probability(probability: float) -> FloatND:
    return jnp.asarray(probability)


def _perceived_probability(perceived_mass: float) -> FloatND:
    return jnp.asarray(perceived_mass)


def _realized_probability(realized_mass: float) -> FloatND:
    return jnp.asarray(realized_mass)


def _keep_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _invest(investment: ContinuousAction) -> FloatND:
    return investment


def _zero_wealth_utility(wealth: ContinuousState) -> FloatND:
    return 0.0 * wealth


def _wealth_utility(wealth: ContinuousState) -> FloatND:
    return wealth


def _negative_wealth_utility(wealth: ContinuousState) -> FloatND:
    return -wealth


def _granular_transition() -> ByAge:
    return ByAge(
        cases={
            0: {
                "work": StochasticTransition(func=_prob_work),
                "retired": StochasticTransition(func=_prob_retired),
                "dead": StochasticTransition(func=_prob_dead),
            },
            1: {
                "retired": StochasticTransition(func=_prob_retired),
                "dead": StochasticTransition(func=_prob_dead),
            },
        }
    )


_WORK_EDGES = {"work": 0, "retired": (0, 1), "dead": (0, 1)}


def _build_regime(**overrides: Unpack[RegimeReplacement]) -> UserRegime:
    spec: RegimeReplacement = {
        "states": {"wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10)},
        "state_transitions": {"wealth": _next_wealth},
        "actions": {"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        "functions": {"utility": _utility},
    }
    spec.update(overrides)
    return UserRegime(**spec)


def _build_model(
    *,
    work: UserRegime,
    work_law: Mapping[str, StochasticTransition] | ByAge | None = None,
    work_edges: Mapping[str, AgeSelector] = _WORK_EDGES,
) -> Model:
    # `retired` outlives `work` by one age so that the mass `work` sends it in
    # its final transition lands on an active regime, and hands everything to
    # `dead` in its own final transition.
    retired_dead = StochasticTransition(func=_retired_dead_prob)
    retired_law = ByAge(
        cases={
            (0, 1): {
                "retired": StochasticTransition(func=_retired_stay_prob),
                "dead": retired_dead,
            },
            2: {"dead": retired_dead},
        }
    )
    return Model(
        regimes={
            "work": work,
            "retired": _build_regime(),
            "dead": UserRegime(functions={"utility": _zero_utility}),
        },
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "work"},
        edges={
            "work": Transition(
                targets=work_edges,
                law=_granular_transition() if work_law is None else work_law,
            ),
            "retired": Transition(
                targets={"retired": (0, 1), "dead": (0, 1, 2)}, law=retired_law
            ),
        },
    )


def test_template_has_per_target_regime_transition_keys() -> None:
    """Each granular cell's parameters surface under the target's branch."""

    def _prob_dead_with_param(*, age: int, hazard: float) -> ScalarFloat:
        return jnp.clip(hazard * (1.0 + age), 0.0, 1.0)

    def _prob_work_with_param(*, age: int, hazard: float) -> ScalarFloat:
        return 1.0 - _prob_dead_with_param(age=age, hazard=hazard)

    model = _build_model(
        work=_build_regime(),
        work_law=ByAge(
            cases={
                (0, 1): {
                    "work": StochasticTransition(func=_prob_work_with_param),
                    "dead": StochasticTransition(func=_prob_dead_with_param),
                },
                2: {"dead": StochasticTransition(func=_prob_dead_with_param)},
            }
        ),
        work_edges={"work": (0, 1), "dead": (0, 1, 2)},
    )
    template = cast(
        "dict[str, UserFacingRegimeParamsTemplate]", model.get_params_template()
    )
    assert "hazard" in template["edges"]["work"]["dead"]
    assert "hazard" in template["edges"]["work"]["work"]


def test_template_edges_follow_the_regime_ids() -> None:
    """Sources and targets of the `edges` branch are in regime-id order.

    The ids declare `work`, `retired`, `dead`; sorted names would put `retired`
    before `work` and `dead` before `work`.
    """

    def _prob_dead_with_param(*, age: int, hazard: float) -> ScalarFloat:
        return jnp.clip(hazard * (1.0 + age), 0.0, 1.0)

    def _prob_work_with_param(*, age: int, hazard: float) -> ScalarFloat:
        return 1.0 - _prob_dead_with_param(age=age, hazard=hazard)

    def _retired_dead_with_param(*, age: int, death_rate: float) -> ScalarFloat:
        return jnp.clip(death_rate * (1.0 + age), 0.0, 1.0)

    def _retired_stay_with_param(*, age: int, death_rate: float) -> ScalarFloat:
        return 1.0 - _retired_dead_with_param(age=age, death_rate=death_rate)

    model = Model(
        regimes={
            "dead": UserRegime(functions={"utility": _zero_utility}),
            "retired": _build_regime(),
            "work": _build_regime(),
        },
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "work"},
        edges={
            "work": Transition(
                targets={"work": (0, 1), "dead": (0, 1, 2)},
                law=ByAge(
                    cases={
                        (0, 1): {
                            "work": StochasticTransition(func=_prob_work_with_param),
                            "dead": StochasticTransition(func=_prob_dead_with_param),
                        },
                        2: {"dead": StochasticTransition(func=_prob_dead_with_param)},
                    }
                ),
            ),
            "retired": Transition(
                targets={"retired": (0, 1), "dead": (0, 1, 2)},
                law=ByAge(
                    cases={
                        (0, 1): {
                            "retired": StochasticTransition(
                                func=_retired_stay_with_param
                            ),
                            "dead": StochasticTransition(func=_retired_dead_with_param),
                        },
                        2: {
                            "dead": StochasticTransition(func=_retired_dead_with_param)
                        },
                    }
                ),
            ),
        },
    )
    edges = cast(
        "dict[str, UserFacingRegimeParamsTemplate]", model.get_params_template()
    )["edges"]

    assert list(edges) == ["work", "retired"]
    assert list(edges["work"]) == ["work", "dead"]
    assert list(edges["retired"]) == ["retired", "dead"]


def test_plain_callable_cell_is_rejected() -> None:
    """Granular cells must be `StochasticTransition`-wrapped."""
    with pytest.raises(RegimeInitializationError, match=r"StochasticTransition"):
        validate_regime_law(
            regime=_build_regime(),
            law=bind_regime_law(transition=frozendict({"work": _probability_one})),
        )


def test_empty_granular_dict_is_rejected() -> None:
    """An empty per-target law is not a terminal spelling; a regime without
    outgoing edges is terminal."""
    with pytest.raises(
        RegimeInitializationError, match=r"without outgoing edges.*is terminal"
    ):
        validate_regime_law(
            regime=_build_regime(), law=bind_regime_law(transition=frozendict())
        )


def test_unknown_target_in_granular_dict_raises() -> None:
    """Every granular key must name a regime of the model."""
    with pytest.raises(ModelInitializationError, match=r"valhalla"):
        _build_model(
            work=_build_regime(),
            work_law={
                "work": StochasticTransition(func=_probability_half),
                "valhalla": StochasticTransition(func=_probability_half),
            },
            work_edges={"work": (0, 1, 2), "valhalla": (0, 1, 2)},
        )


@pytest.mark.parametrize("phase_local_handoffs", [True])
def test_disjoint_phase_targets_price_perceived_choice_and_realize_composition_action(
    *,
    phase_local_handoffs: bool,
) -> None:
    """Price investment using work's payoff and realize retired's opposite payoff."""
    grid = LinSpacedGrid(start=0.0, stop=1.0, n_points=2)

    def price_handoff(
        *, investment: ContinuousAction, perceived_scale: float
    ) -> FloatND:
        return investment * perceived_scale

    def realized_handoff(
        *, investment: ContinuousAction, realized_scale: float
    ) -> FloatND:
        return investment * realized_scale

    state_law = (
        Phased(
            solve={"dead": price_handoff},
            simulate={"retired": realized_handoff},
        )
        if phase_local_handoffs
        else _invest
    )
    model = Model(
        regimes={
            "work": UserRegime(
                states={"wealth": grid},
                actions={"investment": grid},
                state_transitions={"wealth": state_law},
                functions={"utility": _zero_wealth_utility},
            ),
            "dead": UserRegime(
                states={"wealth": grid},
                functions={"utility": _wealth_utility},
            ),
            "retired": UserRegime(
                states={"wealth": grid},
                functions={"utility": _negative_wealth_utility},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "work"},
        enable_jit=False,
        edges=Phased(
            solve={
                "work": Transition(
                    targets={"dead": 0, "retired": 0},
                    law={
                        "dead": StochasticTransition(func=_perceived_probability),
                        "retired": StochasticTransition(func=_probability_zero),
                    },
                )
            },
            simulate={
                "work": Transition(
                    targets={"dead": 0, "retired": 0},
                    law={
                        "dead": StochasticTransition(func=_probability_zero),
                        "retired": StochasticTransition(func=_realized_probability),
                    },
                )
            },
        ),
    )
    template = cast(
        "dict[str, UserFacingRegimeParamsTemplate]", model.get_params_template()
    )["edges"]["work"]
    assert "perceived_mass" in template["dead"]
    assert "realized_mass" in template["retired"]
    params = {"discount_factor": 1.0, "perceived_mass": 1.0, "realized_mass": 1.0}
    if phase_local_handoffs:
        params |= {"perceived_scale": 1.0, "realized_scale": 1.0}
    solution = model.solve(params=params, log_level="debug")
    np.testing.assert_array_equal(solution.values[0]["work"][..., 0], jnp.ones(2))
    assert model.reachability.solution.targets(step=0, source="work") == ("dead",)
    assert model.reachability.simulation.targets(step=0, source="work") == ("retired",)
    result = model.simulate(
        params=params,
        solution=solution,
        initial_conditions={
            "age": jnp.array([0.0]),
            "wealth": jnp.array([0.0]),
            "regime_id": jnp.array([_RegimeId.work]),
        },
        seed=7,
        log_level="debug",
    ).to_dataframe()
    assert result.loc[result["period"] == 0, "investment"].tolist() == [1.0]
    assert result.loc[result["period"] == 1, "regime_name"].tolist() == ["retired"]
    assert result.loc[result["period"] == 1, "wealth"].tolist() == [1.0]


def test_fixed_zero_probability_does_not_hide_an_invalid_empty_distribution() -> None:
    """Retain every edge of an all-zero law and refuse its zero total probability."""
    terminal = UserRegime(functions={"utility": _zero_utility})
    zero = StochasticTransition(func=_fixed_probability)
    model = Model(
        regimes={"work": _build_regime(), "retired": terminal, "dead": terminal},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "work"},
        fixed_params={"probability": 0.0},
        enable_jit=False,
        edges={
            "work": Transition(
                targets={"retired": 0, "dead": 0},
                law={"retired": zero, "dead": zero},
            )
        },
    )
    assert model.reachability.solution.targets(step=0, source="work") == (
        "retired",
        "dead",
    )
    with pytest.raises(InvalidRegimeTransitionProbabilitiesError):
        model.solve(params={"discount_factor": 1.0}, log_level="off")


def test_simulation_only_regime_prices_its_perceived_continuation() -> None:
    """Solve the perceived continuation needed by a simulation-only decision node."""
    grid = LinSpacedGrid(start=0.0, stop=1.0, n_points=2)
    model = Model(
        regimes={
            "work": UserRegime(
                states={"wealth": grid},
                state_transitions={"wealth": _keep_wealth},
                functions={"utility": _zero_wealth_utility},
            ),
            "retired": UserRegime(
                states={"wealth": grid},
                actions={"investment": grid},
                state_transitions={"wealth": _invest},
                functions={"utility": _zero_wealth_utility},
            ),
            "dead": UserRegime(
                states={"wealth": grid},
                functions={"utility": _wealth_utility},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "work"},
        enable_jit=False,
        edges=Phased(
            solve={"work": {"dead": (0, 1)}, "retired": {"dead": (0, 1)}},
            simulate={"work": {"retired": (0, 1)}, "retired": {"dead": (0, 1)}},
        ),
    )
    assert model.reachability.nodes == frozenset(
        {(0, "work"), (1, "retired"), (1, "dead"), (2, "dead")}
    )
    assert model.reachability.visited_nodes == frozenset(
        {(0, "work"), (1, "retired"), (2, "dead")}
    )
    params = {"discount_factor": 1.0}
    solution = model.solve(params=params, log_level="debug")
    np.testing.assert_array_equal(solution.values[1]["retired"][..., 0], jnp.ones(2))
    result = model.simulate(
        params=params,
        solution=solution,
        initial_conditions={
            "age": jnp.array([0.0]),
            "wealth": jnp.array([0.0]),
            "regime_id": jnp.array([_RegimeId.work]),
        },
        seed=7,
        log_level="debug",
    ).to_dataframe()
    assert result["regime_name"].tolist() == ["work", "retired", "dead"]
    assert result.loc[result["period"] == 1, "investment"].tolist() == [1.0]
    assert result.loc[result["period"] == 2, "wealth"].tolist() == [1.0]


def test_uncovered_reachable_target_raises_with_remedy() -> None:
    """A per-target state law must cover every reachable target carrying the
    state; the error points to the granular transition spelling."""
    work = _build_regime(state_transitions={"wealth": {"work": _next_wealth}})
    with pytest.raises(
        ModelInitializationError, match=r"retired.*wealth|wealth.*retired"
    ):
        _build_model(work=work)


def test_granular_keys_narrow_reachability() -> None:
    """A per-target state law covering exactly the declared edge targets is
    valid — the edges, not coverage inference, decide reachability."""
    work = _build_regime(state_transitions={"wealth": {"retired": _next_wealth}})
    model = _build_model(
        work=work,
        work_law=ByAge(
            cases={
                (0, 1): {
                    "retired": StochasticTransition(func=_probability_seven_tenths),
                    "dead": StochasticTransition(func=_probability_three_tenths),
                },
                2: {"dead": StochasticTransition(func=_probability_three_tenths)},
            }
        ),
        work_edges={"retired": (0, 1), "dead": (0, 1, 2)},
    )
    assert "work" in model.user_regimes


def test_per_target_regime_transition_leaves_no_target_branch_under_source() -> None:
    """Granular cells add no target branch to the source regime's template."""
    work = _build_regime()
    model = _build_model(work=work)
    template = cast(
        "dict[str, UserFacingRegimeParamsTemplate]", model.get_params_template()
    )
    assert not {"work", "retired", "dead"} & set(template["work"])
