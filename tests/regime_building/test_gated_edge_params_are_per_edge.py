"""What the callables of a regime and of its gated edges may read.

An edge's gate and projections run on the target regime's grid, so the target's
state names are bound by the engine rather than supplied by the user. Any other
argument is a parameter of this edge.

A callable that names a state or action which the regime of its grid does not
declare, but another regime does, is refused at model creation rather than turned
into a parameter. This holds for functions, constraints, laws, aggregators, Pareto
weights, shock groups, gates and projections.
"""

from collections.abc import Callable, Mapping

import jax.numpy as jnp
import pytest
from dags.tree import flatten_to_qnames

from _lcm.params.regime_template import create_variable_owners
from lcm import (
    AgeGrid,
    AgeRange,
    ByAge,
    CollectiveUtility,
    DiscreteGrid,
    Gate,
    InitialNodes,
    LinSpacedGrid,
    MemberRoute,
    Model,
    ParetoObjective,
    PeriodRange,
    ProjectedRegimeValue,
    Regime,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import ModelInitializationError
from lcm.shocks import GaussHermite, Normal, Product, ShockGroup
from lcm.transition import StochasticTransition
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    FunctionName,
    RegimeName,
    ScalarInt,
    UserFunction,
    UserParams,
)

AGES = AgeGrid(start=40, inclusive_stop=50, step="5Y")
X = LinSpacedGrid(start=0.0, stop=2.0, n_points=2)
BONUS_GRID = LinSpacedGrid(start=0.0, stop=1.0, n_points=2)


@categorical(ordered=True)
class Work:
    leisure: ScalarInt
    work: ScalarInt


@categorical(ordered=False)
class RegimeId:
    source: ScalarInt
    target: ScalarInt
    fallback: ScalarInt


@categorical(ordered=False)
class RegimeIdWithBystander:
    source: ScalarInt
    target: ScalarInt
    fallback: ScalarInt
    bystander: ScalarInt


def _certain_target(age: FloatND) -> FloatND:
    return jnp.ones_like(age, dtype=float)


def _utility_source(*, x: ContinuousState, work: DiscreteAction) -> FloatND:
    return jnp.zeros_like(x) * work


def _utility_target(x: ContinuousState) -> FloatND:
    return 10.0 + jnp.zeros_like(x)


def _utility_fallback(x: ContinuousState) -> FloatND:
    return jnp.zeros_like(x)


def _utility_bystander(marriage_bonus: ContinuousState) -> FloatND:
    """The bystander regime's own payoff, so its state is genuinely used."""
    return marriage_bonus


def _identity_x(x: ContinuousState) -> ContinuousState:
    return x


def _gate(*, x: ContinuousState, threshold: float) -> BoolND:
    """Opens where the landing state beats a threshold the user supplies."""
    return x > threshold


def _gate_reading_bonus(*, x: ContinuousState, marriage_bonus: float) -> BoolND:
    return x > marriage_bonus


def _gate_reading_work(*, x: ContinuousState, work: DiscreteAction) -> BoolND:
    return x > work


def _build_model(
    *,
    with_bystander: bool,
    replaced: Mapping[RegimeName, Regime] = frozendict({}),
    law: Callable[..., FloatND] = _certain_target,
    projection: UserFunction = _identity_x,
    gate: UserFunction = _gate,
    fixed_params: UserParams = frozendict({}),
) -> Model:
    regimes = {
        "source": Regime(
            states={"x": X},
            state_transitions={"x": fixed_transition("x")},
            actions={"work": DiscreteGrid(category_class=Work)},
            functions={"utility": _utility_source},
        ),
        "target": Regime(
            states={"x": X},
            functions={"utility": _utility_target},
        ),
        "fallback": Regime(
            states={"x": X},
            functions={"utility": _utility_fallback},
        ),
    }
    if with_bystander:
        regimes["bystander"] = Regime(
            states={"marriage_bonus": BONUS_GRID},
            functions={"utility": _utility_bystander},
        )
    regimes.update(replaced)
    return Model(
        regimes=regimes,
        ages=AGES,
        edges={
            "source": Transition(
                targets={"target": 40, "fallback": 40},
                law=ByAge(cases={40: {"target": StochasticTransition(func=law)}}),
                gates={
                    "target": Gate(
                        predicate=gate,
                        routes={
                            "only": MemberRoute(
                                fallback=ProjectedRegimeValue(
                                    regime="fallback", projection={"x": projection}
                                )
                            )
                        },
                    )
                },
            )
        },
        regime_id_class=RegimeIdWithBystander if with_bystander else RegimeId,
        # Nothing transitions into the bystander; it is solved only as a start.
        initial_nodes=(
            {40: "source", AgeRange(start=40): "bystander"}
            if with_bystander
            else {40: "source"}
        ),
        fixed_params=fixed_params,
    )


@pytest.mark.parametrize("with_bystander", [False, True])
def test_a_gate_reads_the_targets_state_and_its_own_parameter(
    *, with_bystander: bool
) -> None:
    """`x` is a state of the target; `threshold` is a parameter of this edge."""
    template = _build_model(with_bystander=with_bystander).get_params_template()

    edges = template["edges"]
    source = edges["source"]
    assert isinstance(source, dict)
    target = source["target"]
    assert isinstance(target, dict)
    assert target["predicate"] == {"threshold": "float"}


@pytest.mark.parametrize(
    ("gate", "name", "owner"),
    [
        (_gate_reading_bonus, "marriage_bonus", "bystander"),
        (_gate_reading_work, "work", "source"),
    ],
)
def test_a_gate_reading_a_variable_its_target_lacks_is_refused(
    *, gate: UserFunction, name: str, owner: RegimeName
) -> None:
    """A gate runs on the target's grid, where the other regime's name has no value."""
    with pytest.raises(
        ModelInitializationError,
        match=(
            rf"gate or fallback projection of 'source' .*'predicate'.* reads '{name}', "
            rf"a state or action of regime\(s\) \['{owner}'\].*'target'"
        ),
    ):
        _build_model(with_bystander=True, gate=gate)


def test_the_bystanders_state_is_not_a_parameter_of_its_own_regime() -> None:
    """The bystander still owns `marriage_bonus` as a state, not a parameter.

    Without this, the test above would also pass for a change that simply
    stopped treating declared states as engine-bound anywhere.
    """
    template = _build_model(with_bystander=True).get_params_template()

    assert template["bystander"]["utility"] == {}


def test_the_edge_gate_parameter_is_solvable() -> None:
    """A model with the bystander still solves once the gate param is supplied.

    A template entry nothing consumes would satisfy the assertions above while
    leaving the gate reading an unbound name, so the parameter is exercised.
    """
    model = _build_model(with_bystander=True)
    params = {
        "source": {"koopmans_aggregator": {"discount_factor": 0.5}},
        "target": {},
        "fallback": {},
        "bystander": {},
        "edges": {"source": {"target": {"predicate": {"threshold": 1.0}}}},
    }

    solution = model.solve(params=params, log_level="debug").values

    assert set(solution[1]) == {"target", "fallback", "bystander"}


def _project_x_with_bonus(*, x: ContinuousState, marriage_bonus: float) -> FloatND:
    """A projection reading a name only the bystander declares as a state."""
    return x + marriage_bonus


def test_a_projection_reading_a_state_its_target_lacks_is_refused() -> None:
    """A route projection runs on its target's grid, like the gate."""
    with pytest.raises(
        ModelInitializationError,
        match=r"gate or fallback projection of 'source' .* reads 'marriage_bonus'",
    ):
        _build_model(with_bystander=True, projection=_project_x_with_bonus)


def _utility_source_reading_bonus(
    *, x: ContinuousState, work: DiscreteAction, marriage_bonus: float
) -> FloatND:
    return x * work + marriage_bonus


def _next_x_reading_bonus(*, x: ContinuousState, marriage_bonus: float) -> FloatND:
    return x + 0.0 * marriage_bonus


def _x_above_bonus(*, x: ContinuousState, marriage_bonus: float) -> BoolND:
    return x >= marriage_bonus


def _utility_target_reading_work(
    *, x: ContinuousState, work: DiscreteAction
) -> FloatND:
    return x * work


def _source_reading_bonus(reader: str) -> Regime:
    """The source regime with one callable that reads `marriage_bonus`."""
    source = Regime(
        states={"x": X},
        state_transitions={"x": fixed_transition("x")},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={"utility": _utility_source},
    )
    if reader == "function":
        return source.replace(functions={"utility": _utility_source_reading_bonus})
    if reader == "state law":
        return source.replace(state_transitions={"x": _next_x_reading_bonus})
    return source.replace(constraints={"x_above_bonus": _x_above_bonus})


@pytest.mark.parametrize(
    ("reader", "function_name"),
    [
        ("function", "utility"),
        ("state law", "next_x"),
        ("constraint", "x_above_bonus"),
    ],
)
def test_a_function_reading_another_regimes_state_is_refused(
    *, reader: str, function_name: FunctionName
) -> None:
    """`marriage_bonus` is the bystander's state, so the source may not read it."""
    with pytest.raises(
        ModelInitializationError,
        match=(
            rf"'{function_name}' of regime 'source' reads 'marriage_bonus', a "
            r"state or action of regime\(s\) \['bystander'\]"
        ),
    ):
        _build_model(
            with_bystander=True, replaced={"source": _source_reading_bonus(reader)}
        )


def test_shared_variable_owners_follow_regime_ids() -> None:
    """Both the state and action diagnostics follow the declared ID sequence."""
    regime = _source_reading_bonus("function")
    owners = create_variable_owners(
        user_regimes=frozendict({"early": regime, "late": regime}),
        regime_names=("late", "early"),
    )
    assert owners["work"] == owners["x"] == ("late", "early")


def test_a_function_reading_another_regimes_action_is_refused() -> None:
    """`work` is the source's action, so the target's utility may not read it."""
    with pytest.raises(
        ModelInitializationError,
        match=(
            r"'utility' of regime 'target' reads 'work', a state or action of "
            r"regime\(s\) \['source'\]"
        ),
    ):
        _build_model(
            with_bystander=False,
            replaced={
                "target": Regime(
                    states={"x": X},
                    functions={"utility": _utility_target_reading_work},
                )
            },
        )


def test_reading_another_regimes_state_is_refused_when_fixed() -> None:
    """Supplying the name through `fixed_params` does not make the read legal."""
    with pytest.raises(ModelInitializationError, match=r"reads 'marriage_bonus'"):
        _build_model(
            with_bystander=True,
            replaced={"source": _source_reading_bonus("function")},
            fixed_params={"source": {"utility": {"marriage_bonus": 1.0}}},
        )


def _certain_target_reading_bonus(*, age: FloatND, marriage_bonus: float) -> FloatND:
    return jnp.ones_like(age, dtype=float) + 0.0 * marriage_bonus


def test_a_regime_law_reading_another_regimes_state_is_refused() -> None:
    """A regime law runs on its source's grid, unlike the gate on the same edge."""
    with pytest.raises(
        ModelInitializationError,
        match=(
            r"regime law of 'source' .* reads 'marriage_bonus', a state or action "
            r"of regime\(s\) \['bystander'\]"
        ),
    ):
        _build_model(with_bystander=True, law=_certain_target_reading_bonus)


@categorical(ordered=False)
class RegimeIdPlain:
    a: ScalarInt
    b: ScalarInt
    end: ScalarInt


def _zero() -> FloatND:
    return jnp.asarray(0.0)


def _utility_of_health(*, health: ContinuousState) -> FloatND:
    return health


def _utility_of_shock(*, eps: FloatND) -> FloatND:
    return eps


def _aggregator_reading_health(
    *, utility: FloatND, CE: FloatND, health: ContinuousState
) -> FloatND:
    return utility + health * CE


def _weight_reading_health(*, health: ContinuousState) -> FloatND:
    return health


def _other_weight(*, health: ContinuousState) -> FloatND:
    return 1.0 - health


def _spread_reading_health(*, health: ContinuousState) -> FloatND:
    return 1.0 + health


def _regime_a(*, reader: str, has_health: bool) -> Regime:
    """Regime `a`, one of whose callables reads `health`."""
    regime = Regime(
        states={"health": BONUS_GRID} if has_health else {},
        state_transitions={"health": fixed_transition("health")} if has_health else {},
        functions={"utility": _zero},
    )
    if reader == "aggregator":
        return regime.replace(koopmans_aggregator=_aggregator_reading_health)
    if reader == "shock law":
        return regime.replace(
            functions={"utility": _utility_of_shock}, shocks=("luck",)
        )
    return regime.replace(
        functions={
            "utility": CollectiveUtility(
                utilities={"f": _zero, "m": _zero},
                tie_order=("f", "m"),
                objective=ParetoObjective(
                    weights={"f": _weight_reading_health, "m": _other_weight}
                ),
            )
        }
    )


def _plain_model(*, reader: str, has_health: bool) -> Model:
    end_utility = (
        CollectiveUtility(utilities={"f": _zero, "m": _zero}, tie_order=("f", "m"))
        if reader == "Pareto weight"
        else _zero
    )
    return Model(
        n_periods=2,
        regimes={
            "a": _regime_a(reader=reader, has_health=has_health),
            "b": Regime(
                states={"health": BONUS_GRID},
                functions={"utility": _utility_of_health},
            ),
            "end": Regime(functions={"utility": end_utility}),
        },
        shocks={
            "luck": ShockGroup(
                shocks={"eps": Normal(mu=0.0, sigma=_spread_reading_health)},
                nodes=Product(eps=GaussHermite(3)),
            )
        }
        if reader == "shock law"
        else {},
        regime_id_class=RegimeIdPlain,
        initial_nodes=InitialNodes(by_period={0: "a", 1: "b"}),
        edges={"a": {"end": PeriodRange(exclusive_stop=1)}},
        fixed_params={} if reader == "aggregator" else {"discount_factor": 0.9},
    )


@pytest.mark.parametrize(
    ("reader", "introduction"),
    [
        ("aggregator", "'koopmans_aggregator' of regime 'a'"),
        ("Pareto weight", "'pareto_objective' of regime 'a'"),
        ("shock law", "law of shock group 'luck' in regime 'a'"),
    ],
)
def test_a_law_or_aggregator_reads_only_states_of_its_own_regime(
    *, reader: str, introduction: str
) -> None:
    """Regime `b` has the state `health`; `a` may read it only if it has it, too."""
    with pytest.raises(
        ModelInitializationError,
        match=(
            rf"{introduction} reads 'health', a state or action of "
            r"regime\(s\) \['b'\]"
        ),
    ):
        _plain_model(reader=reader, has_health=False)
    template = _plain_model(reader=reader, has_health=True).get_params_template()
    assert "health" not in flatten_to_qnames(template)
    assert not any(name.endswith("__health") for name in flatten_to_qnames(template))


@categorical(ordered=False)
class RegimeIdPair:
    a: ScalarInt
    b: ScalarInt


def _mean_reading_code(*, health_code: DiscreteState) -> FloatND:
    return 1.0 + health_code


def _utility_of_discrete_health(*, health: DiscreteState) -> FloatND:
    return 1.0 * health


def _utility_of_corr(*, corr: ContinuousState) -> FloatND:
    return corr


def _pair_model(*, a: Regime, b: Regime, luck: ShockGroup) -> Model:
    return Model(
        n_periods=1,
        regimes={"a": a, "b": b},
        shocks={"luck": luck},
        regime_id_class=RegimeIdPair,
        initial_nodes=InitialNodes(by_period={0: ("a", "b")}),
        edges={},
    )


def test_a_shock_law_reading_the_code_of_another_regimes_state_is_refused() -> None:
    with pytest.raises(
        ModelInitializationError,
        match=r"'luck' in regime 'a' reads 'health_code', the code of 'health'.*'b'",
    ):
        _pair_model(
            a=Regime(functions={"utility": _utility_of_shock}, shocks=("luck",)),
            b=Regime(
                states={"health": DiscreteGrid(values=jnp.array([10, 20]))},
                functions={"utility": _utility_of_discrete_health},
            ),
            luck=ShockGroup(
                shocks={"eps": Normal(mu=_mean_reading_code, sigma=1.0)},
                nodes=Product(eps=GaussHermite(2)),
            ),
        )


def test_the_correlation_parameter_of_a_shock_group_may_share_a_states_name() -> None:
    """The matrix `corr` belongs to the group; no function reads a foreign `corr`."""
    model = _pair_model(
        a=Regime(functions={"utility": _utility_of_shock}, shocks=("luck",)),
        b=Regime(states={"corr": BONUS_GRID}, functions={"utility": _utility_of_corr}),
        luck=ShockGroup(
            shocks={
                "eps": Normal(mu=0.0, sigma=1.0),
                "nu": Normal(mu=0.0, sigma=1.0),
            },
            order=("eps", "nu"),
            nodes=Product(eps=GaussHermite(2), nu=GaussHermite(2)),
            correlation=None,
        ),
    )
    assert model.get_params_template()["luck"] == {"corr": "array"}
