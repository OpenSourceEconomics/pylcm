"""A gated edge's parameters are discovered against its own target regime.

An edge's gate and projections run on the target regime's grid, so the target's
state names are bound by the engine rather than supplied by the user. Every
other regime's state names are not: a gate argument that happens to share a name
with some unrelated regime's state is an ordinary parameter of this edge, and
resolving it against a model-wide union of state names removes it from the
template — leaving a model whose gate reads a value nothing can supply.

The exemption belongs to the gate and its projections alone. A regime function, a
constraint, a state law or a regime law runs on its own regime's grid, so an argument
naming a state or action that only another regime declares is refused at model
creation rather than turned into a parameter.
"""

from collections.abc import Callable, Mapping

import jax.numpy as jnp
import pytest

from _lcm.params.regime_template import create_variable_owners
from lcm import (
    AgeGrid,
    AgeRange,
    ByAge,
    DiscreteGrid,
    Gate,
    LinSpacedGrid,
    MemberRoute,
    Model,
    ProjectedRegimeValue,
    Regime,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import ModelInitializationError
from lcm.transition import StochasticTransition
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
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


def _gate(*, x: ContinuousState, marriage_bonus: float) -> BoolND:
    """Opens where the landing state beats a bonus the SOURCE supplies."""
    return x > marriage_bonus


def _build_model(
    *,
    with_bystander: bool,
    replaced: Mapping[RegimeName, Regime] = frozendict({}),
    law: Callable[..., FloatND] = _certain_target,
    projection: UserFunction = _identity_x,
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
                        predicate=_gate,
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
def test_a_gate_parameter_survives_an_unrelated_regimes_state_of_the_same_name(
    *,
    with_bystander: bool,
) -> None:
    """`marriage_bonus` is a parameter of this edge either way.

    The `False` case is the control: it fixes what the template holds when no
    other regime uses the name at all, so the `True` case is a comparison rather
    than a bare assertion about one model.
    """
    template = _build_model(with_bystander=with_bystander).get_params_template()

    edges = template["edges"]
    source = edges["source"]
    assert isinstance(source, dict)
    target = source["target"]
    assert isinstance(target, dict)
    assert target["predicate"] == {"marriage_bonus": "float"}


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
        "edges": {"source": {"target": {"predicate": {"marriage_bonus": 1.0}}}},
    }

    solution = model.solve(params=params, log_level="debug").values

    assert set(solution[1]) == {"target", "fallback", "bystander"}


def _project_x_with_bonus(*, x: ContinuousState, marriage_bonus: float) -> FloatND:
    """A projection reading a name only the bystander declares as a state."""
    return x + marriage_bonus


def test_a_projection_may_read_another_regimes_state_name_as_a_parameter() -> None:
    """A route projection runs on its target's grid, like the gate.

    `marriage_bonus` is the bystander's state; read by a projection, it is an edge
    parameter at the projection's declaration path.
    """
    template = _build_model(
        with_bystander=True, projection=_project_x_with_bonus
    ).get_params_template()

    node = template["edges"]
    for key in ("source", "target", "routes", "only", "fallback", "x"):
        assert isinstance(node, dict)
        node = node[key]
    assert node == {"marriage_bonus": "float"}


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
