"""Functions the engine builds annotate each argument by one rule.

A state or action is read under the alias of its role and grid kind, whether or
not a user function reads it. Any other name takes the annotation every
annotating function agrees on; a disagreement is refused naming each function,
and a name no function annotates has none.

Each lookup the engine used before fell back to a default (`FloatND`, `Any` or
no annotation) when no function annotated a name; the tests below build the
engine's functions where that default was taken.
"""

from typing import cast

import jax.numpy as jnp
import pytest
from dags import get_annotations
from dags.annotations import ensure_annotations_are_strings

from _lcm.argument_annotations import (
    agreed_annotation,
    argument_annotation,
    role_alias,
    variable_roles,
)
from _lcm.constraints.materialize import annotation_of
from _lcm.egm.regime_introspection import _keeper_no_adjustment_function
from _lcm.engine import VariableInfo, Variables
from _lcm.regime_building.finalize import _with_inferred_case_annotations
from _lcm.regime_building.processing import _joint_node_annotation
from _lcm.solution.negm import _with_no_adjustment_outer_function
from _lcm.transition_plans import (
    LotteryLifetime,
    ParameterBinding,
    SupportOrigin,
    SupportSignature,
    TransitionLotteryInfo,
    supplied_draw_is_discrete,
)
from _lcm.typing import EconFunctionsMapping
from lcm import (
    AgeGrid,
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
from lcm.transition import JointTransition, StochasticTransition
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    FloatND,
    IntND,
    ScalarInt,
    UserFunction,
)


def _signature_annotation(*, function: UserFunction, name: str) -> str:
    return ensure_annotations_are_strings(get_annotations(function))[name]


# The one helper --------------------------------------------------------------


@pytest.mark.parametrize(
    ("state", "discrete", "alias"),
    [
        (True, False, "ContinuousState"),
        (True, True, "DiscreteState"),
        (False, False, "ContinuousAction"),
        (False, True, "DiscreteAction"),
    ],
)
def test_role_alias_follows_role_and_kind(
    *, state: bool, discrete: bool, alias: str
) -> None:
    assert role_alias(state=state, discrete=discrete) == alias


def test_a_process_is_read_under_the_continuous_alias() -> None:
    """A process has a discrete solve topology but is read at its node values."""
    variables = Variables(
        info=frozendict(
            {
                "shock": VariableInfo(
                    kind="state", topology="discrete", is_process=True
                ),
                "health": VariableInfo(
                    kind="state", topology="discrete", is_process=False
                ),
                "work": VariableInfo(
                    kind="action", topology="discrete", is_process=False
                ),
                "c": VariableInfo(
                    kind="action", topology="continuous", is_process=False
                ),
            }
        ),
        order=("shock", "health", "work", "c"),
    )
    assert variable_roles(variables) == {
        "shock": "ContinuousState",
        "health": "DiscreteState",
        "work": "DiscreteAction",
        "c": "ContinuousAction",
    }


def _reads_wealth(wealth: ContinuousState) -> FloatND:
    return wealth


def _reads_x_as_float(x: FloatND) -> FloatND:
    return x


def _reads_x_as_int(x: IntND) -> FloatND:
    return x + jnp.asarray(0.0)


def test_a_state_no_function_reads_takes_its_role_alias() -> None:
    assert (
        argument_annotation(
            name="health",
            roles=frozendict({"health": "DiscreteState"}),
            functions=frozendict({"utility": _reads_wealth}),
        )
        == "DiscreteState"
    )


def test_a_derived_name_takes_the_annotation_its_readers_agree_on() -> None:
    assert (
        argument_annotation(
            name="x",
            roles=frozendict({"wealth": "ContinuousState"}),
            functions=frozendict({"f": _reads_x_as_float, "g": _reads_x_as_float}),
        )
        == "FloatND"
    )


def test_readers_that_disagree_are_refused_naming_each() -> None:
    with pytest.raises(
        ModelInitializationError, match=r"'x'(?s:.*)'f'.*FloatND(?s:.*)'g'.*IntND"
    ):
        agreed_annotation(
            name="x",
            functions=frozendict({"f": _reads_x_as_float, "g": _reads_x_as_int}),
        )


def test_a_name_no_function_annotates_has_no_annotation() -> None:
    assert (
        agreed_annotation(name="x", functions=frozendict({"u": _reads_wealth})) is None
    )


# Conditions -------------------------------------------------------------------


def _savings(wealth: ContinuousState) -> FloatND:
    return wealth


def test_a_condition_reads_a_state_no_function_reads_under_its_alias() -> None:
    """The fallback for a name no function annotates was `FloatND`."""
    assert (
        annotation_of(
            pool=frozendict({"savings": _savings}),
            name="health",
            roles=frozendict({"health": "DiscreteState"}),
        )
        == "DiscreteState"
    )


def _unannotated_savings(wealth: ContinuousState):  # noqa: ANN202 - the defect under test
    return wealth


def test_a_condition_refuses_a_producer_without_a_return_annotation() -> None:
    """The fallback for an unannotated producer nobody annotates was `FloatND`."""
    with pytest.raises(ModelInitializationError, match=r"'savings'.*return"):
        annotation_of(
            pool=frozendict({"savings": _unannotated_savings}),
            name="savings",
            roles=frozendict(),
        )


def test_a_runtime_parameter_read_by_a_condition_is_a_continuous_value() -> None:
    assert (
        annotation_of(
            pool=frozendict({"savings": _savings}), name="wage", roles=frozendict()
        )
        == "FloatND"
    )


# Case pieces ------------------------------------------------------------------


def _case_piece(*, health, wealth: ContinuousState) -> FloatND:  # noqa: ANN001 - filled in by the engine
    return wealth * health


def test_a_case_piece_reads_an_unannotated_state_under_its_alias() -> None:
    """The fallback for a state no function annotated was no annotation at all."""
    annotated = _with_inferred_case_annotations(
        function=_case_piece,
        functions=frozendict({"utility": _reads_wealth}),
        roles=frozendict({"health": "DiscreteState", "wealth": "ContinuousState"}),
    )
    assert _signature_annotation(function=annotated, name="health") == "DiscreteState"
    assert _signature_annotation(function=annotated, name="wealth") == "ContinuousState"


# Keepers of the nested endogenous-grid solvers --------------------------------


def _reads_new_car(new_car: FloatND) -> FloatND:
    return new_car


def _reads_new_car_unannotated(new_car):  # noqa: ANN001, ANN202 - the defect under test
    return new_car


def test_the_keeper_reads_the_durable_as_a_continuous_state() -> None:
    """The fallback for a durable no function annotated was `FloatND`."""
    keeper = _keeper_no_adjustment_function(
        durable_state="car",
        outer_post_decision="new_car",
        no_adjustment_func=None,
        functions=frozendict({"resources": _reads_new_car}),
    )
    assert _signature_annotation(function=keeper, name="car") == "ContinuousState"
    assert _signature_annotation(function=keeper, name="return") == "FloatND"


def test_the_keeper_refuses_an_outer_post_decision_no_function_annotates() -> None:
    """The fallback for the keeper's return was `FloatND`."""
    with pytest.raises(ModelInitializationError, match=r"'new_car'.*annotate"):
        _keeper_no_adjustment_function(
            durable_state="car",
            outer_post_decision="new_car",
            no_adjustment_func=None,
            functions=frozendict({"resources": _reads_new_car_unannotated}),
        )


def test_the_keeper_of_a_value_nothing_reads_returns_a_continuous_value() -> None:
    """Nothing in the function graph compares the annotation of an unread value."""
    keeper = _keeper_no_adjustment_function(
        durable_state="car",
        outer_post_decision="new_car",
        no_adjustment_func=None,
        functions=frozendict({"utility": _reads_wealth}),
    )
    assert _signature_annotation(function=keeper, name="return") == "FloatND"


def test_the_nested_keeper_reads_the_durable_as_a_continuous_state() -> None:
    """The fallback for a durable no function annotated was `FloatND`."""
    updated = _with_no_adjustment_outer_function(
        functions=cast(
            "EconFunctionsMapping", frozendict({"resources": _reads_new_car})
        ),
        durable_state="car",
        outer_post_decision="new_car",
        no_adjustment_func=None,
    )
    assert (
        _signature_annotation(function=updated["new_car"], name="car")
        == "ContinuousState"
    )


def test_the_nested_keeper_refuses_an_outer_post_decision_nobody_annotates() -> None:
    """The fallback for the keeper's return was `FloatND`."""
    with pytest.raises(ModelInitializationError, match=r"'new_car'.*annotate"):
        _with_no_adjustment_outer_function(
            functions=cast(
                "EconFunctionsMapping",
                frozendict({"resources": _reads_new_car_unannotated}),
            ),
            durable_state="car",
            outer_post_decision="new_car",
            no_adjustment_func=None,
        )


# Joint transitions ------------------------------------------------------------


def _probabilities() -> FloatND:
    return jnp.array([0.5, 0.5])


def _next_x_unannotated(match) -> ContinuousState:  # noqa: ANN001 - the defect under test
    return match


def _next_x(match: FloatND) -> ContinuousState:
    return match


def _next_y(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _joint(**outputs: UserFunction) -> JointTransition:
    return JointTransition(
        support_size=2,
        support=jnp.array([0.0, 1.0]),
        probabilities=_probabilities,
        outputs=outputs,
        output_order=tuple(outputs),
    )


def test_a_joint_node_read_without_an_annotation_is_refused() -> None:
    """Such a reader made the node's annotation `no_annotation_found`."""
    with pytest.raises(ModelInitializationError, match=r"'match'.*annotate"):
        _joint_node_annotation(
            kernel_name="match",
            kernel=_joint(x=_next_x_unannotated),
            functions=frozendict(),
        )


def test_a_joint_node_takes_its_readers_annotation() -> None:
    assert (
        _joint_node_annotation(
            kernel_name="match", kernel=_joint(x=_next_x), functions=frozendict()
        )
        == "FloatND"
    )


def test_a_joint_node_nothing_reads_is_annotated_any() -> None:
    """Nothing in the function graph compares the annotation of an unread node."""
    assert (
        _joint_node_annotation(
            kernel_name="match", kernel=_joint(y=_next_y), functions=frozendict()
        )
        == "Any"
    )


# Supplied shocks --------------------------------------------------------------


def _lottery(*, origin: SupportOrigin, node_annotation: str) -> TransitionLotteryInfo:
    return TransitionLotteryInfo(
        name="next_shock",
        qualified_name="target__next_shock",
        support_provider=None,
        support_signature=SupportSignature(size=2),
        probabilities=_probabilities,
        support_origin=origin,
        lifetime=LotteryLifetime.TRANSITION_LOCAL,
        persisted_state=None,
        support_params=ParameterBinding(),
        probability_params=ParameterBinding(),
        weight_name="weight_target__next_shock",
        node_annotation=node_annotation,
    )


@categorical(ordered=False)
class _Codes:
    low: ScalarInt
    high: ScalarInt


def test_the_target_grid_decides_the_kind_of_a_supplied_shock() -> None:
    """A node annotation no longer overrides the target's continuous grid."""
    lottery = _lottery(origin=SupportOrigin.DECLARED, node_annotation="DiscreteState")
    assert not supplied_draw_is_discrete(
        target_grid=LinSpacedGrid(start=0.0, stop=1.0, n_points=2), lottery=lottery
    )
    assert supplied_draw_is_discrete(
        target_grid=DiscreteGrid(category_class=_Codes), lottery=lottery
    )


@pytest.mark.parametrize(
    ("node_annotation", "discrete"),
    [("DiscreteState", True), ("ContinuousState", False)],
)
def test_a_draw_from_the_source_keeps_the_kind_of_its_declaration(
    *, node_annotation: str, discrete: bool
) -> None:
    lottery = _lottery(
        origin=SupportOrigin.SOURCE_PROCESS, node_annotation=node_annotation
    )
    assert supplied_draw_is_discrete(target_grid=None, lottery=lottery) is discrete


def test_a_supplied_shock_with_neither_grid_nor_source_draw_is_refused() -> None:
    lottery = _lottery(origin=SupportOrigin.DECLARED, node_annotation="DiscreteState")
    with pytest.raises(ModelInitializationError, match=r"next_shock"):
        supplied_draw_is_discrete(target_grid=None, lottery=lottery)


# Gates and route projections --------------------------------------------------


@categorical(ordered=True)
class _Work:
    leisure: ScalarInt
    work: ScalarInt


@categorical(ordered=False)
class _RegimeId:
    source: ScalarInt
    target: ScalarInt
    fallback: ScalarInt


_X = LinSpacedGrid(start=0.0, stop=2.0, n_points=2)


def _prob_one(age: FloatND) -> FloatND:
    return jnp.ones_like(age, dtype=float)


def _utility_source(*, x: ContinuousState, work: DiscreteAction) -> FloatND:
    return jnp.zeros_like(x) * work


def _utility_terminal(x: ContinuousState) -> FloatND:
    return jnp.zeros_like(x)


def _gate_reads_x_as_float(x: FloatND) -> BoolND:
    return x > 1.0


def _projection_reads_x_as_float(x: FloatND) -> ContinuousState:
    return x


def test_a_gate_and_its_projection_read_target_states_under_their_alias() -> None:
    """Both run on the target's grid; neither was checked before."""
    with pytest.raises(ModelInitializationError) as error:
        Model(
            edges={
                "source": Transition(
                    targets={"target": 40, "fallback": 40},
                    law=ByAge(
                        cases={40: {"target": StochasticTransition(func=_prob_one)}}
                    ),
                    gates={
                        "target": Gate(
                            predicate=_gate_reads_x_as_float,
                            routes={
                                "only": MemberRoute(
                                    fallback=ProjectedRegimeValue(
                                        regime="fallback",
                                        projection={"x": _projection_reads_x_as_float},
                                    )
                                )
                            },
                        )
                    },
                )
            },
            regimes={
                "source": Regime(
                    states={"x": _X},
                    state_transitions={"x": fixed_transition("x")},
                    actions={"work": DiscreteGrid(category_class=_Work)},
                    functions={"utility": _utility_source},
                ),
                "target": Regime(
                    states={"x": _X}, functions={"utility": _utility_terminal}
                ),
                "fallback": Regime(
                    states={"x": _X}, functions={"utility": _utility_terminal}
                ),
            },
            ages=AgeGrid(start=40, inclusive_stop=50, step="5Y"),
            regime_id_class=_RegimeId,
            initial_nodes={40: "source"},
        )
    message = str(error.value)
    assert "gates['target'].predicate', argument 'x': FloatND" in message
    assert "routes['only'].projection['x']', argument 'x': FloatND" in message
