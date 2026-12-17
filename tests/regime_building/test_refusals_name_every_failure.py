"""A refusal over declared things names every failure, whatever the mapping order.

Each test builds two failing elements, declares them in both insertion orders and
asserts that the one error raised is the same and names both.
"""

import re
from collections.abc import Callable
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.certainty_equivalent import LinearExpectation
from _lcm.egm.regime_introspection import _annotation_of_arg
from _lcm.params.processing import create_params_template
from _lcm.params.regime_template import (
    _fail_if_an_argument_names_another_regimes_variable,
)
from _lcm.regime_building.broadcast import ModelSlotOrder, ModelSlots, merge_model_slots
from _lcm.regime_building.composite_states import _fail_if_members_are_unsupported
from _lcm.regime_building.finalize import _annotation_for_argument, finalize_regimes
from _lcm.regime_building.fixed_components import _create_splits
from _lcm.regime_building.processing import (
    _fail_if_a_pareto_weight_reads_an_action,
    _fail_if_collective_regime_targets_unsupported,
    _fail_if_gated_edges_invalid,
)
from _lcm.regime_building.Q_and_F import _lookup_reference_params
from _lcm.regime_building.transition_invariants import (
    fail_if_transition_namespaces_are_mixed,
)
from _lcm.regime_building.transitions import collect_state_transitions
from _lcm.regime_building.value_adapter import collect_value_grids
from _lcm.regime_law import RegimeLaw
from _lcm.transition_plans import TargetTransitionPlan
from _lcm.typing import DataclassInstance, TransitionFunction
from lcm import (
    CollectiveUtility,
    DiscreteGrid,
    Gate,
    LinSpacedGrid,
    MemberRoute,
    ParetoObjective,
    ProjectedRegimeValue,
    Regime,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import (
    InvalidNameError,
    ModelInitializationError,
    RegimeInitializationError,
)
from lcm.koopmans_aggregation import LinearAggregator
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    FloatND,
    IntND,
    ParameterName,
    RegimeName,
    ScalarInt,
    UserFunction,
)
from tests.conftest import bind_laws
from tests.regime_building.test_process_params import MockRegime


def _assert_names_both_in_both_orders(
    *, messages: tuple[str, str], first: str, second: str
) -> None:
    assert messages[0] == messages[1]
    assert re.search(f"{first}.*{second}", messages[0], flags=re.DOTALL)


def _next_a_reads_next_y(next_y: FloatND) -> FloatND:
    return next_y


def _next_b_reads_next_y(next_y: FloatND) -> FloatND:
    return next_y + jnp.asarray(1.0)


def _unproduced_read_error(targets: tuple[RegimeName, ...]) -> str:
    laws = {
        "target_a": cast("TransitionFunction", _next_a_reads_next_y),
        "target_b": cast("TransitionFunction", _next_b_reads_next_y),
    }
    transitions = frozendict(
        {target: frozendict({"next_x": laws[target]}) for target in targets}
    )
    plans = frozendict(
        {
            target: TargetTransitionPlan(
                source="source",
                target=target,
                phase="solution",
                lotteries=frozendict(),
                outputs=frozendict(),
                output_order=(),
                lottery_order=(),
            )
            for target in targets
        }
    )
    grid = LinSpacedGrid(start=0.0, stop=1.0, n_points=2)
    with pytest.raises(ModelInitializationError) as info:
        fail_if_transition_namespaces_are_mixed(
            source_regime_name="source",
            transitions=transitions,
            transition_plans=plans,
            processed_functions=frozendict(),
            all_grids=frozendict(
                {target: frozendict({"y": grid}) for target in targets}
            ),
        )
    return str(info.value)


def test_transition_invariants_name_every_unproduced_read() -> None:
    messages = (
        _unproduced_read_error(("target_a", "target_b")),
        _unproduced_read_error(("target_b", "target_a")),
    )
    _assert_names_both_in_both_orders(
        messages=messages, first="'target_a'", second="'target_b'"
    )


@pytest.mark.parametrize("names", [("a", "b"), ("b", "a")])
def test_collect_state_transitions_names_every_state_without_a_law(
    names: tuple[str, str],
) -> None:
    grid = LinSpacedGrid(start=1, stop=10, n_points=5)
    with pytest.raises(RegimeInitializationError) as info:
        collect_state_transitions(
            states=frozendict(dict.fromkeys(names, grid)),
            state_transitions=frozendict(),
        )
    assert re.search(
        "State 'a' has no entry.*State 'b' has no entry",
        str(info.value),
        flags=re.DOTALL,
    )


def _reads_x_as_float(x: FloatND) -> FloatND:
    return x


def _reads_x_as_int(x: IntND) -> FloatND:
    return x + jnp.asarray(0.0)


def _finalize_lookup(functions: frozendict[str, UserFunction]) -> str:
    return _annotation_for_argument(functions=functions, name="x")


def _introspection_lookup(functions: frozendict[str, UserFunction]) -> str:
    return _annotation_of_arg(functions=functions, arg_name="x")


@pytest.mark.parametrize(
    "lookup",
    [_finalize_lookup, _introspection_lookup],
    ids=["finalize", "regime_introspection"],
)
@pytest.mark.parametrize("names", [("f", "g"), ("g", "f")])
def test_annotation_lookup_refuses_disagreeing_functions(
    *, lookup: Callable[[frozendict[str, UserFunction]], str], names: tuple[str, str]
) -> None:
    by_name = {"f": _reads_x_as_float, "g": _reads_x_as_int}
    functions = frozendict({name: by_name[name] for name in names})
    with pytest.raises(
        ModelInitializationError, match=r"'x'(?s:.*)'f'.*FloatND(?s:.*)'g'.*IntND"
    ):
        lookup(functions)


def test_annotation_lookup_returns_the_agreed_annotation() -> None:
    functions = frozendict({"f": _reads_x_as_float, "g": _next_a_reads_next_y})
    assert _annotation_for_argument(functions=functions, name="x") == "FloatND"
    assert _annotation_of_arg(functions=functions, arg_name="x") == "FloatND"


@categorical(ordered=False)
class _Choice:
    a: ScalarInt
    b: ScalarInt


def _zero_utility() -> FloatND:
    return jnp.asarray(0.0)


def _weight_reads_choice(choice: DiscreteAction) -> FloatND:
    return jnp.where(choice == _Choice.a, 0.9, 0.1)


@pytest.mark.parametrize("member_names", [("f", "m"), ("m", "f")])
def test_pareto_weight_check_names_every_member(
    member_names: tuple[str, str],
) -> None:
    regime = Regime(
        actions={"choice": DiscreteGrid(category_class=_Choice)},
        functions={
            "utility": CollectiveUtility(
                utilities=dict.fromkeys(member_names, _zero_utility),
                tie_order=("f", "m"),
                objective=ParetoObjective(
                    weights=dict.fromkeys(member_names, _weight_reads_choice)
                ),
            )
        },
    )
    with pytest.raises(ModelInitializationError, match=r"member 'f'(?s:.*)member 'm'"):
        _fail_if_a_pareto_weight_reads_an_action(regime)


def _couple() -> Regime:
    return Regime(
        functions={
            "utility": CollectiveUtility(
                utilities={"m": _zero_utility, "f": _zero_utility},
                tie_order=("f", "m"),
            )
        },
    )


@pytest.mark.parametrize(
    "targets", [("single_a", "single_b"), ("single_b", "single_a")]
)
def test_collective_target_check_names_every_target(
    targets: tuple[RegimeName, RegimeName],
) -> None:
    single = Regime(functions={"utility": _zero_utility})
    with pytest.raises(NotImplementedError, match=r"'single_a'(?s:.*)'single_b'"):
        _fail_if_collective_regime_targets_unsupported(
            user_regimes=frozendict(
                {"couple": _couple(), **dict.fromkeys(targets, single)}
            ),
            laws=frozendict(
                {
                    "couple": RegimeLaw(transition="single_a"),
                    **{target: RegimeLaw(transition=None) for target in targets},
                }
            ),
            nested_transitions_by_regime=frozendict(
                {"couple": frozendict({target: frozendict() for target in targets})}
            ),
        )


def _always_open() -> BoolND:
    return jnp.ones((), dtype=bool)


def _half() -> FloatND:
    return jnp.asarray(0.5)


def _identity_wage(wage: ContinuousState) -> ContinuousState:
    return wage


@pytest.mark.parametrize("targets", [("gone_a", "gone_b"), ("gone_b", "gone_a")])
def test_gated_edge_check_names_every_edge(
    targets: tuple[RegimeName, RegimeName],
) -> None:
    gate = Gate(
        predicate=_always_open,
        routes={
            "self": MemberRoute(
                fallback=ProjectedRegimeValue(
                    regime="src", projection={"wage": _identity_wage}
                )
            )
        },
    )
    with pytest.raises(
        ModelInitializationError,
        match=r"into 'gone_a': the target regime(?s:.*)into 'gone_b': the target",
    ):
        _fail_if_gated_edges_invalid(
            user_regimes=frozendict(
                {"src": Regime(functions={"utility": _zero_utility})}
            ),
            laws=bind_laws(
                {
                    "src": Transition(
                        law=dict.fromkeys(targets, _half),
                        gates=dict.fromkeys(targets, gate),
                    )
                }
            ),
            representative_user_regimes=frozendict(),
            regime_to_v_interpolation_info=frozendict(),
            regimes_to_active_periods=frozendict(),
            gated_source_periods=frozendict(),
        )


def _incomplete_finalize(names: tuple[str, str]) -> None:
    regime = Regime(functions={"helper": _zero_utility})
    finalize_regimes(
        user_regimes=frozendict(dict.fromkeys(names, regime)),
        laws=frozendict({name: RegimeLaw(transition=None) for name in names}),
        derived_categoricals=frozendict(),
        koopmans_aggregator=LinearAggregator(),
        certainty_equivalent=LinearExpectation(),
    )


@pytest.mark.parametrize("names", [("a", "b"), ("b", "a")])
def test_finalize_names_every_incomplete_regime(names: tuple[str, str]) -> None:
    with pytest.raises(
        RegimeInitializationError,
        match=r"In regime 'a': A 'utility'(?s:.*)In regime 'b': A 'utility'",
    ):
        _incomplete_finalize(names)


@pytest.mark.parametrize("names", [("c", "d"), ("d", "c")])
def test_finalize_names_every_derived_categorical_conflict(
    names: tuple[str, str],
) -> None:
    grid = DiscreteGrid(category_class=_Choice)
    categoricals = dict.fromkeys(names, grid)
    with pytest.raises(
        ModelInitializationError,
        match=r"derived_categoricals\['c'\](?s:.*)derived_categoricals\['d'\]",
    ):
        finalize_regimes(
            user_regimes=frozendict(
                {
                    "r": Regime(
                        functions={"utility": _zero_utility},
                        derived_categoricals=categoricals,
                    )
                }
            ),
            laws=frozendict({"r": RegimeLaw(transition=None)}),
            derived_categoricals=frozendict(categoricals),
            koopmans_aggregator=LinearAggregator(),
            certainty_equivalent=LinearExpectation(),
        )


@pytest.mark.parametrize("names", [("a", "b"), ("b", "a")])
def test_broadcast_names_every_regime_without_its_outputs(
    names: tuple[str, str],
) -> None:
    regime = Regime(
        functions={"utility": _zero_utility}, output_only_functions=("report",)
    )
    with pytest.raises(
        RegimeInitializationError, match=r"Regime 'a' does not(?s:.*)Regime 'b' does"
    ):
        merge_model_slots(
            user_regimes=frozendict(dict.fromkeys(names, regime)),
            laws=frozendict({name: RegimeLaw(transition=None) for name in names}),
            model_slots=ModelSlots(),
            model_order=ModelSlotOrder(),
        )


@pytest.mark.parametrize("args", [("x", "y"), ("y", "x")])
def test_reference_params_lookup_names_every_missing_helper(
    args: tuple[ParameterName, ParameterName],
) -> None:
    with pytest.raises(KeyError, match=r"'ref__p_x', 'ref__p_y'"):
        _lookup_reference_params(
            qnames=frozendict({arg: f"ref__p_{arg}" for arg in args}),
            regime_to_params=frozendict(
                {"ref": frozendict({"other": jnp.asarray(1.0)})}
            ),
            ref_regime="ref",
        )


@pytest.mark.parametrize("functions", [("fun_0", "fun_1"), ("fun_1", "fun_0")])
def test_params_template_names_every_malformed_argument(
    functions: tuple[str, str],
) -> None:
    templates = {"fun_0": {"arg__0": "float"}, "fun_1": {"arg__1": "float"}}
    regimes = frozendict(
        {"regime_0": MockRegime({name: templates[name] for name in functions})}
    )
    with pytest.raises(InvalidNameError, match=r"arg__0(?s:.*)arg__1"):
        create_params_template(regimes=regimes)


@pytest.mark.parametrize("functions", [("f", "g"), ("g", "f")])
def test_regime_template_names_every_foreign_variable(
    functions: tuple[str, str],
) -> None:
    reads = {"f": "x", "g": "y"}
    with pytest.raises(
        ModelInitializationError, match=r"'f' of regime 'r' reads 'x'(?s:.*)'g'"
    ):
        _fail_if_an_argument_names_another_regimes_variable(
            regime_name="r",
            branches=frozendict(
                {name: frozendict({reads[name]: "float"}) for name in functions}
            ),
            variable_owners=frozendict({"x": ("other",), "y": ("other",)}),
        )


@categorical(ordered=False)
class _Small:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=False)
class _Large:
    low: ScalarInt
    mid: ScalarInt
    high: ScalarInt


@pytest.mark.parametrize("member_names", [("a", "b"), ("b", "a")])
def test_composite_members_check_names_every_member(
    member_names: tuple[str, str],
) -> None:
    def _regime(category_class: type[DataclassInstance]) -> Regime:
        return Regime(
            states={
                member: DiscreteGrid(category_class=category_class)
                for member in member_names
            },
            state_transitions={
                member: fixed_transition(member) for member in member_names
            },
            functions={"utility": _zero_utility},
        )

    with pytest.raises(
        ModelInitializationError, match=r"Member 'a' of 'ab'(?s:.*)Member 'b' of"
    ):
        _fail_if_members_are_unsupported(
            name="ab",
            members=member_names,
            regimes=frozendict({"r": _regime(_Small), "s": _regime(_Large)}),
        )


@pytest.mark.parametrize("names", [("x", "y"), ("y", "x")])
def test_fixed_component_splits_name_every_taken_name(names: tuple[str, str]) -> None:
    with pytest.raises(
        RegimeInitializationError, match=r"of 'x' needs(?s:.*)of 'y' needs"
    ):
        _create_splits(
            regimes=frozendict(),
            groups=frozendict(dict.fromkeys(names, (0, 1))),
            occupied=frozenset({"x_rest", "y_rest"}),
        )


@pytest.mark.parametrize("names", [("x", "y"), ("y", "x")])
def test_value_grids_name_every_differing_declaration(
    names: tuple[str, str],
) -> None:
    def _regime(values: tuple[int, ...]) -> Regime:
        return Regime(
            states={name: DiscreteGrid(values=np.array(values)) for name in names},
            state_transitions={name: fixed_transition(name) for name in names},
            functions={"utility": _zero_utility},
        )

    with pytest.raises(RegimeInitializationError, match=r"'x' is a(?s:.*)'y' is a"):
        collect_value_grids(
            regimes=frozendict({"a": _regime((0, 1)), "b": _regime((0, 1, 2))}),
            derived_categoricals=frozendict(),
        )
