"""Behavior of the `AgeSpecializedFunction` period-specialization wiring.

Two contracts, promoted from the Pro-review counterexample RT1:

- the shared signature recursion keys on every node and recurses into pylcm's
  nested transition tree, so periods with different policy closures never
  false-share a compiled program; and
- the `Regime` validator rejects — loudly, before any program is built — the two
  specialized-transition compositions v1 does not support.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.regime_building.age_specialization import (
    _tree_signature,
)
from _lcm.regime_building.processing import _fail_if_phase_state_nodes_disagree
from _lcm.regime_law import bind_regime_law
from _lcm.typing import DataclassInstance
from _lcm.user_regime_validation import (
    _validate_law_consistency,
    _validate_logical_consistency,
)
from lcm import (
    AgeGrid,
    AgeRange,
    CollectiveUtility,
    Decoupled,
    Gate,
    JointTransition,
    LinearAggregator,
    LinSpacedGrid,
    MemberRoute,
    Model,
    ParetoObjective,
    Phased,
    ProjectedRegimeValue,
    Regime,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.composition_actions import (
    CompositionAction,
    Consent,
    Counterparty,
    Destination,
    MutualConsent,
    PCOnActions,
    Transfer,
)
from lcm.condition import Condition
from lcm.exceptions import RegimeInitializationError, ShockDeclarationError
from lcm.grids import DiscreteGrid
from lcm.shocks import Normal
from lcm.transition import (
    AgeSpecializedFunction,
    ByAge,
    PeriodSpecializedFunction,
    StochasticTransition,
)
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    Float1D,
    FloatND,
    ScalarInt,
    UserFunction,
)
from tests.mock_regime import MockRegime


def test_tree_signature_helper_is_invariant_to_key_insertion_order() -> None:
    """`_tree_signature` sorts keys, so insertion order cannot affect the result."""
    tree_a = frozendict({"b": "second", "a": "first"})
    tree_b = frozendict({"a": "first", "b": "second"})

    assert _tree_signature(tree=tree_a, leaf_signature=str) == _tree_signature(
        tree=tree_b, leaf_signature=str
    )


def test_tree_signature_helper_recurses_regardless_of_leaf_signature() -> None:
    """A different `leaf_signature` still descends into nested mappings."""
    nested = frozendict({"outer": frozendict({"inner": "value"})})

    assert _tree_signature(tree=nested, leaf_signature=lambda leaf: len(str(leaf))) == (
        ("outer", (("inner", len("value")),)),
    )


def test_age_specialized_regime_transition_is_rejected(
    binary_category_class: type[DataclassInstance],
) -> None:
    """An age-specialized regime transition law is rejected."""
    law = bind_regime_law(
        transition=AgeSpecializedFunction(
            build=lambda age: lambda b: b,  # noqa: ARG005
            signature=lambda age: ("regime", age),
        )
    )
    regime = MockRegime(
        actions={"a": DiscreteGrid(category_class=binary_category_class)},
        states={"b": DiscreteGrid(category_class=binary_category_class)},
        state_transitions={"b": lambda b: b},
        functions={"utility": lambda a, b: None},  # noqa: ARG005
    )

    with pytest.raises(
        RegimeInitializationError,
        match=r"A regime transition law cannot be an `AgeSpecializedFunction`",
    ):
        _validate_law_consistency(
            regime=regime, transition=law.decomposed_transition, terminal=law.terminal
        )


def test_markov_transition_wrapping_age_specialized_is_rejected(
    binary_category_class: type[DataclassInstance],
) -> None:
    """A stochastic transition whose probability law is policy-specialized.

    `StochasticTransition(func=AgeSpecializedFunction(...))` is out of scope for v1 and
    must raise.
    """
    regime = MockRegime(
        actions={"a": DiscreteGrid(category_class=binary_category_class)},
        states={"b": DiscreteGrid(category_class=binary_category_class)},
        state_transitions={
            "b": StochasticTransition(
                func=AgeSpecializedFunction(
                    build=lambda age: lambda b: b,  # noqa: ARG005
                    signature=lambda age: ("stochastic", age),
                )
            )
        },
        functions={"utility": lambda a, b: None},  # noqa: ARG005
    )

    with pytest.raises(RegimeInitializationError):
        _validate_logical_consistency(regime)


def test_age_specialized_deterministic_state_transition_is_rejected(
    binary_category_class: type[DataclassInstance],
) -> None:
    """A deterministic state transition cannot itself be `AgeSpecializedFunction`.

    Policy-dependent laws of motion are expressed as a plain transition reading an
    `AgeSpecializedFunction` helper function; a direct marker in
    `state_transitions` must raise before any program is built.
    """
    regime = MockRegime(
        actions={"a": DiscreteGrid(category_class=binary_category_class)},
        states={"b": DiscreteGrid(category_class=binary_category_class)},
        state_transitions={
            "b": AgeSpecializedFunction(
                build=lambda age: lambda b: b,  # noqa: ARG005
                signature=lambda age: ("deterministic", age),
            )
        },
        functions={"utility": lambda a, b: None},  # noqa: ARG005
    )

    with pytest.raises(RegimeInitializationError):
        _validate_logical_consistency(regime)


def test_age_specialized_in_terminal_regime_is_rejected(
    binary_category_class: type[DataclassInstance],
) -> None:
    """A terminal regime cannot contain `AgeSpecializedFunction` functions/constraints.

    The terminal value program is built once and shared across all periods, so a
    policy-specialized terminal function must raise instead of silently using one
    age's closure.
    """
    law = bind_regime_law(transition=None)
    regime = MockRegime(
        states={"b": DiscreteGrid(category_class=binary_category_class)},
        terminal=True,
        functions={
            "utility": AgeSpecializedFunction(
                build=lambda age: lambda b: b,  # noqa: ARG005
                signature=lambda age: ("terminal", age),
            )
        },
    )

    with pytest.raises(RegimeInitializationError):
        _validate_law_consistency(
            regime=regime, transition=law.decomposed_transition, terminal=law.terminal
        )


def test_regime_transition_reading_age_specialized_helper_is_rejected(
    binary_category_class: type[DataclassInstance],
) -> None:
    """A plain regime transition cannot read an `AgeSpecializedFunction` helper.

    Regime-transition probabilities are built once, not per period, so a
    policy-specialized value flowing into `next_regime` would silently reuse one
    age's policy closure across all periods. It must raise instead.
    """

    def next_regime(policy_threshold: FloatND) -> FloatND:
        return policy_threshold

    law = bind_regime_law(transition=StochasticTransition(func=next_regime))
    regime = MockRegime(
        actions={"a": DiscreteGrid(category_class=binary_category_class)},
        states={"b": DiscreteGrid(category_class=binary_category_class)},
        functions={
            "utility": lambda a, b: None,  # noqa: ARG005
            "policy_threshold": AgeSpecializedFunction(
                build=lambda age: lambda b: age,  # noqa: ARG005
                signature=lambda age: ("threshold", age),
            ),
        },
    )

    with pytest.raises(RegimeInitializationError):
        _validate_law_consistency(
            regime=regime, transition=law.decomposed_transition, terminal=law.terminal
        )


def test_regime_transition_reading_age_specialized_constraint_is_rejected(
    binary_category_class: type[DataclassInstance],
) -> None:
    """A plain regime transition cannot read an `AgeSpecializedFunction` in
    `constraints`.

    `constraints` is an equally supported home for `AgeSpecializedFunction` as
    `functions` (the sibling error message for a bare-marker transition explicitly
    names both), so the ancestor walk that detects a transition reading a
    specialized value must scan `constraints` too, not just `functions`.
    """

    def next_regime(policy_threshold: FloatND) -> FloatND:
        return policy_threshold

    law = bind_regime_law(transition=StochasticTransition(func=next_regime))
    regime = MockRegime(
        actions={"a": DiscreteGrid(category_class=binary_category_class)},
        states={"b": DiscreteGrid(category_class=binary_category_class)},
        functions={"utility": lambda a, b: None},  # noqa: ARG005
        constraints={
            "policy_threshold": AgeSpecializedFunction(
                build=lambda age: lambda b: age,  # noqa: ARG005
                signature=lambda age: ("threshold", age),
            ),
        },
    )

    with pytest.raises(RegimeInitializationError):
        _validate_law_consistency(
            regime=regime, transition=law.decomposed_transition, terminal=law.terminal
        )


def test_regime_transition_with_transitive_age_specialized_ancestor_is_rejected(
    binary_category_class: type[DataclassInstance],
) -> None:
    """The regime-transition guard follows dependencies through plain functions.

    `next_regime` reads a plain function which itself reads an `AgeSpecializedFunction`
    helper; the policy dependency is transitive but just as unsound, so it must
    raise.
    """

    def eligibility(policy_threshold: FloatND) -> FloatND:
        return policy_threshold

    def next_regime(eligibility: FloatND) -> FloatND:
        return eligibility

    law = bind_regime_law(transition=StochasticTransition(func=next_regime))
    regime = MockRegime(
        actions={"a": DiscreteGrid(category_class=binary_category_class)},
        states={"b": DiscreteGrid(category_class=binary_category_class)},
        functions={
            "utility": lambda a, b: None,  # noqa: ARG005
            "eligibility": eligibility,
            "policy_threshold": AgeSpecializedFunction(
                build=lambda age: lambda b: age,  # noqa: ARG005
                signature=lambda age: ("threshold", age),
            ),
        },
    )

    with pytest.raises(RegimeInitializationError):
        _validate_law_consistency(
            regime=regime, transition=law.decomposed_transition, terminal=law.terminal
        )


def _nodes(*values: float) -> Float1D:
    """Return a node array shaped like a resolved age-specialized grid axis.

    The dtype is the suite's active precision, not a pinned one: the guard
    compares node arrays exactly, and that has to hold in whichever float
    format the model is actually built in.
    """
    return jnp.asarray(values)


def _table(
    mapping: dict[int, dict[str, Float1D]],
) -> frozendict[int, frozendict[str, Float1D]]:
    """Return a per-period node table in the immutable form the phases carry."""
    return frozendict(
        {period: frozendict(states) for period, states in mapping.items()}
    )


def test_agreeing_phase_state_nodes_are_accepted() -> None:
    """A regime whose two phases resolve the same nodes per period builds."""
    table = _table({0: {"illiquid": _nodes(0.0, 1.0, 2.0)}})

    _fail_if_phase_state_nodes_disagree(
        regime_name="working",
        solve_nodes=table,
        simulate_axes=_table({0: {"illiquid": _nodes(0.0, 1.0, 2.0)}}),
    )


def test_an_age_invariant_regime_carries_no_node_tables_and_is_accepted() -> None:
    """A regime with no age-specialized state resolves `None` in both phases."""
    _fail_if_phase_state_nodes_disagree(
        regime_name="working", solve_nodes=None, simulate_axes=None
    )


def test_phase_state_nodes_differing_in_value_are_rejected() -> None:
    """Two phases resolving different nodes for one period's state is refused."""
    with pytest.raises(RegimeInitializationError, match="illiquid"):
        _fail_if_phase_state_nodes_disagree(
            regime_name="working",
            solve_nodes=_table({0: {"illiquid": _nodes(0.0, 1.0, 2.0)}}),
            simulate_axes=_table({0: {"illiquid": _nodes(0.0, 1.0, 9.0)}}),
        )


def test_a_node_table_present_in_only_one_phase_is_rejected() -> None:
    """A regime whose solve resolves per-period nodes and whose simulation does
    not is refused, rather than letting simulation fall back to the published
    grid and admit against different endpoints than the solve certified."""
    with pytest.raises(RegimeInitializationError, match="working"):
        _fail_if_phase_state_nodes_disagree(
            regime_name="working",
            solve_nodes=_table({0: {"illiquid": _nodes(0.0, 1.0, 2.0)}}),
            simulate_axes=None,
        )


def test_phase_state_nodes_differing_in_length_are_rejected() -> None:
    """Two phases resolving a different number of nodes for one state is refused."""
    with pytest.raises(RegimeInitializationError, match="illiquid"):
        _fail_if_phase_state_nodes_disagree(
            regime_name="working",
            solve_nodes=_table({0: {"illiquid": _nodes(0.0, 1.0, 2.0)}}),
            simulate_axes=_table({0: {"illiquid": _nodes(0.0, 2.0)}}),
        )


def test_a_node_disagreement_names_the_offending_values() -> None:
    """The refusal reports where two equal-length axes part and what they hold.

    Two axes of the same length differ somewhere in their values, so a message
    quoting only their shapes names the same shape twice and says nothing about
    the disagreement it is diagnosing.
    """
    with pytest.raises(RegimeInitializationError, match="index 2"):
        _fail_if_phase_state_nodes_disagree(
            regime_name="working",
            solve_nodes=_table({0: {"illiquid": _nodes(0.0, 1.0, 2.0)}}),
            simulate_axes=_table({0: {"illiquid": _nodes(0.0, 1.0, 9.0)}}),
        )


@categorical(ordered=False)
class _LifeRegimeId:
    start: ScalarInt
    couple: ScalarInt
    single: ScalarInt
    couple_end: ScalarInt
    single_end: ScalarInt


def _log_utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _final_utility(wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def _one() -> FloatND:
    return jnp.asarray(1.0)


def _wealth_is_positive(wealth: ContinuousState) -> BoolND:
    return wealth > 0


def _same_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _draws() -> FloatND:
    return jnp.array([0.0, 1.0])


def _draw_probabilities() -> FloatND:
    return jnp.array([0.5, 0.5])


def _wealth_after_draw(*, wealth: ContinuousState, draw: FloatND) -> ContinuousState:
    return wealth + draw


def _same_wealth_at_age(age: float) -> UserFunction:  # noqa: ARG001
    return _same_wealth


def _age_signature(age: float) -> float:
    return age


_MARKER = AgeSpecializedFunction(build=_same_wealth_at_age, signature=_age_signature)


def _single_end_draw(
    *,
    support: UserFunction = _draws,
    probabilities: Callable[..., FloatND] = _draw_probabilities,
    output: UserFunction = _wealth_after_draw,
) -> JointTransition:
    return JointTransition(
        support_size=2,
        support=support,
        probabilities=probabilities,
        outputs={"wealth": output},
    )


def _couple_gate(
    *,
    predicate: UserFunction = _wealth_is_positive,
    fallback: UserFunction = _same_wealth,
    simulated_fallback: UserFunction = _same_wealth,
) -> Gate:
    return Gate(
        predicate=predicate,
        routes={
            "self": MemberRoute(
                target_member="f",
                fallback=Phased(
                    solve=ProjectedRegimeValue(
                        regime="single", projection={"wealth": fallback}
                    ),
                    simulate=ProjectedRegimeValue(
                        regime="single", projection={"wealth": simulated_fallback}
                    ),
                ),
            )
        },
    )


def _separation(
    *,
    projection: UserFunction = _same_wealth,
    simulated_projection: UserFunction = _same_wealth,
    adjustment: UserFunction = _one,
    available: UserFunction = _wealth_is_positive,
    transfer: UserFunction | None = None,
) -> CompositionAction:
    destination = Destination(
        regime="single",
        projection=Phased(
            solve={"wealth": projection}, simulate={"wealth": simulated_projection}
        ),
        utility_adjustment=adjustment,
    )
    return CompositionAction(
        rule=PCOnActions()
        if transfer is None
        else MutualConsent(
            transfer=Transfer(
                name="share",
                candidates=LinSpacedGrid(start=0.0, stop=1.0, n_points=3),
                default=transfer,
                increasing_favours="f",
            )
        ),
        available=available,
        destinations={"f": destination, "m": destination},
    )


def _marriage_with_marked_counterparty() -> CompositionAction:
    return CompositionAction(
        destinations={
            "self": Destination(
                regime="couple", role="f", projection={"wealth": _same_wealth}
            )
        },
        rule=Consent(
            counterparty=Counterparty(
                regime="single", role="m", projection={"wealth": _MARKER}
            )
        ),
    )


def _build_life_model(
    *,
    model_aggregator: UserFunction = LinearAggregator(),
    couple_aggregator: UserFunction
    | Phased
    | Decoupled
    | dict[str, UserFunction]
    | None = None,
    weight: UserFunction = _one,
    gate: Gate | None = None,
    separation: CompositionAction | None = None,
    marriage: CompositionAction | None = None,
    draw: JointTransition | Phased | None = None,
    limit: Condition | None = None,
    single_utility: UserFunction = _log_utility,
) -> Model:
    """A single person who may form a couple, which may separate."""
    wealth = LinSpacedGrid(start=1.0, stop=5.0, n_points=5)
    actions = {"consumption": LinSpacedGrid(start=0.5, stop=1.0, n_points=3)}
    return Model(
        regimes={
            "start": Regime(
                states={"wealth": wealth},
                actions=actions,
                state_transitions={"wealth": fixed_transition("wealth")},
                functions={"utility": _log_utility},
                composition_action=marriage,
            ),
            "couple": Regime(
                states={"wealth": wealth},
                actions=actions,
                state_transitions={"wealth": fixed_transition("wealth")},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"f": _log_utility, "m": _log_utility},
                        tie_order=("f", "m"),
                        objective=ParetoObjective(weights={"f": weight, "m": 1.0}),
                    )
                },
                koopmans_aggregator=couple_aggregator,
                composition_action=separation or _separation(),
            ),
            "single": Regime(
                states={"wealth": wealth},
                actions=actions,
                functions={"utility": single_utility},
                constraints={} if limit is None else {"limit": limit},
                joint_transitions={"single_end": {"draw": draw or _single_end_draw()}},
            ),
            "couple_end": Regime(
                states={"wealth": wealth},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"f": _final_utility, "m": _final_utility},
                        tie_order=("f", "m"),
                    )
                },
            ),
            "single_end": Regime(
                states={"wealth": wealth}, functions={"utility": _final_utility}
            ),
        },
        regime_id_class=_LifeRegimeId,
        koopmans_aggregator=model_aggregator,
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        initial_nodes={0: "start"},
        edges={
            "start": Transition(
                law=ByAge(
                    cases={
                        AgeRange(exclusive_stop=1): {
                            "couple": StochasticTransition(func=_one)
                        }
                    }
                ),
                gates={"couple": gate or _couple_gate()},
            ),
            "couple": {"couple_end": 1},
            "single": {"single_end": 1},
        },
    )


class _LifeDeclarations(TypedDict, total=False):
    """The slot of `_build_life_model` a case fills."""

    model_aggregator: UserFunction
    couple_aggregator: UserFunction | Phased | Decoupled | dict[str, UserFunction]
    weight: UserFunction
    gate: Gate
    separation: CompositionAction
    marriage: CompositionAction
    draw: JointTransition | Phased
    limit: Condition
    single_utility: UserFunction


_COUPLE = "regimes['couple']"
_SEPARATION = f"{_COUPLE}.composition_action"
_MARRIAGE = "regimes['start'].composition_action"
_GATE = "edges['start'].gates['couple']"
_DRAW = "regimes['single'].joint_transitions['single_end']['draw']"


@pytest.mark.parametrize(
    ("declarations", "place"),
    [
        ({"model_aggregator": _MARKER}, "koopmans_aggregator"),
        ({"couple_aggregator": _MARKER}, f"{_COUPLE}.koopmans_aggregator"),
        (
            {"couple_aggregator": Phased(solve=LinearAggregator(), simulate=_MARKER)},
            f"{_COUPLE}.koopmans_aggregator.simulate",
        ),
        (
            {"couple_aggregator": {"f": _MARKER, "m": LinearAggregator()}},
            f"{_COUPLE}.koopmans_aggregator['f']",
        ),
        (
            {
                "couple_aggregator": Decoupled(
                    objective=_MARKER, value=LinearAggregator()
                )
            },
            f"{_COUPLE}.koopmans_aggregator.objective",
        ),
        (
            {
                "couple_aggregator": Decoupled(
                    objective=LinearAggregator(), value=_MARKER
                )
            },
            f"{_COUPLE}.koopmans_aggregator.value",
        ),
        ({"weight": _MARKER}, f"{_COUPLE}.pareto_objective.weights['f']"),
        ({"gate": _couple_gate(predicate=_MARKER)}, f"{_GATE}.predicate"),
        (
            {"gate": _couple_gate(fallback=_MARKER)},
            f"{_GATE}.routes['self'].fallback.solve.projection['wealth']",
        ),
        (
            {"gate": _couple_gate(simulated_fallback=_MARKER)},
            f"{_GATE}.routes['self'].fallback.simulate.projection['wealth']",
        ),
        (
            {"separation": _separation(projection=_MARKER)},
            f"{_SEPARATION}.destinations['f'].projection.solve['wealth']",
        ),
        (
            {"separation": _separation(simulated_projection=_MARKER)},
            f"{_SEPARATION}.destinations['m'].projection.simulate['wealth']",
        ),
        (
            {"separation": _separation(adjustment=_MARKER)},
            f"{_SEPARATION}.destinations['f'].utility_adjustment",
        ),
        (
            {"separation": _separation(available=_MARKER)},
            f"{_SEPARATION}.available",
        ),
        (
            {"separation": _separation(transfer=_MARKER)},
            f"{_SEPARATION}.rule.transfer.default",
        ),
        (
            {"marriage": _marriage_with_marked_counterparty()},
            f"{_MARRIAGE}.rule.counterparty.projection['wealth']",
        ),
        ({"draw": _single_end_draw(support=_MARKER)}, f"{_DRAW}.support"),
        (
            {"draw": _single_end_draw(probabilities=_MARKER)},
            f"{_DRAW}.probabilities",
        ),
        (
            {"draw": _single_end_draw(output=_MARKER)},
            f"{_DRAW}.outputs['wealth']",
        ),
        (
            {
                "draw": Phased(
                    solve=_single_end_draw(), simulate=_single_end_draw(output=_MARKER)
                )
            },
            f"{_DRAW}.simulate.outputs['wealth']",
        ),
        (
            {"limit": ~Condition.from_callable(_MARKER)},
            "regimes['single'].constraints['limit'].expression.operand.func",
        ),
        (
            {"single_utility": Condition.from_callable(_MARKER)},
            "regimes['single'].functions['utility'].expression.func",
        ),
    ],
)
def test_age_specialized_function_is_refused_with_its_place(
    *,
    declarations: _LifeDeclarations,
    place: str,
) -> None:
    """`Model(...)` names the place and what to write instead."""
    message = (
        f"{place}: an `AgeSpecializedFunction` is not supported here. Write a plain "
        "function that reads `age` instead."
    )
    with pytest.raises(RegimeInitializationError, match=re.escape(message)):
        _build_life_model(**declarations)


@pytest.mark.parametrize("parameter", ["mu", "sigma"])
def test_age_specialized_shock_parameter_is_refused_with_its_place(
    parameter: str,
) -> None:
    """A shock law names the parameter and what to write instead."""
    message = (
        f"Normal.{parameter}: an `AgeSpecializedFunction` is not supported here. Write "
        "a plain function that reads `age` instead."
    )
    values = {"mu": 0.0, "sigma": 1.0, parameter: _MARKER}
    with pytest.raises(ShockDeclarationError, match=re.escape(message)):
        Normal(mu=values["mu"], sigma=values["sigma"])


def _log_utility_at_age(age: float) -> UserFunction:  # noqa: ARG001
    return _log_utility


def _add_discounted_value(*, utility: FloatND, CE: FloatND) -> FloatND:
    return utility + 0.9 * CE


@dataclass(frozen=True)
class _Preferences:
    """A Koopmans aggregator that also keeps the period utility it goes with."""

    period_utility: AgeSpecializedFunction

    def __call__(self, *, utility: FloatND, CE: FloatND) -> FloatND:
        return _add_discounted_value(utility=utility, CE=CE)


def test_age_specialized_function_kept_by_a_user_s_callable_is_accepted() -> None:
    """What a user's callable object stores is not a function of the model."""
    preferences = _Preferences(
        period_utility=AgeSpecializedFunction(
            build=_log_utility_at_age, signature=_age_signature
        )
    )
    model = _build_life_model(
        model_aggregator=preferences, single_utility=preferences.period_utility
    )
    reference = _build_life_model(model_aggregator=_add_discounted_value)
    value, reference_value = (
        m.solve(params={}, log_level="off").values[1]["single"]
        for m in (model, reference)
    )
    np.testing.assert_array_equal(value, reference_value)


def test_period_specialized_state_transition_is_told_to_read_period() -> None:
    """A regime refuses the marker in a state law and names the model's clock."""
    message = (
        "state_transitions['wealth'].func: a `PeriodSpecializedFunction` is not "
        "supported here. Write a plain function that reads `period` instead."
    )
    with pytest.raises(RegimeInitializationError, match=re.escape(message)):
        Regime(
            states={"wealth": LinSpacedGrid(start=1.0, stop=5.0, n_points=5)},
            state_transitions={
                "wealth": StochasticTransition(
                    func=PeriodSpecializedFunction(
                        build=_same_wealth_at_age, signature=_age_signature
                    )
                )
            },
            functions={"utility": _final_utility},
        )
