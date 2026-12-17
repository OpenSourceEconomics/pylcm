"""Test Regime class validation."""

import dataclasses
import inspect
import re
from collections.abc import Callable, Mapping
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pytest
from dags import rename_arguments
from dags.tree import QNAME_DELIMITER

from _lcm.regime_building.finalize import finalize_regimes
from _lcm.regime_building.transitions import (
    _IdentityTransition,
    collect_state_transitions,
)
from _lcm.regime_law import RegimeLawDeclaration, bind_regime_law
from _lcm.user_regime_validation import validate_regime_law
from _lcm.utils.containers import ensure_containers_are_immutable
from _lcm.utils.error_messages import path_segment_name_errors
from lcm import (
    AgeRange,
    CollectiveUtility,
    DeterministicTransition,
    DiscreteGrid,
    Gate,
    InitialNodes,
    LinearAggregator,
    LinearExpectation,
    LinSpacedGrid,
    MemberRoute,
    Model,
    Phased,
    ProjectedRegimeValue,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.ages import AgeGrid
from lcm.exceptions import (
    InvalidNameError,
    ModelInitializationError,
    RegimeInitializationError,
)
from lcm.grids import IrregSpacedGrid
from lcm.regime import (
    ActionEntry,
    FunctionEntry,
    RegimeReplacement,
    StateEntry,
    StateTransitionEntry,
    StochasticTransition,
)
from lcm.regime import Regime as UserRegime
from lcm.typing import (
    ActionName,
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    FunctionName,
    RegimeName,
    ScalarInt,
    StateName,
    UserFunction,
)
from tests.conftest import DECIMAL_PRECISION


def utility(consumption: ContinuousAction) -> FloatND:
    return consumption


def next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _zero() -> FloatND:
    return jnp.asarray(0.0)


def _one() -> FloatND:
    return jnp.asarray(1.0)


def _first_regime() -> int:
    return 0


def _wealth_utility(wealth: ContinuousState) -> FloatND:
    return wealth


def _half_wealth_utility(wealth: ContinuousState) -> FloatND:
    return wealth * 0.5


def _bequest_utility(
    *, wealth: ContinuousState, bequest_share: ContinuousAction
) -> FloatND:
    return wealth * bequest_share


def _positive_consumption(consumption: ContinuousAction) -> BoolND:
    return consumption > 0


def _before_age_five(age: FloatND) -> BoolND:
    return age < 5


def _education_utility(education: DiscreteState) -> FloatND:
    return education


def _status_utility(status: DiscreteState) -> FloatND:
    return status


WEALTH_GRID = LinSpacedGrid(start=1, stop=10, n_points=5)
CONSUMPTION_GRID = LinSpacedGrid(start=1, stop=5, n_points=5)


def test_regime_name_does_not_contain_separator() -> None:
    """Regime name validation happens at Model level, not Regime level."""

    @categorical(ordered=False)
    class RegimeId:
        work__test: ScalarInt  # Contains separator — validated at Model level
        dead: ScalarInt

    working = UserRegime(
        functions={"utility": utility},
        states={"wealth": WEALTH_GRID},
        actions={"consumption": CONSUMPTION_GRID},
        state_transitions={"wealth": fixed_transition("wealth")},
    )
    dead = UserRegime(
        functions={"utility": _zero},
    )
    ages = AgeGrid(start=0, inclusive_stop=5, step="Y")

    # Regime name containing separator should raise at Model creation
    with pytest.raises(ModelInitializationError, match=QNAME_DELIMITER):
        Model(
            regimes={f"work{QNAME_DELIMITER}test": working, "dead": dead},
            ages=ages,
            regime_id_class=RegimeId,
            initial_nodes={ages.exact_values[0]: "work__test"},
            edges={f"work{QNAME_DELIMITER}test": {"dead": AgeRange(exclusive_stop=5)}},
        )


def test_function_name_does_not_contain_separator() -> None:
    with pytest.raises(RegimeInitializationError, match=QNAME_DELIMITER):
        UserRegime(
            states={"wealth": WEALTH_GRID},
            actions={f"consumption{QNAME_DELIMITER}action": CONSUMPTION_GRID},
            functions={"utility": utility, f"helper{QNAME_DELIMITER}func": _one},
            state_transitions={"wealth": fixed_transition("wealth")},
        )


def test_state_name_does_not_contain_separator() -> None:
    with pytest.raises(RegimeInitializationError, match=QNAME_DELIMITER):
        UserRegime(
            functions={"utility": utility},
            states={f"my{QNAME_DELIMITER}wealth": WEALTH_GRID},
            actions={"consumption": CONSUMPTION_GRID},
            state_transitions={
                f"my{QNAME_DELIMITER}wealth": fixed_transition(
                    f"my{QNAME_DELIMITER}wealth"
                )
            },
        )


INVALID_SEGMENT_NAMES = [
    pytest.param("my__name", id="separator"),
    pytest.param("_name", id="leading-underscore"),
    pytest.param("name_", id="trailing-underscore"),
]


def _invalid_names_match(*, kind: str, name: str) -> str:
    """Pattern of the error naming `name` as an invalid name of this kind."""
    return rf"{kind} names cannot contain.*{re.escape(repr(name))}"


@pytest.mark.parametrize("name", INVALID_SEGMENT_NAMES)
def test_regime_name_must_be_a_valid_path_segment(name: RegimeName) -> None:
    """A regime name with `__` or a leading/trailing `_` is rejected by `Model`."""
    regime_id = categorical(ordered=False)(
        type("RegimeId", (), {"__annotations__": {name: ScalarInt, "dead": ScalarInt}})
    )
    working = UserRegime(
        functions={"utility": utility},
        states={"wealth": WEALTH_GRID},
        actions={"consumption": CONSUMPTION_GRID},
        state_transitions={"wealth": fixed_transition("wealth")},
    )
    dead = UserRegime(functions={"utility": _zero})
    ages = AgeGrid(start=0, inclusive_stop=5, step="Y")
    with pytest.raises(
        ModelInitializationError, match=_invalid_names_match(kind="Regime", name=name)
    ):
        Model(
            regimes={name: working, "dead": dead},
            ages=ages,
            regime_id_class=regime_id,
            initial_nodes={ages.exact_values[0]: name},
            edges={name: {"dead": AgeRange(exclusive_stop=5)}},
        )


@pytest.mark.parametrize("name", INVALID_SEGMENT_NAMES)
def test_state_name_must_be_a_valid_path_segment(name: StateName) -> None:
    """A state name with `__` or a leading/trailing `_` is rejected by `Regime`."""
    with pytest.raises(
        RegimeInitializationError,
        match=_invalid_names_match(kind="State and action", name=name),
    ):
        UserRegime(
            functions={"utility": utility},
            states={name: WEALTH_GRID},
            actions={"consumption": CONSUMPTION_GRID},
            state_transitions={name: fixed_transition(name)},
        )


@pytest.mark.parametrize("name", INVALID_SEGMENT_NAMES)
def test_action_name_must_be_a_valid_path_segment(name: ActionName) -> None:
    """An action name with `__` or a leading/trailing `_` is rejected by `Regime`."""
    with pytest.raises(
        RegimeInitializationError,
        match=_invalid_names_match(kind="State and action", name=name),
    ):
        UserRegime(
            functions={"utility": _wealth_utility},
            states={"wealth": WEALTH_GRID},
            actions={name: CONSUMPTION_GRID},
            state_transitions={"wealth": fixed_transition("wealth")},
        )


@pytest.mark.parametrize("name", INVALID_SEGMENT_NAMES)
def test_function_name_must_be_a_valid_path_segment(name: FunctionName) -> None:
    """A function name with `__` or a leading/trailing `_` is rejected by `Regime`."""
    with pytest.raises(
        RegimeInitializationError,
        match=_invalid_names_match(kind="Function and constraint", name=name),
    ):
        UserRegime(
            functions={"utility": utility, name: _one},
            states={"wealth": WEALTH_GRID},
            actions={"consumption": CONSUMPTION_GRID},
            state_transitions={"wealth": fixed_transition("wealth")},
        )


@pytest.mark.parametrize("name", INVALID_SEGMENT_NAMES)
def test_constraint_name_must_be_a_valid_path_segment(name: FunctionName) -> None:
    """A constraint name with `__` or a leading/trailing `_` is rejected by `Regime`."""
    with pytest.raises(
        RegimeInitializationError,
        match=_invalid_names_match(kind="Function and constraint", name=name),
    ):
        UserRegime(
            functions={"utility": utility},
            constraints={name: _positive_consumption},
            states={"wealth": WEALTH_GRID},
            actions={"consumption": CONSUMPTION_GRID},
            state_transitions={"wealth": fixed_transition("wealth")},
        )


@pytest.mark.parametrize("name", INVALID_SEGMENT_NAMES)
def test_member_name_must_be_a_valid_path_segment(name: str) -> None:
    """A member with `__` or a leading/trailing `_` is rejected by `Regime`."""
    with pytest.raises(
        RegimeInitializationError,
        match=_invalid_names_match(kind="Member", name=name),
    ):
        UserRegime(
            functions={
                "utility": CollectiveUtility(
                    utilities={name: utility, "partner": utility},
                    tie_order=(name, "partner"),
                )
            },
            states={"wealth": WEALTH_GRID},
            actions={"consumption": CONSUMPTION_GRID},
        )


@pytest.mark.parametrize("name", INVALID_SEGMENT_NAMES)
def test_route_key_must_be_a_valid_path_segment(name: str) -> None:
    """A route key with `__` or a leading/trailing `_` is rejected by `Model`."""
    with pytest.raises(
        RegimeInitializationError,
        match=_invalid_names_match(kind="route", name=name),
    ):
        _gated_edge_model(route_key=name)


@pytest.mark.parametrize(
    "callable_kind",
    [
        "utility",
        "regime_transition_law",
        "probability",
        "gate",
        "fallback_projection",
    ],
)
@pytest.mark.parametrize("name", INVALID_SEGMENT_NAMES)
def test_parameter_argument_name_must_be_a_valid_path_segment(
    *, name: str, callable_kind: str
) -> None:
    """A model function's parameter named with `__` or `_` at an end is rejected.

    The argument becomes a parameter name, so `Model` refuses it whether it sits
    on a regime function or on a callable declared in `edges`.
    """
    func, build_model = _PARAMETER_CARRIERS[callable_kind]
    renamed = rename_arguments(func, mapper={"scale": name})
    with pytest.raises(
        InvalidNameError, match=_invalid_names_match(kind="argument", name=name)
    ):
        build_model(renamed)


@pytest.mark.parametrize(
    "name",
    [
        "predicate",
        "routes",
        "fallback",
        "solve",
        "simulate",
    ],
)
def test_entry_names_of_edge_declarations_are_valid_path_segments(name: str) -> None:
    """The field names pylcm puts into a parameter path obey the user naming rule."""
    assert path_segment_name_errors(kind="Entry", names=(name,)) == ()


@categorical(ordered=False)
class _GatedRegimeId:
    source: ScalarInt
    target: ScalarInt
    outside: ScalarInt


_WAGE_GRID = LinSpacedGrid(start=1.0, stop=2.0, n_points=2)


def _wage_utility(*, wage: ContinuousState, scale: float) -> FloatND:
    return scale * wage


def _probability_one(*, age: float, scale: float) -> FloatND:
    return jnp.ones_like(age, dtype=float) * scale


def _gate_open(*, wage: ContinuousState, scale: float) -> BoolND:
    return wage >= scale


def _project_wage(*, wage: ContinuousState, scale: float) -> ContinuousState:
    return scale * wage


def _identity_wage(wage: ContinuousState) -> ContinuousState:
    return wage


def _gated_edge_model(
    *,
    route_key: str = "only",
    utility: UserFunction = _wage_utility,
    probability: Callable[..., FloatND] = _probability_one,
    gate: UserFunction = _gate_open,
    fallback_projection: UserFunction = _project_wage,
) -> Model:
    """Build a singleton source whose edge into `target` is gated on the wage."""
    return _edge_model(
        utility=utility,
        probability=probability,
        gates={
            "target": Gate(
                predicate=gate,
                routes={route_key: _outside_route(projection=fallback_projection)},
            )
        },
    )


def _outside_route(*, projection: UserFunction) -> MemberRoute:
    return MemberRoute(
        fallback=ProjectedRegimeValue(regime="outside", projection={"wage": projection})
    )


def _edge_model(
    *,
    utility: UserFunction = _wage_utility,
    probability: Callable[..., FloatND] = _probability_one,
    gates: dict[str, Gate] | None = None,
) -> Model:
    source = UserRegime(
        states={"wage": _WAGE_GRID},
        state_transitions={"wage": fixed_transition("wage")},
        functions={"utility": utility},
    )
    target = UserRegime(
        states={"wage": _WAGE_GRID}, functions={"utility": _wage_utility}
    )
    outside = UserRegime(
        states={"wage": _WAGE_GRID}, functions={"utility": _wage_utility}
    )
    return Model(
        regimes={"source": source, "target": target, "outside": outside},
        edges={
            "source": Transition(
                targets={"target": 0, "outside": 0},
                law={"target": StochasticTransition(func=probability)},
                gates=gates or {},
            )
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_GatedRegimeId,
        initial_nodes={0: "source"},
    )


@categorical(ordered=False)
class _LawRegimeId:
    working: ScalarInt
    retired: ScalarInt


def _next_regime(*, age: float, scale: float) -> ScalarInt:
    return jnp.where(age >= scale, _LawRegimeId.retired, _LawRegimeId.working)


def _law_model(*, law: UserFunction) -> Model:
    """Build a working regime whose regime-transition law is `law`."""
    working = UserRegime(
        functions={"utility": utility},
        states={"wealth": WEALTH_GRID},
        actions={"consumption": CONSUMPTION_GRID},
        state_transitions={"wealth": next_wealth},
    )
    retired = UserRegime(
        functions={"utility": _wealth_utility}, states={"wealth": WEALTH_GRID}
    )
    ages = AgeGrid(start=0, inclusive_stop=3, step="Y")
    return Model(
        regimes={"working": working, "retired": retired},
        edges={
            "working": Transition(
                targets={"working": (0, 1), "retired": (0, 1, 2)},
                law=DeterministicTransition(func=law),
            )
        },
        ages=ages,
        regime_id_class=_LawRegimeId,
        initial_nodes={0: "working"},
    )


_PARAMETER_CARRIERS: dict[
    str, tuple[Callable[..., FloatND], Callable[[Callable[..., FloatND]], Model]]
] = {
    "utility": (_wage_utility, lambda func: _gated_edge_model(utility=func)),
    "regime_transition_law": (_next_regime, lambda func: _law_model(law=func)),
    "probability": (
        _probability_one,
        lambda func: _gated_edge_model(probability=func),
    ),
    "gate": (_gate_open, lambda func: _gated_edge_model(gate=func)),
    "fallback_projection": (
        _project_wage,
        lambda func: _gated_edge_model(fallback_projection=func),
    ),
}


def _aggregator(*, utility: FloatND, CE: FloatND, discount_factor: FloatND) -> FloatND:
    return utility + discount_factor * CE


def test_phased_aggregator_missing_a_phase_is_rejected_once_the_regime_has_a_law() -> (
    None
):
    """A non-terminal regime needs a Koopmans aggregator in both phases.

    Whether the regime is terminal comes from its law, so the regime itself
    constructs and the check fires when the law is bound.
    """
    regime = UserRegime(
        functions={"utility": utility},
        states={"wealth": WEALTH_GRID},
        actions={"consumption": CONSUMPTION_GRID},
        state_transitions={"wealth": fixed_transition("wealth")},
        koopmans_aggregator=Phased(solve=None, simulate=_aggregator),
    )
    with pytest.raises(
        RegimeInitializationError,
        match=r"`koopmans_aggregator` is `Phased\(\.\.\.\)` with `solve=None`",
    ):
        validate_regime_law(
            regime=regime, law=bind_regime_law(transition=_first_regime)
        )


@pytest.mark.parametrize(
    ("regime_kwargs", "match"),
    [
        (
            {"functions": {"utility": utility, "next_helper": _one}},
            r"must not start with 'next_'.*\['next_helper'\]",
        ),
        (
            {
                "functions": {
                    "utility": utility,
                    "helper": Phased(solve=_one, simulate=3),
                },
            },
            r"functions\['helper'\] simulate variant must be a callable, got 3",
        ),
        (
            {
                "functions": {"utility": utility},
                "states": {"wealth": WEALTH_GRID},
                "state_transitions": {"wealth": fixed_transition("savings")},
            },
            r"`fixed_transition\('savings'\)` is assigned to state 'wealth'",
        ),
    ],
    ids=[
        "next-prefixed function",
        "non-callable phase variant",
        "mismatched fixed transition",
    ],
)
def test_regime_local_declaration_errors_raise_at_construction(
    *, regime_kwargs: RegimeReplacement, match: str
) -> None:
    """Errors that need no law are raised when the regime is constructed."""
    with pytest.raises(RegimeInitializationError, match=match):
        UserRegime(**regime_kwargs)


def _consumption_below_wealth(
    *, consumption: ContinuousAction, wealth: ContinuousState
) -> BoolND:
    return consumption <= wealth


def test_rebuilding_with_fewer_constraints_keeps_only_their_order() -> None:
    """Dropping a constraint in a rebuild drops it from the declared order too."""
    regime = UserRegime(
        functions={"utility": utility},
        states={"wealth": WEALTH_GRID},
        actions={"consumption": CONSUMPTION_GRID},
        constraints={
            "affordable": _consumption_below_wealth,
            "positive": _positive_consumption,
        },
    )
    rebuilt = regime.rebuild(constraints={"positive": _positive_consumption})
    assert rebuilt.constraint_order == ("positive",)
    assert tuple(rebuilt.constraints) == ("positive",)


def test_terminal_regime_creation() -> None:
    """A regime bound to no outgoing law is terminal and can have states and utility."""
    regime = UserRegime(
        functions={"utility": _half_wealth_utility},
        states={"wealth": WEALTH_GRID},
    )
    law = bind_regime_law(transition=None)
    validate_regime_law(regime=regime, law=law)
    assert law.terminal is True


def test_terminal_regime_with_actions() -> None:
    """Terminal regime can have actions for final decisions."""
    regime = UserRegime(
        functions={"utility": _bequest_utility},
        states={"wealth": WEALTH_GRID},
        actions={"bequest_share": LinSpacedGrid(start=0, stop=1, n_points=11)},
    )
    law = bind_regime_law(transition=None)
    validate_regime_law(regime=regime, law=law)
    assert law.terminal is True
    assert "bequest_share" in regime.actions


def test_non_terminal_regime_has_transition() -> None:
    """A regime bound to a transition law is non-terminal."""
    regime = UserRegime(
        functions={"utility": utility},
        states={"wealth": WEALTH_GRID},
        actions={"consumption": CONSUMPTION_GRID},
        state_transitions={"wealth": fixed_transition("wealth")},
    )
    law = bind_regime_law(transition=next_wealth)
    validate_regime_law(regime=regime, law=law)
    assert law.terminal is False


def test_terminal_regime_can_be_created_without_states() -> None:
    """Terminal regime can be created without states (e.g., death state)."""
    regime = UserRegime(
        functions={"utility": _zero},
        states={},
    )
    law = bind_regime_law(transition=None)
    validate_regime_law(regime=regime, law=law)
    assert law.terminal is True
    assert regime.states == {}


def test_regime_has_no_activity_argument() -> None:
    """Where a regime is solved comes only from the model's edges."""
    with pytest.raises(TypeError, match="active"):
        UserRegime(
            functions={"utility": utility},
            active=_before_age_five,  # ty: ignore[unknown-argument]
        )


def _finalize(*, regime: UserRegime, law: RegimeLawDeclaration) -> UserRegime:
    """Run the completeness validation the model applies to a regime and its law."""
    return finalize_regimes(
        user_regimes=frozendict({"regime": regime}),
        laws=frozendict({"regime": bind_regime_law(transition=law)}),
        derived_categoricals=frozendict(),
        koopmans_aggregator=LinearAggregator(),
        certainty_equivalent=LinearExpectation(),
    )["regime"]


def test_regime_requires_utility_in_functions() -> None:
    """Regime must have 'utility' in the functions dict."""
    regime = UserRegime(
        functions={"helper": _one},
        states={"wealth": WEALTH_GRID},
    )
    with pytest.raises(RegimeInitializationError, match=r"utility.*must be provided"):
        _finalize(regime=regime, law=None)


def test_identity_transition_call() -> None:
    """Identity transition returns the state value unchanged."""
    identity = _IdentityTransition(state_name="wealth", annotation=ContinuousState)
    result = identity(wealth=jnp.array(42.0))
    assert result == jnp.array(42.0)


def test_identity_transition_discrete() -> None:
    """Identity transition works for discrete states."""
    identity = _IdentityTransition(state_name="education", annotation=DiscreteState)
    result = identity(education=jnp.array(1, dtype=jnp.int32))
    assert result == jnp.array(1, dtype=jnp.int32)


def test_identity_transition_name() -> None:
    """Identity transition has the correct __name__."""
    identity = _IdentityTransition(state_name="wealth", annotation=ContinuousState)
    assert identity.__name__ == "next_wealth"


def test_identity_transition_signature() -> None:
    """Identity transition has a proper signature with annotation."""
    identity = _IdentityTransition(state_name="wealth", annotation=ContinuousState)
    sig = inspect.signature(identity)
    assert list(sig.parameters) == ["wealth"]
    assert sig.parameters["wealth"].annotation is ContinuousState
    assert sig.return_annotation is ContinuousState


def test_identity_transition_annotations() -> None:
    """Identity transition exposes __annotations__ for dags discovery."""
    identity = _IdentityTransition(state_name="education", annotation=DiscreteState)
    assert identity.__annotations__ == {
        "education": DiscreteState,
        "return": DiscreteState,
    }


def test_identity_transition_is_auto_identity() -> None:
    """Identity transition is flagged as auto-generated."""
    identity = _IdentityTransition(state_name="x", annotation=ContinuousState)
    assert identity._is_auto_identity is True


def test_get_all_functions_includes_identity_for_fixed_discrete_state() -> None:
    """Fixed discrete states get identity transitions with DiscreteState annotation."""

    @categorical(ordered=False)
    class Edu:
        low: ScalarInt
        high: ScalarInt

    regime = UserRegime(
        functions={"utility": _education_utility},
        states={"education": DiscreteGrid(category_class=Edu)},
        state_transitions={"education": fixed_transition("education")},
    )
    all_funcs = regime.get_all_functions(law=bind_regime_law(transition=_first_regime))
    identity_func = all_funcs["next_education"]
    assert isinstance(identity_func, _IdentityTransition)
    assert identity_func.__annotations__["education"] is DiscreteState
    assert identity_func.__annotations__["return"] is DiscreteState


def test_get_all_functions_includes_identity_for_fixed_continuous_state() -> None:
    """Fixed continuous states get identity transitions with correct annotation."""
    regime = UserRegime(
        functions={"utility": _wealth_utility},
        states={"wealth": LinSpacedGrid(start=0, stop=10, n_points=5)},
        state_transitions={"wealth": fixed_transition("wealth")},
    )
    all_funcs = regime.get_all_functions(law=bind_regime_law(transition=_first_regime))
    identity_func = all_funcs["next_wealth"]
    assert isinstance(identity_func, _IdentityTransition)
    assert identity_func.__annotations__["wealth"] is ContinuousState
    assert identity_func.__annotations__["return"] is ContinuousState


def test_state_grid_without_explicit_transition_raises() -> None:
    """Non-terminal regime with a state missing from state_transitions is rejected."""
    regime = UserRegime(
        functions={"utility": utility},
        states={"wealth": LinSpacedGrid(start=1, stop=10, n_points=5)},
        actions={"consumption": CONSUMPTION_GRID},
    )
    with pytest.raises(
        RegimeInitializationError, match="must have an entry in state_transitions"
    ):
        _finalize(regime=regime, law=_first_regime)


def test_state_grid_with_fixed_transition_is_accepted() -> None:
    """A fixed state declared via `fixed_transition` is valid."""
    regime = UserRegime(
        functions={"utility": utility},
        states={"wealth": LinSpacedGrid(start=1, stop=10, n_points=5)},
        actions={"consumption": CONSUMPTION_GRID},
        state_transitions={"wealth": fixed_transition("wealth")},
    )
    validate_regime_law(regime=regime, law=bind_regime_law(transition=_first_regime))
    assert "wealth" in regime.states


def test_state_grid_with_transition_callable_is_accepted() -> None:
    """State with a transition function in state_transitions is valid."""
    regime = UserRegime(
        functions={"utility": utility},
        states={"wealth": LinSpacedGrid(start=1, stop=10, n_points=5)},
        actions={"consumption": CONSUMPTION_GRID},
        state_transitions={"wealth": next_wealth},
    )
    validate_regime_law(regime=regime, law=bind_regime_law(transition=_first_regime))
    assert "wealth" in regime.states


def test_action_grid_without_transition_is_accepted() -> None:
    """Action grid with default UNSET transition is valid."""
    regime = UserRegime(
        functions={"utility": utility},
        states={"wealth": WEALTH_GRID},
        actions={"consumption": CONSUMPTION_GRID},
        state_transitions={"wealth": fixed_transition("wealth")},
    )
    validate_regime_law(regime=regime, law=bind_regime_law(transition=_first_regime))
    assert "consumption" in regime.actions


@pytest.mark.parametrize(
    "grid_cls",
    [LinSpacedGrid, IrregSpacedGrid],
    ids=["LinSpacedGrid", "IrregSpacedGrid"],
)
def test_state_grid_unset_error_with_different_grid_types(
    grid_cls: type[LinSpacedGrid | IrregSpacedGrid],
) -> None:
    """Missing state_transitions entry error works for various grid types."""
    if grid_cls is LinSpacedGrid:
        grid = LinSpacedGrid(start=1, stop=10, n_points=5)
    else:
        grid = IrregSpacedGrid(points=np.array([1.0, 5.0, 10.0]))

    regime = UserRegime(
        functions={"utility": utility},
        states={"wealth": grid},
    )
    with pytest.raises(
        RegimeInitializationError, match="must have an entry in state_transitions"
    ):
        _finalize(regime=regime, law=_first_regime)


def test_discrete_state_grid_without_explicit_transition_raises() -> None:
    """Discrete state grid missing from state_transitions is rejected."""

    @categorical(ordered=False)
    class Status:
        low: ScalarInt
        high: ScalarInt

    regime = UserRegime(
        functions={"utility": _status_utility},
        states={"status": DiscreteGrid(category_class=Status)},
    )
    with pytest.raises(
        RegimeInitializationError, match="must have an entry in state_transitions"
    ):
        _finalize(regime=regime, law=_first_regime)


def test_collect_state_transitions_missing_state_raises() -> None:
    """collect_state_transitions raises RegimeInitializationError for missing state."""

    states = frozendict({"wealth": LinSpacedGrid(start=1, stop=10, n_points=5)})
    with pytest.raises(
        RegimeInitializationError, match="has no entry in state_transitions"
    ):
        collect_state_transitions(states=states, state_transitions=frozendict())


def test_regime_with_fixed_states_only() -> None:
    """A regime whose every state is fixed (all `fixed_transition` laws) builds."""

    @categorical(ordered=False)
    class FixedRegimeId:
        working_life: ScalarInt
        dead: ScalarInt

    def fixed_utility(
        *, consumption: ContinuousAction, wealth: ContinuousState
    ) -> FloatND:
        return jnp.log(consumption) + 0.01 * wealth

    def fixed_borrowing(
        *, consumption: ContinuousAction, wealth: ContinuousState
    ) -> BoolND:
        return consumption <= wealth

    def fixed_next_regime(*, age: float, final_age_alive: float) -> ScalarInt:
        dead = FixedRegimeId.dead
        working = FixedRegimeId.working_life
        return jnp.where(age >= final_age_alive, dead, working)

    final_age = 1

    working_regime = UserRegime(
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=20)},
        states={
            "wealth": LinSpacedGrid(start=1, stop=10, n_points=15),
        },
        constraints={"borrowing": fixed_borrowing},
        functions={"utility": fixed_utility},
        state_transitions={"wealth": fixed_transition("wealth")},
    )
    dead_regime = UserRegime(
        functions={"utility": _zero},
    )
    model = Model(
        regimes={"working_life": working_regime, "dead": dead_regime},
        ages=AgeGrid(start=0, inclusive_stop=final_age + 1, step="Y"),
        regime_id_class=FixedRegimeId,
        initial_nodes={0: "working_life"},
        edges={
            "working_life": Transition(
                targets={
                    "working_life": AgeRange(exclusive_stop=final_age),
                    "dead": AgeRange(exclusive_stop=final_age + 1),
                },
                law=DeterministicTransition(func=fixed_next_regime),
            )
        },
    )
    V = model.solve(
        log_level="debug",
        params={"discount_factor": 0.95, "final_age_alive": final_age},
    ).values
    assert all(
        jnp.all(jnp.isfinite(V[p]["working_life"])) for p in V if "working_life" in V[p]
    )


type _GuardLocation = Literal["state", "action", "derived", "phased", "fixed_component"]
type _GuardScope = Literal["regime", "model"]


@categorical(ordered=False)
class _GuardRegimeId:
    alive: ScalarInt
    dead: ScalarInt


@categorical(ordered=False)
class _GuardCategory:
    low: ScalarInt
    high: ScalarInt


def _guard_wealth_utility(*, wealth: DiscreteState) -> FloatND:
    return jnp.asarray(wealth, dtype=float)


def _guard_action_utility(*, consumption: DiscreteAction) -> FloatND:
    return jnp.asarray(consumption, dtype=float)


def _guard_zero_utility() -> FloatND:
    return jnp.asarray(0.0, dtype=float)


def _guard_zero_wealth() -> DiscreteState:
    return jnp.asarray(0, dtype=jnp.int32)


def _guard_wealth_probabilities() -> FloatND:
    return jnp.asarray([0.5, 0.5], dtype=float)


def _guard_model(
    *, grid: DiscreteGrid, location: _GuardLocation, scope: _GuardScope
) -> Model:
    """Place one two-node grid in a supported, reachable declaration slot."""
    states: dict[StateName, StateEntry] = {}
    actions: dict[ActionName, ActionEntry] = {}
    state_transitions: dict[StateName, StateTransitionEntry] = {}
    derived_categoricals: dict[FunctionName, DiscreteGrid] = {}
    functions: dict[FunctionName, FunctionEntry] = {"utility": _guard_wealth_utility}
    if location == "action":
        actions["consumption"] = grid
        functions["utility"] = _guard_action_utility
    elif location == "derived":
        derived_categoricals["wealth"] = grid
        functions["wealth"] = _guard_zero_wealth
    else:
        states["wealth"] = (
            Phased(solve=_guard_zero_wealth, simulate=grid)
            if location == "phased"
            else grid
        )
        state_transitions["wealth"] = (
            StochasticTransition(
                func=_guard_wealth_probabilities, fixed_component=(0, 0)
            )
            if location == "fixed_component"
            else fixed_transition("wealth")
        )
    if scope == "regime":
        alive = UserRegime(
            states=states,
            actions=actions,
            state_transitions=state_transitions,
            functions=functions,
            derived_categoricals=derived_categoricals,
        )
        dead = UserRegime(functions={"utility": _guard_zero_utility})
        states, actions, state_transitions, derived_categoricals = {}, {}, {}, {}
    else:
        alive = UserRegime(functions=functions)
        dead_functions: dict[FunctionName, FunctionEntry] = {
            "utility": _guard_zero_utility
        }
        if location == "derived":
            dead_functions["wealth"] = _guard_zero_wealth
        dead = UserRegime(
            states=dict.fromkeys(states),
            actions=dict.fromkeys(actions),
            functions=dead_functions,
        )
    return Model(
        regimes={"alive": alive, "dead": dead},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_GuardRegimeId,
        initial_nodes=InitialNodes(by_age={0: "alive"}),
        edges={"alive": {"alive": 0, "dead": 1}},
        states=states,
        actions=actions,
        state_transitions=state_transitions,
        derived_categoricals=derived_categoricals,
        enable_jit=False,
    )


@pytest.mark.parametrize("scope", ["regime", "model"])
@pytest.mark.parametrize(
    "values",
    [pytest.param((10, 20), id="integer"), pytest.param((10.0, 20.0), id="float")],
)
def test_model_refuses_value_grids_behind_a_fixed_component_in_every_scope(
    *, scope: _GuardScope, values: tuple[int, ...] | tuple[float, ...]
) -> None:
    """A value grid behind a fixed component is refused in a regime and at model level.

    Fixed-component factoring replaces the declared grid with category grids before
    user functions are handed values, so the values would silently become codes.
    """
    with pytest.raises(RegimeInitializationError, match=r"values=\.\.\."):
        _guard_model(
            grid=DiscreteGrid(values=np.array(values)),
            location="fixed_component",
            scope=scope,
        )


@pytest.mark.parametrize(
    "values",
    [pytest.param((10, 20), id="integer"), pytest.param((10.0, 20.0), id="float")],
)
def test_value_grid_state_without_fixed_component_reaches_utility_as_values(
    *, values: tuple[int, ...] | tuple[float, ...]
) -> None:
    """`u = wealth` on a value-grid state solves to the values, not the codes `0, 1`.

    The state is fixed, the regime lives two periods with discount factor 0.9, and
    its successor is a zero-utility terminal regime, so the first-period value is
    `1.9 * wealth` at each node; codes would give `0` and `1.9`.
    """
    model = _guard_model(
        grid=DiscreteGrid(values=np.array(values)), location="state", scope="regime"
    )
    solution = model.solve(params={"discount_factor": 0.9}, log_level="off")
    np.testing.assert_array_almost_equal(
        np.asarray(solution.values[0]["alive"])[..., 0],
        1.9 * np.asarray(values, dtype=float),
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize(
    "location", ["state", "action", "derived", "phased", "fixed_component"]
)
@pytest.mark.parametrize("scope", ["regime", "model"])
def test_model_keeps_category_grids_in_every_declaration_slot(
    *, location: _GuardLocation, scope: _GuardScope
) -> None:
    """The category declaration in each refused slot still builds a model."""
    model = _guard_model(
        grid=DiscreteGrid(category_class=_GuardCategory),
        location=location,
        scope=scope,
    )
    assert set(model.user_regimes) == {"alive", "dead"}


@categorical(ordered=False)
class _LayoutRegime:
    alive: ScalarInt


def _layout_utility(
    *,
    z_state: ContinuousState,
    a_state: ContinuousState,
    z_action: ContinuousAction,
    a_action: ContinuousAction,
) -> FloatND:
    """Two off-diagonal action pairs tie when z_state is zero."""
    return z_action + a_action - 2 * z_action * a_action + z_state * z_action + a_state


def _z_guard(z_action: ContinuousAction) -> BoolND:
    return z_action >= 0


def _a_guard(a_action: ContinuousAction) -> BoolND:
    return a_action >= 0


def test_explicit_layouts_override_slot_traversal() -> None:
    """An explicit layout applies to a plain dict as well as a frozen one."""
    actions = {"a_action": CONSUMPTION_GRID, "z_action": CONSUMPTION_GRID}
    states = {"a_state": WEALTH_GRID, "z_state": WEALTH_GRID}
    constraints = {"a_guard": _a_guard, "z_guard": _z_guard}
    regime = UserRegime(
        functions={"utility": _layout_utility},
        states=states,
        state_order=("z_state", "a_state"),
        actions=actions,
        action_order=("z_action", "a_action"),
        constraints=constraints,
        constraint_order=("z_guard", "a_guard"),
    )
    for declared in (
        regime,
        regime.replace(actions=actions, action_order=("z_action", "a_action")),
        dataclasses.replace(regime, states=states, constraints=constraints),
    ):
        assert declared.state_order == ("z_state", "a_state")
        assert declared.action_order == ("z_action", "a_action")
        assert declared.constraint_order == ("z_guard", "a_guard")


@pytest.mark.parametrize("order", [("missing",), ("a_action", "a_action")])
def test_explicit_layout_rejects_mismatched_names(*, order: tuple[str, ...]) -> None:
    """Validation runs before a mapping can hide an invalid declaration."""
    with pytest.raises(RegimeInitializationError, match="each slot entry exactly once"):
        UserRegime(
            functions={"utility": _layout_utility},
            actions={"a_action": CONSUMPTION_GRID, "z_action": CONSUMPTION_GRID},
            action_order=order,
        )


def test_changing_slot_names_requires_a_new_layout() -> None:
    """Direct dataclass replacement inherits an order unless explicitly changed."""
    regime = UserRegime(
        functions={"utility": _layout_utility},
        actions={"a_action": CONSUMPTION_GRID},
    )
    actions = {"z_action": CONSUMPTION_GRID, "a_action": CONSUMPTION_GRID}
    with pytest.raises(RegimeInitializationError, match="each slot entry exactly once"):
        dataclasses.replace(regime, actions=actions)
    public = regime.replace(actions=actions)
    explicit = dataclasses.replace(
        regime, actions=actions, action_order=("z_action", "a_action")
    )
    assert public.action_order == explicit.action_order == ("z_action", "a_action")


@pytest.mark.parametrize("reverse", [False, True])
def test_regime_replacement_preserves_unchanged_layouts(*, reverse: bool) -> None:
    """Only a newly supplied slot takes its order from a new declaration."""
    names = ("a", "z") if reverse else ("z", "a")
    guards = {"a": _a_guard, "z": _z_guard}
    regime = UserRegime(
        states={f"{name}_state": WEALTH_GRID for name in names},
        actions={f"{name}_action": CONSUMPTION_GRID for name in names},
        constraints={f"{name}_guard": guards[name] for name in names},
        functions={"utility": _layout_utility},
    )
    state_order = tuple(f"{name}_state" for name in names)
    action_order = tuple(f"{name}_action" for name in names)
    constraint_order = tuple(f"{name}_guard" for name in names)
    for slot, order in (
        ("states", state_order),
        ("actions", action_order),
        ("constraints", constraint_order),
    ):
        values = getattr(regime, slot)
        rebuilt = frozendict({name: values[name] for name in reversed(order)})
        assert tuple(rebuilt) != order
        object.__setattr__(regime, slot, rebuilt)
    for replaced in (
        regime.replace(description="renamed"),
        dataclasses.replace(regime, functions=dict(regime.functions)),
    ):
        assert replaced.state_order == state_order
        assert replaced.action_order == action_order
        assert replaced.constraint_order == constraint_order
        changed = replaced.replace(
            actions=dict.fromkeys(reversed(action_order), CONSUMPTION_GRID)
        )
        assert changed.action_order == tuple(reversed(action_order))
        assert changed.state_order == state_order
        assert changed.constraint_order == constraint_order


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("broadcast", [False, True])
def test_model_uses_authored_axes_for_tied_choices(
    *, monkeypatch: pytest.MonkeyPatch, reverse: bool, broadcast: bool
) -> None:
    """Frozen transports may reorder their keys without moving a policy axis."""
    names = ("a", "z") if reverse else ("z", "a")
    states = tuple(f"{name}_state" for name in names)
    actions = tuple(f"{name}_action" for name in names)
    guards = tuple(f"{name}_guard" for name in names)
    changed: set[tuple[str, ...]] = set()

    def permute[V](value: Mapping[str, V]) -> frozendict[str, V]:
        frozen = ensure_containers_are_immutable(value)
        for order in (states, actions, guards):
            if frozen.keys() == set(order):
                changed.add(order)
                permuted = frozendict({name: frozen[name] for name in reversed(order)})
                assert tuple(permuted) != order
                return permuted
        return frozen

    monkeypatch.setattr(
        "lcm.model.ensure_containers_are_immutable"
        if broadcast
        else "lcm.regime.ensure_containers_are_immutable",
        permute,
    )
    grid = LinSpacedGrid(start=0, stop=1, n_points=2)
    grids = {"z_state": grid, "a_state": LinSpacedGrid(start=0, stop=2, n_points=3)}
    checks = {"z_guard": _z_guard, "a_guard": _a_guard}
    state_grids = {name: grids[name] for name in states}
    action_grids = dict.fromkeys(actions, grid)
    constraints = {name: checks[name] for name in guards}
    regime = UserRegime(
        functions={"utility": _layout_utility},
        states={} if broadcast else state_grids,
        actions={} if broadcast else action_grids,
        constraints={} if broadcast else constraints,
    )
    model = Model(
        n_periods=1,
        regimes={"alive": regime},
        regime_id_class=_LayoutRegime,
        edges={},
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        states=state_grids if broadcast else {},
        actions=action_grids if broadcast else {},
        constraints=constraints if broadcast else {},
    )
    assert changed == {states, actions, guards}
    assert model.state_names(regime_name="alive") == states
    assert model.user_regimes["alive"].constraint_order == guards
    solution = model.solve(params={}, log_level="off")
    lookup = model.lookup_policy(
        params={},
        solution=solution,
        period=0,
        regime_name="alive",
        states={"z_state": jnp.array([0.0, 1.0]), "a_state": jnp.array([0.0, 0.0])},
        keep_intermediates=("Q",),
    )
    assert lookup.action_names == actions
    assert lookup.Q is not None
    assert lookup.Q.shape == (2, 2, 2, 1)
    assert lookup.actions is not None
    # The first maximizing pair in product order is (0, 1) at the tie.
    # A positive z_state makes z_action=1 the unique winner in either order.
    np.testing.assert_array_equal(
        lookup.actions[actions[0]], [0, int(reverse is False)]
    )
    np.testing.assert_array_equal(lookup.actions[actions[1]], [1, int(reverse)])
    np.testing.assert_array_equal(lookup.value, [[1], [2]])
