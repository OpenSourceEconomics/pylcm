import copy
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Literal, Never

import cloudpickle
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dags import rename_arguments
from numpy.testing import assert_array_almost_equal as aaae

from _lcm.regime_building.finalize import finalize_regimes
from _lcm.solution import backward_induction
from _lcm.typing import DataclassInstance, PytreeValue
from lcm import (
    AgeGrid,
    CollectiveUtility,
    DeterministicTransition,
    DiscreteGrid,
    LinearAggregator,
    LinearExpectation,
    LinSpacedGrid,
    Model,
    Phased,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import (
    ExecutionPlanningError,
    InvalidNameError,
    InvalidParamsError,
    ModelInitializationError,
    RegimeInitializationError,
)
from lcm.regime import Regime as UserRegime
from lcm.solver_api import SolutionResult
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    FunctionName,
    IntND,
    RegimeName,
    ScalarInt,
    UserFunction,
    UserParams,
)
from tests.conftest import DECIMAL_PRECISION, bind_laws
from tests.test_models.deterministic import regression


def _same_health(health: DiscreteState) -> DiscreteState:
    return health


def _health_utility(health: DiscreteState) -> IntND:
    return health


def _zero_health_utility(health: DiscreteState) -> IntND:
    return health * 0


def _alive_to_terminal_probs() -> FloatND:
    return jnp.array([0.8, 0.1, 0.1])


def _working_life_utility(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> FloatND:
    return jnp.log(consumption) + wealth * 0.001


def _next_wealth_after_consumption(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _retirement_utility(wealth: ContinuousState) -> FloatND:
    return wealth * 0.5


def _working_life_regime_probs() -> FloatND:
    return jnp.array([0.9, 0.1])


def test_regime_invalid_functions_values() -> None:
    """Regime rejects non-callable function values."""
    with pytest.raises(RegimeInitializationError, match="functions"):
        UserRegime(
            states={},
            actions={},
            functions={"utility": lambda: 0, "function": 0},  # ty: ignore[invalid-argument-type]
        )


def test_regime_invalid_functions_keys() -> None:
    """Regime rejects non-string function keys."""
    with pytest.raises(RegimeInitializationError, match="functions"):
        UserRegime(
            states={},
            actions={},
            functions={"utility": lambda: 0, 0: lambda: 0},  # ty: ignore[invalid-argument-type]
        )


def test_regime_overlapping_states_actions(
    binary_category_class: type[DataclassInstance],
) -> None:
    """Regime finalization rejects overlapping state and action names."""
    regime = UserRegime(
        states={
            "health": DiscreteGrid(category_class=binary_category_class),
        },
        state_transitions={"health": fixed_transition("health")},
        actions={"health": DiscreteGrid(category_class=binary_category_class)},
        functions={"utility": lambda: 0},
    )
    with pytest.raises(
        RegimeInitializationError,
        match=r"States and actions cannot have overlapping names.",
    ):
        finalize_regimes(
            user_regimes=frozendict({"regime": regime}),
            laws=bind_laws({"regime": lambda: 0}),
            derived_categoricals=frozendict(),
            koopmans_aggregator=LinearAggregator(),
            certainty_equivalent=LinearExpectation(),
        )


def test_model_requires_terminal_regime(
    binary_category_class: type[DataclassInstance],
) -> None:
    """A model without a terminal regime demands a problem at the last age."""

    @categorical(ordered=False)
    class RegimeId:
        test: ScalarInt

    regime = UserRegime(
        states={
            "health": DiscreteGrid(category_class=binary_category_class),
        },
        state_transitions={"health": _same_health},
        actions={},
        functions={"utility": _health_utility},
    )
    with pytest.raises(ModelInitializationError, match="nonterminal at the last age"):
        Model(
            regimes={"test": regime},
            ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
            regime_id_class=RegimeId,
            initial_nodes={0: "test"},
            edges={"test": {"test": (0, 1)}},
        )


def test_model_keyword_only() -> None:
    """Model requires keyword arguments only."""
    # Positional arguments should raise TypeError
    with pytest.raises(TypeError, match="takes 1 positional argument"):
        Model({}, AgeGrid(start=0, inclusive_stop=2, step="Y"))  # ty: ignore[missing-argument,too-many-positional-arguments]


def test_model_accepts_multiple_terminal_regimes(
    binary_category_class: type[DataclassInstance],
) -> None:
    """Model can have multiple terminal regimes."""

    @categorical(ordered=False)
    class RegimeId:
        alive: ScalarInt
        dead1: ScalarInt
        dead2: ScalarInt

    alive = UserRegime(
        states={
            "health": DiscreteGrid(category_class=binary_category_class),
        },
        state_transitions={"health": _same_health},
        functions={"utility": _health_utility},
    )
    dead1 = UserRegime(
        states={
            "health": DiscreteGrid(category_class=binary_category_class),
        },
        functions={"utility": _zero_health_utility},
    )
    dead2 = UserRegime(
        states={
            "health": DiscreteGrid(category_class=binary_category_class),
        },
        functions={"utility": _zero_health_utility},
    )
    # Should not raise - multiple terminal regimes are allowed
    model = Model(
        regimes={"alive": alive, "dead1": dead1, "dead2": dead2},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "alive"},
        edges={
            "alive": Transition(
                targets={"dead1": 0, "dead2": 0},
                law=StochasticTransition(func=_alive_to_terminal_probs),
            )
        },
    )
    assert model._regimes is not None


def test_model_regime_id_mapping_created_from_dict_keys(
    binary_category_class: type[DataclassInstance],
) -> None:
    """Model creates regime id mapping from dict keys in order."""

    @categorical(ordered=False)
    class RegimeId:
        alive: ScalarInt
        dead: ScalarInt

    alive = UserRegime(
        states={
            "health": DiscreteGrid(category_class=binary_category_class),
        },
        state_transitions={"health": _same_health},
        functions={"utility": _health_utility},
    )
    dead = UserRegime(
        states={
            "health": DiscreteGrid(category_class=binary_category_class),
        },
        functions={"utility": _zero_health_utility},
    )
    model = Model(
        regimes={"alive": alive, "dead": dead},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
    )
    # regime id should be created from dict keys in order
    assert model.regime_names_to_ids["alive"] == 0
    assert model.regime_names_to_ids["dead"] == 1


def test_model_rejects_a_regime_id_class_whose_codes_are_not_scalar_ints(
    binary_category_class: type[DataclassInstance],
) -> None:
    """A regime id class whose codes are not `ScalarInt`s is a definition error."""

    @dataclass(frozen=True)
    class RegimeId:
        alive: int = 0
        dead: str = "one"

    alive = UserRegime(
        states={"health": DiscreteGrid(category_class=binary_category_class)},
        state_transitions={"health": _same_health},
        functions={"utility": _health_utility},
    )
    dead = UserRegime(
        states={"health": DiscreteGrid(category_class=binary_category_class)},
        functions={"utility": _zero_health_utility},
    )

    with pytest.raises(
        ModelInitializationError,
        match=(
            r"regime_id_class is not a valid category class\. Field values of the "
            r"category_class must be `ScalarInt` \(0-d int32 jax scalars\)\. The "
            r"values to the following fields are not: \['alive', 'dead'\]"
        ),
    ):
        Model(
            regimes={"alive": alive, "dead": dead},
            ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
            regime_id_class=RegimeId,
            initial_nodes={0: "alive"},
            edges={"alive": {"dead": 0}},
        )


def test_model_regime_name_validation(
    binary_category_class: type[DataclassInstance],
) -> None:
    """Model validates regime names don't contain the separator."""

    @categorical(ordered=False)
    class RegimeId:
        alive__bad: ScalarInt
        dead: ScalarInt

    alive = UserRegime(
        states={
            "health": DiscreteGrid(category_class=binary_category_class),
        },
        state_transitions={"health": _same_health},
        functions={"utility": _health_utility},
    )
    dead = UserRegime(
        states={
            "health": DiscreteGrid(category_class=binary_category_class),
        },
        functions={"utility": _zero_health_utility},
    )
    # Using separator in regime name should raise error
    with pytest.raises(ModelInitializationError, match="separator character"):
        Model(
            regimes={"alive__bad": alive, "dead": dead},
            ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
            regime_id_class=RegimeId,
            initial_nodes={0: "alive__bad"},
            edges={"alive__bad": {"dead": 0}},
        )


def test_unused_state_raises_error() -> None:
    """Model raises error when a state is defined but never used."""

    @categorical(ordered=False)
    class RegimeId:
        working_life: ScalarInt
        retirement: ScalarInt

    @categorical(ordered=False)
    class UnusedState:
        low: ScalarInt
        medium: ScalarInt
        high: ScalarInt

    # Define a regime where 'unused_state' is not used in any function
    working_life = UserRegime(
        functions={
            "utility": _working_life_utility,
        },
        states={
            "wealth": LinSpacedGrid(
                start=1,
                stop=100,
                n_points=10,
            ),
            "unused_state": DiscreteGrid(category_class=UnusedState),
        },
        state_transitions={
            "wealth": _next_wealth_after_consumption,
            "unused_state": fixed_transition("unused_state"),
        },
        actions={"consumption": LinSpacedGrid(start=1, stop=50, n_points=10)},
    )

    retirement = UserRegime(
        functions={"utility": _retirement_utility},
        states={
            "wealth": LinSpacedGrid(start=1, stop=100, n_points=10),
            "unused_state": DiscreteGrid(category_class=UnusedState),
        },
    )

    # Should raise error about unused_state
    with pytest.raises(ModelInitializationError, match="unused_state"):
        Model(
            regimes={"working_life": working_life, "retirement": retirement},
            ages=AgeGrid(start=0, inclusive_stop=5, step="Y"),
            regime_id_class=RegimeId,
            initial_nodes={0: "working_life"},
            edges={
                "working_life": Transition(
                    targets={
                        "working_life": (0, 1, 2, 3),
                        "retirement": (0, 1, 2, 3, 4),
                    },
                    law=StochasticTransition(func=_working_life_regime_probs),
                )
            },
        )


def test_unused_action_raises_error() -> None:
    """Model raises error when an action is defined but never used."""

    @categorical(ordered=False)
    class RegimeId:
        working_life: ScalarInt
        retirement: ScalarInt

    @categorical(ordered=False)
    class UnusedAction:
        option_a: ScalarInt
        option_b: ScalarInt

    working_life = UserRegime(
        functions={
            "utility": _working_life_utility,
        },
        states={
            "wealth": LinSpacedGrid(
                start=1,
                stop=100,
                n_points=10,
            ),
        },
        state_transitions={
            "wealth": _next_wealth_after_consumption,
        },
        actions={
            "consumption": LinSpacedGrid(start=1, stop=50, n_points=10),
            "unused_action": DiscreteGrid(
                category_class=UnusedAction
            ),  # Not used anywhere!
        },
    )

    retirement = UserRegime(
        functions={"utility": _retirement_utility},
        states={
            "wealth": LinSpacedGrid(start=1, stop=100, n_points=10),
        },
    )

    # Should raise error about unused_action
    with pytest.raises(ModelInitializationError, match="unused_action"):
        Model(
            regimes={"working_life": working_life, "retirement": retirement},
            ages=AgeGrid(start=0, inclusive_stop=5, step="Y"),
            regime_id_class=RegimeId,
            initial_nodes={0: "working_life"},
            edges={
                "working_life": Transition(
                    targets={
                        "working_life": (0, 1, 2, 3),
                        "retirement": (0, 1, 2, 3, 4),
                    },
                    law=StochasticTransition(func=_working_life_regime_probs),
                )
            },
        )


def test_constraint_naming_a_transition_output_is_rejected() -> None:
    """A constraint is evaluated ahead of the transitions, so it cannot read one.

    `next_assets` is computed after the state-action grid has been scored, so a
    constraint naming it has no value to read. The model says so and points at the
    equivalent statement in this period's variables — `assets - consumption >= 0`
    — rather than binding the name to a parameter.
    """

    @categorical(ordered=False)
    class RegimeId:
        alive: ScalarInt
        dead: ScalarInt

    @categorical(ordered=False)
    class EmploymentLastPeriod:
        unemployed: ScalarInt
        employed: ScalarInt

    @categorical(ordered=False)
    class EmploymentStatus:
        not_employed: ScalarInt
        employed: ScalarInt

    def next_regime(*, age: float, model_end_age: int) -> ScalarInt:
        return jnp.where(age == model_end_age, RegimeId.dead, RegimeId.alive)

    def model_end_age(value: int) -> int:
        return value

    def utility(
        *, consumption_q: ContinuousAction, lagged_employment: DiscreteState
    ) -> FloatND:
        return jnp.log(consumption_q + lagged_employment * 0.001)

    def dead_utility() -> float:
        return 0.0

    def next_assets(
        *, assets: ContinuousState, consumption_q: ContinuousAction
    ) -> ContinuousState:
        return assets - consumption_q

    def next_lagged_employment(employment: DiscreteAction) -> DiscreteState:
        return jnp.where(
            employment == EmploymentStatus.employed,
            EmploymentLastPeriod.employed,
            EmploymentLastPeriod.unemployed,
        )

    def borrowing_constraint(next_assets: ContinuousState) -> BoolND:
        return next_assets >= 0.0

    alive_regime = UserRegime(
        constraints={"borrowing_constraint": borrowing_constraint},
        functions={"utility": utility, "model_end_age": model_end_age},
        actions={
            "consumption_q": LinSpacedGrid(start=1, stop=10, n_points=5),
            "employment": DiscreteGrid(category_class=EmploymentStatus),
        },
        states={
            "assets": LinSpacedGrid(start=10, stop=100, n_points=5),
            "lagged_employment": DiscreteGrid(category_class=EmploymentLastPeriod),
        },
        state_transitions={
            "assets": next_assets,
            "lagged_employment": next_lagged_employment,
        },
    )

    dead_regime = UserRegime(
        functions={"utility": dead_utility},
    )

    with pytest.raises(InvalidNameError, match="next_assets"):
        Model(
            regimes={"alive": alive_regime, "dead": dead_regime},
            ages=AgeGrid(start=59, inclusive_stop=61, step="Y"),
            regime_id_class=RegimeId,
            initial_nodes={59: "alive"},
            edges={
                "alive": Transition(
                    targets={"alive": 59, "dead": (59, 60)},
                    law=DeterministicTransition(func=next_regime),
                )
            },
        )


def test_state_only_used_in_transitions() -> None:
    """A state used only in transitions, not in utility or constraints, builds.

    Such a state must not trip the state-usage walk.
    """

    @categorical(ordered=False)
    class RegimeId:
        alive: ScalarInt
        dead: ScalarInt

    @categorical(ordered=False)
    class EmploymentLastPeriod:
        unemployed: ScalarInt
        employed: ScalarInt

    @categorical(ordered=False)
    class EmploymentStatus:
        not_employed: ScalarInt
        employed: ScalarInt

    def next_regime(*, age: float, model_end_age: int) -> ScalarInt:
        return jnp.where(age == model_end_age, RegimeId.dead, RegimeId.alive)

    def model_end_age(value: int) -> int:
        return value

    # Utility does NOT use assets directly
    def utility(
        *, consumption_q: ContinuousAction, lagged_employment: DiscreteState
    ) -> FloatND:
        return jnp.log(consumption_q + lagged_employment * 0.001)

    def dead_utility() -> float:
        return 0.0

    # Assets is used in transition but not in utility
    def next_assets(
        *, assets: ContinuousState, consumption_q: ContinuousAction
    ) -> ContinuousState:
        return assets - consumption_q

    def next_lagged_employment(employment: DiscreteAction) -> DiscreteState:
        return jnp.where(
            employment == EmploymentStatus.employed,
            EmploymentLastPeriod.employed,
            EmploymentLastPeriod.unemployed,
        )

    alive_regime = UserRegime(
        functions={"utility": utility, "model_end_age": model_end_age},
        actions={
            "consumption_q": LinSpacedGrid(start=1, stop=10, n_points=5),
            "employment": DiscreteGrid(category_class=EmploymentStatus),
        },
        states={
            "assets": LinSpacedGrid(start=10, stop=100, n_points=5),
            "lagged_employment": DiscreteGrid(category_class=EmploymentLastPeriod),
        },
        state_transitions={
            "assets": next_assets,
            "lagged_employment": next_lagged_employment,
        },
    )

    dead_regime = UserRegime(
        functions={"utility": dead_utility},
    )

    Model(
        regimes={"alive": alive_regime, "dead": dead_regime},
        ages=AgeGrid(start=59, inclusive_stop=61, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={59: "alive"},
        edges={
            "alive": Transition(
                targets={"alive": 59, "dead": (59, 60)},
                law=DeterministicTransition(func=next_regime),
            )
        },
    )


def test_state_only_in_transitions_with_terminal_regime() -> None:
    """State used only in transitions causes ValueError at terminal-transition period.

    When a state variable appears only in transition functions (not in utility or
    constraints), and the regime transitions to a terminal regime, the Q_and_F
    function's signature at that period does not include the state variable. But
    simulation_spacemap still passes all regime states to vmap_1d, causing
    `ValueError: list.index(x): x not in list`.

    See: https://github.com/OpenSourceEconomics/pylcm/issues/236
    """

    @categorical(ordered=False)
    class RegimeId:
        alive: ScalarInt
        dead: ScalarInt

    @categorical(ordered=False)
    class TypeVar:
        low: ScalarInt
        high: ScalarInt

    def utility(*, consumption: ContinuousAction, wealth: ContinuousState) -> FloatND:
        return jnp.log(consumption) + 0.01 * wealth

    def dead_utility() -> float:
        return 0.0

    def next_wealth(
        *,
        wealth: ContinuousState,
        consumption: ContinuousAction,
        type_var: DiscreteState,
    ) -> ContinuousState:
        """type_var affects wealth transition but does NOT appear in utility."""
        return (1 + 0.05 * type_var) * (wealth - consumption)

    def next_regime(age: float) -> ScalarInt:
        return jnp.where(age >= 2, RegimeId.dead, RegimeId.alive)

    ages = AgeGrid(start=0, inclusive_stop=3, step="Y")

    alive = UserRegime(
        functions={"utility": utility},
        states={
            "wealth": LinSpacedGrid(start=1, stop=100, n_points=10),
            "type_var": DiscreteGrid(category_class=TypeVar),
        },
        state_transitions={
            "wealth": next_wealth,
            "type_var": fixed_transition("type_var"),
        },
        actions={
            "consumption": LinSpacedGrid(start=1, stop=50, n_points=10),
        },
    )

    dead = UserRegime(functions={"utility": dead_utility})

    Model(
        regimes={"alive": alive, "dead": dead},
        ages=ages,
        regime_id_class=RegimeId,
        initial_nodes={ages.exact_values[0]: "alive"},
        edges={
            "alive": Transition(
                targets={"alive": (0, 1), "dead": (0, 1, 2)},
                law=DeterministicTransition(func=next_regime),
            )
        },
    )


@categorical(ordered=False)
class _OutputRegimeId:
    alive: ScalarInt


def _output_utility(wealth: ContinuousState) -> FloatND:
    return wealth


def _output_report(*, wealth: ContinuousState, report_scale: float) -> FloatND:
    return wealth * report_scale


def _output_identity(report: FloatND) -> FloatND:
    return report


def _output_from_helper(helper: FloatND) -> FloatND:
    return helper


def _output_model(
    *,
    functions: Mapping[FunctionName, UserFunction | Phased | CollectiveUtility],
    model_output: tuple[FunctionName, ...] = (),
    regime_output: tuple[FunctionName, ...] = (),
) -> Model:
    return (
        partial(Model, output_only_functions=model_output) if model_output else Model
    )(
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_OutputRegimeId,
        regimes={
            "alive": (
                partial(UserRegime, output_only_functions=regime_output)
                if regime_output
                else UserRegime
            )(
                states={"wealth": LinSpacedGrid(start=1.0, stop=3.0, n_points=3)},
                functions=functions,
            )
        },
        initial_nodes={0: "alive"},
        edges={},
    )


@pytest.mark.parametrize(
    "message", ["alive", "report", "unused", "Remove", "output_only_functions="]
)
def test_unread_functions_name_regime_and_every_function(message: str) -> None:
    """Unconsumed functions require an explicit output declaration."""
    with pytest.raises(RegimeInitializationError, match=message):
        _output_model(
            functions={
                "utility": _output_utility,
                "report": _output_report,
                "unused": lambda: 1.0,
            }
        )


@pytest.fixture(params=["model", "regime"])
def output_only_model(request: pytest.FixtureRequest) -> Model:
    """Build an output-only report declared at either supported level."""
    return _output_model(
        functions={"utility": _output_utility, "report": _output_report},
        model_output=("report",) if request.param == "model" else (),
        regime_output=("report",) if request.param == "regime" else (),
    )


def test_output_only_declaration_reaches_finalized_regime(
    output_only_model: Model,
) -> None:
    """An output declaration survives model finalization."""
    assert output_only_model.user_regimes["alive"].output_only_functions == ("report",)


def test_output_only_functions_keep_runtime_params(output_only_model: Model) -> None:
    """An output-only target lists its unresolved arguments as runtime params."""
    assert "report_scale" in output_only_model.get_params_template()["alive"]["report"]


def test_output_only_functions_require_runtime_params(output_only_model: Model) -> None:
    """Output-only targets require their ordinary runtime params at solve."""
    with pytest.raises(InvalidParamsError, match=r"Missing required parameter\(s\)"):
        output_only_model.solve(params={}, log_level="off")


@pytest.mark.parametrize(
    ("targets", "column", "expected"),
    [
        (["report", "utility"], "report", [4.0, 8.0]),
        (["report", "utility"], "utility", [1.0, 2.0]),
        ("all", "report", [4.0, 8.0]),
    ],
)
def test_output_only_functions_report_runtime_values(
    *,
    output_only_model: Model,
    targets: list[FunctionName] | Literal["all"],
    column: FunctionName,
    expected: list[float],
) -> None:
    """Reporting evaluates output-only and ordinary targets with supplied params."""
    result = output_only_model.simulate(
        log_level="off",
        params={"alive": {"report": {"report_scale": 4.0}}},
        initial_conditions={
            "age": jnp.array([0.0, 0.0]),
            "wealth": jnp.array([1.0, 2.0]),
            "regime_id": jnp.array([0, 0]),
        },
    )
    aaae(
        result.to_dataframe(additional_targets=targets)[column],
        expected,
        decimal=DECIMAL_PRECISION,
    )


def test_read_helper_is_reportable_without_output_only_declaration() -> None:
    """A function consumed by utility remains an available reporting target."""
    model = _output_model(
        functions={
            "utility": _output_identity,
            "report": _output_utility,
        }
    )
    result = model.simulate(
        log_level="off",
        params={},
        initial_conditions={
            "age": jnp.array([0.0]),
            "wealth": jnp.array([2.0]),
            "regime_id": jnp.array([0]),
        },
    )
    aaae(
        result.to_dataframe(additional_targets=["report"])["report"],
        [2.0],
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize(
    ("model_output", "regime_output", "message"),
    [
        (("report",), ("report",), "both|model level.*regime level"),
        (("missing",), (), "missing"),
        ((), ("missing",), "missing"),
        ((), ("utility",), "utility.*read|read.*utility"),
        (("utility",), (), "utility.*read|read.*utility"),
    ],
)
def test_output_only_declarations_reject_conflicts_missing_and_read_names(
    *,
    model_output: tuple[FunctionName, ...],
    regime_output: tuple[FunctionName, ...],
    message: str,
) -> None:
    """Output declarations name existing unread functions at exactly one level."""
    with pytest.raises(
        (ModelInitializationError, RegimeInitializationError), match=message
    ):
        _output_model(
            functions={"utility": _output_utility, "report": _output_report},
            model_output=model_output,
            regime_output=regime_output,
        )


@pytest.mark.parametrize("level", ["model", "regime"])
def test_collective_utility_cannot_be_declared_output_only(level: str) -> None:
    """A collective utility declaration is already consumed by the engine."""
    with pytest.raises(RegimeInitializationError, match=r"reads.*utility"):
        _output_model(
            functions={
                "utility": CollectiveUtility(
                    utilities={"second": _output_utility, "first": _output_utility},
                    tie_order=("first", "second"),
                )
            },
            model_output=("utility",) if level == "model" else (),
            regime_output=("utility",) if level == "regime" else (),
        )


def test_output_only_dependency_is_an_ordinary_read() -> None:
    """Output-only functions may use helpers without declaring those helpers."""
    model = _output_model(
        functions={
            "utility": _output_utility,
            "report": _output_from_helper,
            "helper": _output_utility,
        },
        regime_output=("report",),
    )
    assert set(model.user_regimes["alive"].functions) == {"utility", "report", "helper"}


def test_output_only_dependency_cannot_be_declared_for_output() -> None:
    """A helper consumed by a reporting function is already read."""
    with pytest.raises(RegimeInitializationError, match=r"reads.*helper"):
        _output_model(
            functions={
                "utility": _output_utility,
                "report": _output_from_helper,
                "helper": _output_utility,
            },
            regime_output=("report", "helper"),
        )


def test_simulation_phase_function_consumers_count_as_reads() -> None:
    """A helper used only by a simulation-phase utility is read by the model."""
    model = _output_model(
        functions={
            "utility": Phased(solve=_output_utility, simulate=_output_identity),
            "report": _output_utility,
        }
    )
    assert "report" in model.user_regimes["alive"].functions


@pytest.fixture
def output_only_broadcast_model() -> Model:
    """Build a reporting target that reads a model-level state."""
    return Model(
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_OutputRegimeId,
        regimes={"alive": UserRegime(functions={"utility": lambda: 0.0})},
        states={"wealth": LinSpacedGrid(start=1.0, stop=3.0, n_points=3)},
        functions={"report": _output_report},
        output_only_functions=("report",),
        initial_nodes={0: "alive"},
        edges={},
    )


def test_output_only_reporting_retains_broadcast_inputs_by_reachability(
    output_only_broadcast_model: Model,
) -> None:
    """An explicitly retained reporting target consumes its broadcast inputs."""
    assert "wealth" in output_only_broadcast_model.user_regimes["alive"].states


def test_output_only_broadcast_inputs_are_not_runtime_params(
    output_only_broadcast_model: Model,
) -> None:
    """A reporting input supplied by a model-level state needs no runtime param."""
    assert (
        "wealth"
        not in output_only_broadcast_model.get_params_template()["alive"]["report"]
    )


@pytest.fixture(params=[False, True])
def masked_output_only_model(
    request: pytest.FixtureRequest,
) -> Model:
    """A shared reporting declaration applies only where the function survives."""

    @categorical(ordered=False)
    class RegimeId:
        alive: ScalarInt
        dead: ScalarInt

    mask = request.param
    return Model(
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=RegimeId,
        regimes={
            "alive": UserRegime(
                functions={
                    "utility": lambda: 0.0,
                    **({} if mask else {"report": lambda: 2.0}),
                }
            ),
            "dead": UserRegime(
                functions={"utility": lambda: 0.0, **({"report": None} if mask else {})}
            ),
        },
        functions={"report": lambda: 2.0} if mask else {},
        output_only_functions=("report",),
        initial_nodes={0: "alive"},
        edges={},
    )


def test_model_output_only_names_apply_where_defined(
    masked_output_only_model: Model,
) -> None:
    """A shared reporting declaration reaches a regime that defines the target."""
    assert masked_output_only_model.user_regimes["alive"].output_only_functions == (
        "report",
    )


def test_model_output_only_names_respect_masks(masked_output_only_model: Model) -> None:
    """A shared reporting declaration excludes regimes without the target."""
    assert masked_output_only_model.user_regimes["dead"].output_only_functions == ()


def test_model_output_only_names_keep_functions_masked(
    masked_output_only_model: Model,
) -> None:
    """A model-level reporting declaration does not restore a masked target."""
    assert "report" not in masked_output_only_model.user_regimes["dead"].functions


def _output_positive(report: FloatND) -> BoolND:
    return report > 0.0


@pytest.mark.parametrize("declare_constraint", [False, True])
def test_constraints_read_their_helpers_and_need_no_output_declaration(
    *,
    declare_constraint: bool,
) -> None:
    """Constraints are engine consumers of the functions their predicates read."""

    def build() -> Model:
        return Model(
            ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
            regime_id_class=_OutputRegimeId,
            regimes={
                "alive": UserRegime(
                    states={"wealth": LinSpacedGrid(start=1.0, stop=3.0, n_points=3)},
                    functions={"utility": _output_utility, "report": _output_utility},
                    constraints={"allowed": _output_positive},
                    output_only_functions=("allowed",) if declare_constraint else (),
                )
            },
            initial_nodes={0: "alive"},
            edges={},
        )

    if declare_constraint:
        with pytest.raises(RegimeInitializationError, match=r"reads.*allowed"):
            build()
    else:
        assert "report" in build().user_regimes["alive"].functions


def _regression_run() -> tuple[Model, UserParams, dict[str, FloatND]]:
    model = regression.get_model(n_periods=3)
    params = regression.get_params(n_periods=3)
    initial_conditions = {
        "wealth": jnp.array([20.0, 50.0]),
        "age": jnp.array([18.0, 18.0]),
        "regime_id": jnp.array([regression.RegimeId.working_life] * 2),
    }
    return model, params, initial_conditions


def _value_arrays(
    solution: SolutionResult,
) -> dict[tuple[int, RegimeName], np.ndarray]:
    return {
        (step, regime): np.asarray(solution.values[step][regime])
        for step in sorted(solution.values)
        for regime in sorted(solution.values[step])
    }


def _same_values(*, got: SolutionResult, expected: SolutionResult) -> bool:
    got_arrays, expected_arrays = _value_arrays(got), _value_arrays(expected)
    return got_arrays.keys() == expected_arrays.keys() and all(
        np.array_equal(got_arrays[key], expected_arrays[key])
        for key in sorted(expected_arrays)
    )


def _bindings(owner: object) -> dict[str, int]:  # noqa: PAN001 - any object's attributes
    return {name: id(value) for name, value in vars(owner).items()}


def test_model_attributes_are_not_rebound_by_solve_and_simulate() -> None:
    """Solving and simulating leave every attribute of the model bound as built."""
    model, params, initial_conditions = _regression_run()
    built = _bindings(model)

    solution = model.solve(params=params, log_level="off")
    model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        solution=solution,
        log_level="off",
    )
    model.simulate(
        params=params, initial_conditions=initial_conditions, log_level="off"
    )

    assert _bindings(model) == built


def test_model_pickle_does_not_depend_on_use() -> None:
    """A model pickles to the same size before and after it solves."""
    model, params, _ = _regression_run()
    built = len(cloudpickle.dumps(model))

    model.solve(params=params, log_level="off")

    assert len(cloudpickle.dumps(model)) == built


def test_model_copies_and_pickles_start_with_empty_caches() -> None:
    """A copy, deep copy or pickle of a used model solves alike from empty caches."""
    model, params, _ = _regression_run()
    expected = model.solve(params=params, log_level="off")
    assert len(model._validated_selection_params) == 1

    for other in (
        copy.copy(model),
        copy.deepcopy(model),
        cloudpickle.loads(cloudpickle.dumps(model)),
    ):
        assert other != model
        assert hash(other) != hash(model)
        assert len(other._validated_selection_params) == 0
        assert _same_values(
            got=other.solve(params=params, log_level="off"), expected=expected
        )


def _done() -> FloatND:
    return jnp.asarray(0.0)


def _flow_of_state(kind: DiscreteState) -> FloatND:
    return 1.0 * kind


def _flow_of_action(kind: DiscreteAction) -> FloatND:
    return 1.0 * kind


def _model_with_named_variable(
    *,
    name: str,
    role: Literal["state", "action"],
    has_stages: bool,
    kind: type[DataclassInstance],
) -> Model:
    """A two-regime model whose only variable in regime `work` is `name`."""

    @categorical(ordered=False)
    class RegimeId:
        work: ScalarInt
        done: ScalarInt

    grid = DiscreteGrid(category_class=kind)
    utility = rename_arguments(
        _flow_of_state if role == "state" else _flow_of_action, mapper={"kind": name}
    )
    return Model(
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        stages=(("first", ("work",)), ("second", ("done",))) if has_stages else None,
        regimes={
            "work": UserRegime(
                states={name: grid} if role == "state" else {},
                state_transitions={name: fixed_transition(name)}
                if role == "state"
                else {},
                actions={name: grid} if role == "action" else {},
                functions={"utility": utility},
            ),
            "done": UserRegime(functions={"utility": _done}),
        },
        regime_id_class=RegimeId,
        initial_nodes={0: "work"},
        edges={"work": {"done": 0}},
    )


def _allowed(kind: DiscreteAction) -> BoolND:
    return kind >= 0


def _model_with_named_function(
    *,
    name: FunctionName,
    role: Literal["function", "constraint"],
    has_stages: bool,
    kind: type[DataclassInstance],
) -> Model:
    """A two-regime model whose regime `work` has a function or constraint `name`."""

    @categorical(ordered=False)
    class RegimeId:
        work: ScalarInt
        done: ScalarInt

    is_function = role == "function"
    return Model(
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        stages=(("first", ("work",)), ("second", ("done",))) if has_stages else None,
        regimes={
            "work": UserRegime(
                actions={"kind": DiscreteGrid(category_class=kind)},
                functions={
                    "utility": _flow_of_action,
                    **({name: _ten_times} if is_function else {}),
                },
                output_only_functions=(name,) if is_function else (),
                constraints={} if is_function else {name: _allowed},
            ),
            "done": UserRegime(functions={"utility": _done}),
        },
        regime_id_class=RegimeId,
        initial_nodes={0: "work"},
        edges={"work": {"done": 0}},
    )


def _ten_times(kind: DiscreteAction) -> FloatND:
    return 10.0 * kind


@pytest.mark.parametrize("role", ["function", "constraint"])
@pytest.mark.parametrize(
    ("name", "has_stages"),
    [
        ("age", False),
        ("agent_id", False),
        ("nested_policy_fallback", False),
        ("own_member", False),
        ("period", False),
        ("regime_name", False),
        ("value", False),
        ("stage", True),
    ],
)
def test_a_function_named_like_a_result_column_is_refused(
    *,
    role: Literal["function", "constraint"],
    name: FunctionName,
    has_stages: bool,
    binary_category_class: type[DataclassInstance],
) -> None:
    """Requested as a target, its numbers would replace the column of pylcm."""
    with pytest.raises(
        RegimeInitializationError,
        match=rf"(?s)regime 'work'.*{role.capitalize()} '{name}': "
        "the name is reserved",
    ):
        _model_with_named_function(
            name=name, role=role, has_stages=has_stages, kind=binary_category_class
        )


@pytest.mark.parametrize("name", ["stage", "V", "member", "regime_id"])
def test_a_function_name_that_no_result_column_has_is_kept(
    *, name: FunctionName, binary_category_class: type[DataclassInstance]
) -> None:
    """The function has its own column beside the value function."""
    model = _model_with_named_function(
        name=name, role="function", has_stages=False, kind=binary_category_class
    )
    frame = model.simulate(
        params={"discount_factor": 0.9},
        initial_conditions={
            "age": np.zeros(1),
            "regime_id": np.zeros(1, dtype=np.int32),
        },
        solution=None,
        seed=0,
        log_level="off",
    ).to_dataframe(additional_targets=[name])
    assert frame.query("period == 0")[["value", name]].to_numpy().tolist() == [[1, 10]]


@pytest.mark.parametrize(
    ("role", "name", "has_stages"),
    [
        *(
            (role, name, False)
            for role in ("state", "action")
            for name in (
                "age",
                "agent_id",
                "nested_policy_fallback",
                "own_member",
                "period",
                "regime_name",
                "value",
            )
        ),
        *(("state", name, False) for name in ("V", "member", "regime_id")),
        ("state", "stage", True),
        ("action", "stage", True),
    ],
)
def test_a_variable_named_like_a_result_column_is_refused(
    *,
    role: Literal["state", "action"],
    name: str,
    has_stages: bool,
    binary_category_class: type[DataclassInstance],
) -> None:
    """The refusal names the regime and the variable."""
    with pytest.raises(
        RegimeInitializationError,
        match=rf"(?s)regime 'work'.*{role.capitalize()} '{name}': "
        "the name is reserved",
    ):
        _model_with_named_variable(
            name=name, role=role, has_stages=has_stages, kind=binary_category_class
        )


@pytest.mark.parametrize(
    ("role", "name"),
    [
        ("state", "stage"),
        ("action", "stage"),
        ("action", "V"),
        ("action", "member"),
        ("action", "regime_id"),
    ],
)
def test_a_name_that_no_result_column_has_is_kept(
    *,
    role: Literal["state", "action"],
    name: str,
    binary_category_class: type[DataclassInstance],
) -> None:
    """The variable has its own column in the simulated panel."""
    model = _model_with_named_variable(
        name=name, role=role, has_stages=False, kind=binary_category_class
    )
    initial = {"age": np.zeros(1), "regime_id": np.zeros(1, dtype=np.int32)}
    if role == "state":
        initial[name] = np.ones(1, dtype=np.int32)
    frame = model.simulate(
        params={"discount_factor": 0.9},
        initial_conditions=initial,
        solution=None,
        seed=0,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)
    # An action takes the better category, which has code 1; the state starts there.
    assert frame.query("period == 0")[["value", name]].to_numpy().tolist() == [[1, 1]]


def _devices_without_cpu(backend: str | None = None) -> list[jax.Device]:
    """Stand in for `jax.devices` of a process started with `JAX_PLATFORMS=cuda`."""
    if backend == "cpu":
        raise RuntimeError("Unknown backend cpu")
    return _VISIBLE_DEVICES


_VISIBLE_DEVICES = jax.devices()


def _fail_to_compile(**_: PytreeValue) -> Never:
    pytest.fail("The solve compiled before it checked the CPU backend.")


def test_solve_without_a_cpu_backend_is_refused_before_compilation(
    *,
    monkeypatch: pytest.MonkeyPatch,
    binary_category_class: type[DataclassInstance],
) -> None:
    """The refusal names the setting to change."""
    model = _model_with_named_variable(
        name="kind", role="state", has_stages=False, kind=binary_category_class
    )
    monkeypatch.setattr(jax, "devices", _devices_without_cpu)
    monkeypatch.setattr(backward_induction, "_compile_all_functions", _fail_to_compile)
    with pytest.raises(ExecutionPlanningError, match="JAX_PLATFORMS=cuda,cpu"):
        model.solve(params={"discount_factor": 0.9}, log_level="off")
