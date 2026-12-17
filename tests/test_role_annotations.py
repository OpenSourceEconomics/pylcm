"""An argument that reads a state or action carries the alias of its role and kind.

A function of a regime that reads one of the regime's states or actions annotates
that argument with `ContinuousState`, `DiscreteState`, `ContinuousAction` or
`DiscreteAction`, matching the role and the grid kind. Any other annotation is
refused when the model is built, in one error that lists every such argument. A
role alias on a name that is not a state or action of the regime stays allowed.
"""

import re

import jax.numpy as jnp
import pytest

from lcm import (
    AgeGrid,
    CollectiveUtility,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    Phased,
    Regime,
    Transition,
)
from lcm.exceptions import ModelInitializationError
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
    UserFunction,
)
from lcm_examples import collective_regimes, tiny

_WEALTH = tiny.WEALTH_GRID


def _model(
    *, working_life: Regime = tiny.working_life, retirement: Regime = tiny.retirement
) -> Model:
    ages = AgeGrid(start=25, inclusive_stop=65, step="20Y")
    return Model(
        edges={
            "working_life": Transition(
                targets={
                    "retirement": tuple(ages.exact_values[:-1]),
                    "working_life": tuple(ages.exact_values[:-2]),
                },
                law=tiny.WORKING_LIFE_LAW,
            )
        },
        regimes={"working_life": working_life, "retirement": retirement},
        ages=ages,
        regime_id_class=tiny.RegimeId,
        initial_nodes={ages.exact_values[0]: "working_life"},
    )


def _line(
    *,
    regime: RegimeName,
    function: FunctionName,
    argument: str,
    found: str,
    expected: str,
) -> str:
    return re.escape(
        f"regime '{regime}', function '{function}', argument '{argument}': "
        f"{found}, expected {expected}"
    )


def utility_retirement_float(*, wealth: FloatND, risk_aversion: float) -> FloatND:
    return wealth ** (1 - risk_aversion) / (1 - risk_aversion)


def utility_retirement_unannotated(*, wealth, risk_aversion: float) -> FloatND:  # noqa: ANN001 - the refused case
    return wealth ** (1 - risk_aversion) / (1 - risk_aversion)


def utility_retirement_discrete(
    *, wealth: DiscreteState, risk_aversion: float
) -> FloatND:
    return wealth ** (1 - risk_aversion) / (1 - risk_aversion)


def utility_retirement_action(
    *, wealth: ContinuousAction, risk_aversion: float
) -> FloatND:
    return wealth ** (1 - risk_aversion) / (1 - risk_aversion)


@pytest.mark.parametrize(
    ("utility", "found"),
    [
        (utility_retirement_float, "FloatND"),
        (utility_retirement_unannotated, "no annotation"),
        (utility_retirement_discrete, "DiscreteState"),
        (utility_retirement_action, "ContinuousAction"),
    ],
)
def test_continuous_state_without_its_alias_is_refused(
    *, utility: UserFunction, found: str
) -> None:
    retirement = tiny.retirement.replace(functions={"utility": utility})
    with pytest.raises(
        ModelInitializationError,
        match=_line(
            regime="retirement",
            function="utility",
            argument="wealth",
            found=found,
            expected="ContinuousState",
        ),
    ):
        _model(retirement=retirement)


def earnings_int(*, labor_supply: IntND, wage: float) -> FloatND:
    return jnp.where(labor_supply == tiny.LaborSupply.work, wage, 0.0)


def earnings_continuous(*, labor_supply: ContinuousAction, wage: float) -> FloatND:
    return jnp.where(labor_supply == tiny.LaborSupply.work, wage, 0.0)


def earnings_state(*, labor_supply: DiscreteState, wage: float) -> FloatND:
    return jnp.where(labor_supply == tiny.LaborSupply.work, wage, 0.0)


@pytest.mark.parametrize(
    ("earnings", "found"),
    [
        (earnings_int, "IntND"),
        (earnings_continuous, "ContinuousAction"),
        (earnings_state, "DiscreteState"),
    ],
)
def test_discrete_action_without_its_alias_is_refused(
    *, earnings: UserFunction, found: str
) -> None:
    working_life = tiny.working_life.replace(
        functions={**tiny.working_life.functions, "earnings": earnings}
    )
    with pytest.raises(
        ModelInitializationError,
        match=_line(
            regime="working_life",
            function="earnings",
            argument="labor_supply",
            found=found,
            expected="DiscreteAction",
        ),
    ):
        _model(working_life=working_life)


def end_of_period_wealth_state_consumption(
    *,
    wealth: ContinuousState,
    earnings: FloatND,
    taxes_transfers: FloatND,
    consumption: ContinuousState,
) -> FloatND:
    return wealth + earnings - taxes_transfers - consumption


def test_state_alias_on_an_action_is_refused() -> None:
    working_life = tiny.working_life.replace(
        functions={
            **tiny.working_life.functions,
            "end_of_period_wealth": end_of_period_wealth_state_consumption,
        }
    )
    with pytest.raises(
        ModelInitializationError,
        match=_line(
            regime="working_life",
            function="end_of_period_wealth",
            argument="consumption",
            found="ContinuousState",
            expected="ContinuousAction",
        ),
    ):
        _model(working_life=working_life)


def test_every_violation_is_listed_in_declared_order() -> None:
    working_life = tiny.working_life.replace(
        functions={**tiny.working_life.functions, "earnings": earnings_int}
    )
    retirement = tiny.retirement.replace(
        functions={"utility": utility_retirement_float}
    )
    with pytest.raises(ModelInitializationError) as error:
        _model(working_life=working_life, retirement=retirement)
    listed = [line for line in str(error.value).splitlines() if line.startswith("  - ")]
    assert listed == [
        (
            "  - regime 'working_life', function 'earnings', argument "
            "'labor_supply': IntND, expected DiscreteAction"
        ),
        (
            "  - regime 'retirement', function 'utility', argument 'wealth': "
            "FloatND, expected ContinuousState"
        ),
    ]


def end_of_period_wealth_role(
    *,
    wealth: ContinuousState,
    earnings: FloatND,
    taxes_transfers: FloatND,
    consumption: ContinuousAction,
) -> ContinuousState:
    return wealth + earnings - taxes_transfers - consumption


def next_wealth_role(
    *, end_of_period_wealth: ContinuousState, interest_rate: float
) -> ContinuousState:
    return (1 + interest_rate) * end_of_period_wealth


def borrowing_constraint_role(end_of_period_wealth: ContinuousState) -> BoolND:
    return end_of_period_wealth >= 0


def test_role_alias_on_a_derived_value_is_allowed() -> None:
    working_life = tiny.working_life.replace(
        functions={
            **tiny.working_life.functions,
            "end_of_period_wealth": end_of_period_wealth_role,
        },
        state_transitions={"wealth": next_wealth_role},
        constraints={"borrowing_constraint": borrowing_constraint_role},
    )
    model = _model(working_life=working_life)
    assert model.state_names(regime_name="working_life") == ("wealth",)


def retired_labor_supply() -> DiscreteAction:
    return jnp.asarray(tiny.LaborSupply.do_not_work)


def utility_retirement_with_earnings(
    *, wealth: ContinuousState, earnings: FloatND, risk_aversion: float
) -> FloatND:
    return (wealth + earnings) ** (1 - risk_aversion) / (1 - risk_aversion)


def test_action_alias_on_a_name_derived_in_another_regime_is_allowed() -> None:
    """`earnings` reads the action `labor_supply` at work, a derived value retired."""
    retirement = tiny.retirement.replace(
        functions={
            "utility": utility_retirement_with_earnings,
            "earnings": tiny.earnings,
            "labor_supply": retired_labor_supply,
        }
    )
    model = _model(retirement=retirement)
    assert model.state_names(regime_name="retirement") == ("wealth",)


def impute_career() -> ContinuousState:
    return jnp.asarray(0.0)


def next_career(career: ContinuousState) -> ContinuousState:
    return career + 1.0


def utility_with_career_role(
    *,
    consumption: ContinuousAction,
    labor_supply: DiscreteAction,
    career: ContinuousState,
    disutility_of_work: float,
    risk_aversion: float,
) -> FloatND:
    return (
        tiny.utility(
            consumption=consumption,
            labor_supply=labor_supply,
            disutility_of_work=disutility_of_work,
            risk_aversion=risk_aversion,
        )
        + 0.0 * career
    )


def utility_with_career_float(
    *,
    consumption: ContinuousAction,
    labor_supply: DiscreteAction,
    career: FloatND,
    disutility_of_work: float,
    risk_aversion: float,
) -> FloatND:
    return (
        tiny.utility(
            consumption=consumption,
            labor_supply=labor_supply,
            disutility_of_work=disutility_of_work,
            risk_aversion=risk_aversion,
        )
        + 0.0 * career
    )


def _carrying(utility: UserFunction) -> Regime:
    return tiny.working_life.replace(
        states={
            **tiny.working_life.states,
            "career": Phased(
                solve=impute_career,
                simulate=LinSpacedGrid(start=0.0, stop=3.0, n_points=4),
            ),
        },
        state_transitions={
            **tiny.working_life.state_transitions,
            "career": next_career,
        },
        functions={**tiny.working_life.functions, "utility": utility},
    )


def test_carried_state_reader_with_the_role_alias_is_allowed() -> None:
    """A state of the simulate phase only is derived in solve; one alias fits both."""
    model = _model(working_life=_carrying(utility_with_career_role))
    assert "career" not in model.state_names(regime_name="working_life")


def test_carried_state_reader_without_the_role_alias_is_refused() -> None:
    with pytest.raises(
        ModelInitializationError,
        match=_line(
            regime="working_life",
            function="utility",
            argument="career",
            found="FloatND",
            expected="ContinuousState",
        ),
    ):
        _model(working_life=_carrying(utility_with_career_float))


def shared_utility_f_float(*, wage: FloatND, work: DiscreteAction) -> FloatND:
    return wage * work + 30.0 * (1.0 - work)


def shared_utility_m(*, wage: ContinuousState, work: DiscreteAction) -> FloatND:
    return 2.0 * wage * work


def next_shared_wage(work: DiscreteAction) -> ContinuousState:
    return 40.0 * work + 8.0 * (1.0 - work)


def _collective_model(*, utility_f: UserFunction) -> Model:
    utility = CollectiveUtility(
        utilities={"m": shared_utility_m, "f": utility_f}, tie_order=("f", "m")
    )
    work = DiscreteGrid(category_class=collective_regimes.Work)
    return Model(
        edges={"couple": {"couple_terminal": 0}},
        regimes={
            "couple": Regime(actions={"work": work}, functions={"utility": utility}),
            "couple_terminal": Regime(
                actions={"work": work}, functions={"utility": utility}
            ),
        },
        states={"wage": LinSpacedGrid(start=8.0, stop=40.0, n_points=2)},
        state_transitions={"wage": next_shared_wage},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=collective_regimes.SharedDecisionRegimeId,
        initial_nodes={0: "couple"},
    )


def test_model_level_state_read_by_a_member_utility_needs_its_alias() -> None:
    with pytest.raises(
        ModelInitializationError,
        match=_line(
            regime="couple",
            function="utility_f",
            argument="wage",
            found="FloatND",
            expected="ContinuousState",
        ),
    ):
        _collective_model(utility_f=shared_utility_f_float)


def shared_utility_f(*, wage: ContinuousState, work: DiscreteAction) -> FloatND:
    return wage * work + 30.0 * (1.0 - work)


def test_model_level_state_read_with_its_alias_is_allowed() -> None:
    model = _collective_model(utility_f=shared_utility_f)
    assert model.state_names(regime_name="couple") == ("wage",)
