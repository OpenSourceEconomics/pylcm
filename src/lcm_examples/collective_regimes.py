"""Small collective-regime models for the documentation.

The first model isolates the couple's shared argmax with member-specific values,
declared as a single `CollectiveUtility`. The second adds same-period outside options
through the couple's own `CompositionAction`, with unilateral divorce with
participation constraints on the actions (`PCOnActions`). Either partner can leave, a
partner exactly indifferent leaves, and a partner who leaves pays a divorce cost, as in
the Eckstein-Keane-Lifshitz model. The state and action spaces remain hand-checkable.

In both models the couple chooses only her labor supply. He always works full time and
his earnings are constant. All consumption is public: both partners consume the
household's total earnings.

The couple that separates is the regime that decides. The married couple lands in
`married_with_participation`. Its composition action compares each member's value of
staying, at every action of the couple, with the value of that member's own single
regime minus the divorce cost. It keeps the best action both members accept. Where no
action is accepted, both partners leave in that period.
"""

import jax.numpy as jnp

from lcm import (
    AgeGrid,
    CollectiveUtility,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    Regime,
    categorical,
    fixed_transition,
)
from lcm.composition_actions import CompositionAction, Destination, PCOnActions
from lcm.execution import ExecutionConfig
from lcm.solvers import FactoredGridSearch, Solver
from lcm.typing import (
    ContinuousState,
    DiscreteAction,
    FloatND,
    ScalarInt,
)
from lcm_examples import with_solver


@categorical(ordered=True)
class Work:
    """Labor choice the members make together."""

    leisure: ScalarInt
    work: ScalarInt


@categorical(ordered=False)
class SharedDecisionRegimeId:
    """Regime ids for the shared-decision model."""

    couple: ScalarInt
    couple_terminal: ScalarInt


@categorical(ordered=False)
class DissolutionRegimeId:
    """Regime ids for the participation-and-dissolution model."""

    married: ScalarInt
    married_with_participation: ScalarInt
    married_terminal: ScalarInt
    single_f: ScalarInt
    single_m: ScalarInt


_DISCOUNT_FACTOR = 0.95

_SHARED_WAGE_GRID = LinSpacedGrid(
    start=8.0, stop=40.0, n_points=2, off_grid="extrapolate"
)
_DISSOLUTION_WAGE_GRID = LinSpacedGrid(
    start=1.0, stop=3.0, n_points=3, off_grid="extrapolate"
)
_MIDDLE_WAGE_LOWER = 1.5
_MIDDLE_WAGE_UPPER = 2.5
_EFFORT_COST = 0.25
_SHARED_EARNINGS_M = 20.0
_DISSOLUTION_EARNINGS_M = 1.0


def get_params() -> dict[str, float]:
    """Return the shared parameter values used by both examples."""
    return {"discount_factor": _DISCOUNT_FACTOR}


def _shared_utility_f(
    *,
    wage: ContinuousState,
    work: DiscreteAction,
) -> FloatND:
    consumption = _SHARED_EARNINGS_M + wage * work
    return consumption + 30.0 * (1.0 - work)


def _shared_utility_m(
    *,
    wage: ContinuousState,
    work: DiscreteAction,
) -> FloatND:
    consumption = _SHARED_EARNINGS_M + wage * work
    return 2.0 * consumption


def _next_shared_wage(work: DiscreteAction) -> ContinuousState:
    return 40.0 * work + 8.0 * (1.0 - work)


def get_shared_decision_model(*, solver: Solver | None = None) -> Model:
    """Build a two-period collective model with one shared labor choice.

    Equal Pareto weights select one common action. The value function keeps
    both members' values at that common argmax.
    """
    shared_utility = CollectiveUtility(
        utilities={"m": _shared_utility_m, "f": _shared_utility_f}, tie_order=("f", "m")
    )
    couple = Regime(
        states={"wage": _SHARED_WAGE_GRID},
        state_transitions={"wage": _next_shared_wage},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={"utility": shared_utility},
        solver=FactoredGridSearch(),
    )
    couple_terminal = Regime(
        states={"wage": _SHARED_WAGE_GRID},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={"utility": shared_utility},
        solver=FactoredGridSearch(),
    )
    return Model(
        edges={"couple": {"couple_terminal": 0}},
        regimes=with_solver(
            regimes={
                "couple": couple,
                "couple_terminal": couple_terminal,
            },
            solver=solver,
        ),
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=SharedDecisionRegimeId,
        initial_nodes={0: "couple"},
        description="A shared household labor choice.",
    )


def _identity_wage(wage: ContinuousState) -> ContinuousState:
    return wage


def _effort_cost_utility(
    *,
    wage: ContinuousState,
    work: DiscreteAction,
) -> FloatND:
    return -_EFFORT_COST * work + 0.0 * wage


def _participation_utility_f(
    *,
    wage: ContinuousState,
    work: DiscreteAction,
) -> FloatND:
    consumption = _DISSOLUTION_EARNINGS_M + wage * work
    return 2.0 * consumption + 3.0 * (1.0 - work)


def _participation_utility_m(
    *,
    wage: ContinuousState,
    work: DiscreteAction,
) -> FloatND:
    consumption = _DISSOLUTION_EARNINGS_M + wage * work
    return consumption + 0.5 * (1.0 - work)


def _single_f_value(wage: ContinuousState) -> FloatND:
    return jnp.where(
        (wage > _MIDDLE_WAGE_LOWER) & (wage < _MIDDLE_WAGE_UPPER),
        7.5,
        3.5,
    )


def _single_m_value(wage: ContinuousState) -> FloatND:
    return 2.0 + 0.0 * wage


def _divorce_cost_f(wage: ContinuousState) -> FloatND:
    return -0.5 + 0.0 * wage


def _divorce_cost_m(wage: ContinuousState) -> FloatND:
    return -0.2 + 0.0 * wage


def get_dissolution_model(
    *,
    execution_config: ExecutionConfig = ExecutionConfig(),  # noqa: B008
    solver: Solver | None = None,
) -> Model:
    """Build a three-period collective model with participation and dissolution.

    At wage two, no action of the couple satisfies both participation constraints, so
    the couple's composition action sends each member to her or his own single regime
    in period 1, paying the divorce cost. `solver`, if given, solves every regime
    (say `GridSearch(lottery_contraction=True)`).
    """
    single_f = Regime(
        states={"wage": _DISSOLUTION_WAGE_GRID},
        functions={"utility": _single_f_value},
        solver=FactoredGridSearch(),
    )
    single_m = Regime(
        states={"wage": _DISSOLUTION_WAGE_GRID},
        functions={"utility": _single_m_value},
        solver=FactoredGridSearch(),
    )
    married_with_participation = Regime(
        states={"wage": _DISSOLUTION_WAGE_GRID},
        state_transitions={"wage": fixed_transition("wage")},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={
            "utility": CollectiveUtility(
                utilities={
                    "m": _participation_utility_m,
                    "f": _participation_utility_f,
                },
                tie_order=("f", "m"),
            )
        },
        composition_action=CompositionAction(
            destinations={
                "f": Destination(
                    regime="single_f",
                    projection={"wage": _identity_wage},
                    utility_adjustment=_divorce_cost_f,
                ),
                "m": Destination(
                    regime="single_m",
                    projection={"wage": _identity_wage},
                    utility_adjustment=_divorce_cost_m,
                ),
            },
            rule=PCOnActions(tie="leave"),
        ),
        solver=FactoredGridSearch(),
    )
    married = Regime(
        states={"wage": _DISSOLUTION_WAGE_GRID},
        state_transitions={"wage": fixed_transition("wage")},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={
            "utility": CollectiveUtility(
                utilities={"m": _effort_cost_utility, "f": _effort_cost_utility},
                tie_order=("f", "m"),
            )
        },
        solver=FactoredGridSearch(),
    )
    married_terminal = Regime(
        states={"wage": _DISSOLUTION_WAGE_GRID},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={
            "utility": CollectiveUtility(
                utilities={"m": _effort_cost_utility, "f": _effort_cost_utility},
                tie_order=("f", "m"),
            )
        },
        solver=FactoredGridSearch(),
    )
    return Model(
        edges={
            "married": {"married_with_participation": 0},
            "married_with_participation": {"married_terminal": 1},
        },
        regimes=with_solver(
            solver=solver,
            regimes={
                "married": married,
                "married_with_participation": married_with_participation,
                "married_terminal": married_terminal,
                "single_f": single_f,
                "single_m": single_m,
            },
        ),
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=DissolutionRegimeId,
        initial_nodes={0: "married"},
        description="Participation constraints and a unilateral dissolution decision.",
        execution_config=execution_config,
    )
