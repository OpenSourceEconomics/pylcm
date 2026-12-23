"""Grid points supplied through the parameters belong to the regime that declares them.

Two regimes may carry a state or an action of the same name on
`IrregSpacedGrid(n_points=...)` and get different points in `params`. A regime that
reads another regime's value, or evaluates its problem as an outside option, uses that
other regime's points. The reference in every test is the same model with the same
points written into its grids.
"""

import dataclasses
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from lcm import (
    AdditiveShockTransition,
    AgeGrid,
    ByAge,
    DiscreteGrid,
    Gate,
    IrregSpacedGrid,
    MemberRoute,
    Model,
    ProjectedRegimeValue,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.shocks import GaussHermite, Normal, Product, ShockGroup
from lcm.solvers import FactoredGridSearch, GridSearch, Solver
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    FloatND,
    OffGrid,
    ScalarInt,
    UserParams,
    UserParamsNode,
)
from tests.conftest import DECIMAL_PRECISION
from tests.test_models import factored_grid_search_models as fm

type Points = Literal["in the grids", "in the params", "in the fixed params"]

_YOUNG_POINTS = (1.0, 2.0, 3.5, 5.0, 6.0, 7.5, 9.0, 10.0)
_OLD_POINTS = (1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0)
_CONSUMPTION = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
_OUTSIDE_WEALTH = (0.4, 0.9, 1.6, 2.5, 4.0, 6.0, 8.0, 10.0)
_OUTSIDE_CONSUMPTION = (0.5, 0.6, 0.8, 1.1, 1.5, 2.0, 2.7, 3.6, 4.8, 6.3, 8.0, 10.0)
_EDGES = {
    "young": {"young": (0,), "old": (1,)},
    "old": {"old": (2,), "dead": (3,)},
}
_SOLVERS = {
    "grid_search": GridSearch(),
    "contracted_grid_search": GridSearch(lottery_contraction=True),
    "factored_grid_search": FactoredGridSearch(),
}


_PLACES: tuple[Points, ...] = ("in the grids", "in the params", "in the fixed params")


@categorical(ordered=False)
class _GatedRegimeId:
    young: ScalarInt
    old: ScalarInt


@categorical(ordered=False)
class _RegimeId:
    young: ScalarInt
    old: ScalarInt
    dead: ScalarInt


@categorical(ordered=True)
class _Work:
    no: ScalarInt
    yes: ScalarInt


@pytest.mark.parametrize("points", ["in the params", "in the fixed params"])
@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_a_regime_reads_the_next_regimes_values_on_that_regimes_points(
    *, solver: Solver, points: Points
) -> None:
    """Both regimes' values equal those of the model with the points in its grids."""
    _assert_same_values(
        got=_solve(solver=solver, points=points),
        expected=_solve(solver=solver, points="in the grids"),
    )


@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_a_regime_without_the_state_reads_the_next_regimes_points(
    *, solver: Solver
) -> None:
    """A state that only the next regime carries is placed on that regime's points."""
    _assert_same_values(
        got=_solve(solver=solver, points="in the params", young_state="cash"),
        expected=_solve(solver=solver, points="in the grids", young_state="cash"),
    )


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_a_law_may_have_an_argument_called_points(
    *, solver: Solver, fixed: bool
) -> None:
    """An argument `points` of a state law is an ordinary parameter."""
    model, params = _young_and_old(solver=solver, points="in the grids")
    young = model.user_regimes["young"]
    supplied: dict[str, UserParamsNode] = {"young": {"next_wealth": {"points": 1.0}}}
    with_argument = Model(
        regimes={
            **model.user_regimes,
            "young": young.replace(state_transitions={"wealth": _next_wealth_points}),
        },
        ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "young"},
        edges=_EDGES,
        fixed_params=supplied if fixed else {},
    )
    _assert_same_values(
        got=_values(
            model=with_argument, params=params if fixed else {**params, **supplied}
        ),
        expected=_values(model=model, params=params),
    )


def test_a_value_averaged_over_an_additive_shock_uses_the_next_regimes_points() -> None:
    """The average over a bill is taken on the points of the regime it leads into."""
    _assert_same_values(
        got=_solve(solver=GridSearch(), points="in the params", bill=True),
        expected=_solve(solver=GridSearch(), points="in the grids", bill=True),
    )


def test_a_landing_is_checked_against_the_next_regimes_points() -> None:
    """A landing beyond the regime's own points, but on the next regime's, is legal."""
    got, expected = (
        _solve(solver=GridSearch(), points=points, old_off_grid="raise")
        for points in ("in the params", _GRIDS)
    )
    _assert_same_values(got=got, expected=expected)


@pytest.mark.parametrize("points", ["in the params", "in the fixed params"])
@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_simulated_choices_use_the_next_regimes_points(
    *, solver: Solver, points: Points
) -> None:
    """The simulated panel equals that of the model with the points in its grids."""
    pd.testing.assert_frame_equal(
        _simulate(solver=solver, points=points),
        _simulate(solver=solver, points="in the grids"),
        rtol=10.0**-DECIMAL_PRECISION,
        atol=10.0**-DECIMAL_PRECISION,
    )


@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_a_policy_lookup_uses_the_next_regimes_points(*, solver: Solver) -> None:
    """The value and choice at an agent's wealth equal the fixed-points model's."""
    looked_up = []
    for points in ("in the params", "in the grids"):
        model, params = _young_and_old(solver=solver, points=points)
        looked_up.append(
            model.lookup_policy(
                params=params,
                solution=model.solve(params=params, log_level="off"),
                period=1,
                regime_name="young",
                states={"wealth": jnp.array([1.7, 4.2, 8.8])},
            )
        )
    got, expected = looked_up
    np.testing.assert_array_almost_equal(
        got.value, expected.value, decimal=DECIMAL_PRECISION
    )
    assert got.actions is not None
    assert expected.actions is not None
    np.testing.assert_array_equal(
        got.actions["consumption"], expected.actions["consumption"]
    )


@pytest.mark.parametrize("points", ["in the params", "in the fixed params"])
@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_an_outside_option_is_evaluated_on_its_regimes_action_points(
    *, solver: Solver, points: Points
) -> None:
    """A couple's values do not depend on where a single's action points are given."""
    solutions = [_solve_divorce(solver=solver, points=p) for p in (points, _GRIDS)]
    _assert_same_values(got=solutions[0], expected=solutions[1])


@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_a_simulated_divorce_uses_the_outside_regimes_action_points(
    *, solver: Solver
) -> None:
    """Couples separate and consume as in the model with the points in its grids."""
    panels = []
    for points in ("in the params", _GRIDS):
        model, params = _divorce(solver=solver, points=points)
        panels.append(
            model.simulate(
                params=params,
                initial_conditions={
                    "wealth": jnp.linspace(1.0, 10.0, 8),
                    "income": jnp.zeros(8),
                    "age": jnp.zeros(8),
                    "regime_id": jnp.zeros(8, dtype=jnp.int32),
                    "own_member": jnp.arange(8) % 2,
                },
                seed=3,
                log_level="off",
            ).to_dataframe()
        )
    pd.testing.assert_frame_equal(
        panels[0],
        panels[1],
        rtol=10.0**-DECIMAL_PRECISION,
        atol=10.0**-DECIMAL_PRECISION,
    )


_GRIDS: Points = "in the grids"


@pytest.mark.parametrize("last", _PLACES)
@pytest.mark.parametrize("first", _PLACES)
def test_a_gated_edge_reads_both_landings_on_the_next_regimes_points(
    *, first: Points, last: Points
) -> None:
    """The gate's own parameter `points` stays apart from the state's grid points.

    At the state 1 the gate is closed and the landing is the projection to 1.5, worth
    0.5 * 3; at the state 2 it is open and worth 0.5 * 4.
    """
    model, params = _gated(first=first, last=last)
    values = _values(model=model, params=params)
    np.testing.assert_array_equal(values[0, "young"].ravel(), [2.5, 4.0])


def _assert_same_values(
    *,
    got: dict[tuple[int, str], np.ndarray],
    expected: dict[tuple[int, str], np.ndarray],
) -> None:
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_array_almost_equal(
            got[key], value, decimal=DECIMAL_PRECISION, err_msg=str(key)
        )


@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_new_points_reuse_the_compiled_programs(solver: Solver) -> None:
    """A model solved again on other points compiles nothing and reads the new ones."""
    model, params = _young_and_old(solver=solver, points="in the params")
    model.solve(params=params, log_level="off")
    compiled = frozenset(model._solve_executable_cache.compiled)
    changed = {
        **params,
        "young": {"wealth": {"points": 1.1 * jnp.asarray(_YOUNG_POINTS)}},
        "old": {"wealth": {"points": 1.2 * jnp.asarray(_OLD_POINTS)}},
    }

    got = _values(model=model, params=changed)

    fresh, _ = _young_and_old(solver=solver, points="in the params")
    expected = _values(model=fresh, params=changed)
    assert compiled
    assert frozenset(model._solve_executable_cache.compiled) == compiled
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_array_equal(got[key], value, err_msg=str(key))


def _values(*, model: Model, params: UserParams) -> dict[tuple[int, str], np.ndarray]:
    values = model.solve(params=params, log_level="off").values
    return {
        (period, regime): np.asarray(value)
        for period, by_regime in values.items()
        for regime, value in by_regime.items()
    }


def _solve(
    *,
    solver: Solver,
    points: Points,
    young_state: Literal["wealth", "cash"] = "wealth",
    bill: bool = False,
    old_off_grid: OffGrid = "extrapolate",
) -> dict[tuple[int, str], np.ndarray]:
    model, params = _young_and_old(
        solver=solver,
        points=points,
        young_state=young_state,
        bill=bill,
        old_off_grid=old_off_grid,
    )
    return _values(model=model, params=params)


def _simulate(*, solver: Solver, points: Points) -> pd.DataFrame:
    model, params = _young_and_old(solver=solver, points=points)
    return model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.array([1.0, 2.7, 4.4, 6.1, 8.3, 10.0]),
            "age": jnp.zeros(6),
            "regime_id": jnp.zeros(6, dtype=jnp.int32),
        },
        seed=3,
        log_level="off",
    ).to_dataframe()


def _utility_young(*, consumption: ContinuousAction, work: DiscreteAction) -> FloatND:
    return jnp.log(consumption) - 0.4 * work


def _utility_old(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _utility_dead() -> FloatND:
    return jnp.asarray(0.0)


def _affordable(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def _affordable_cash(*, consumption: ContinuousAction, cash: ContinuousState) -> BoolND:
    return consumption <= cash


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction, work: DiscreteAction
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + 1.0 + 1.5 * work


def _next_wealth_points(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    work: DiscreteAction,
    points: float,
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + points + 1.5 * work


def _next_wealth_from_cash(
    *, cash: ContinuousState, consumption: ContinuousAction, work: DiscreteAction
) -> ContinuousState:
    return 1.03 * (cash - consumption) + 1.0 + 1.5 * work


def _next_wealth_old(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return jnp.minimum(1.03 * (wealth - consumption) + 1.0, _OLD_POINTS[-1])


def _before_bill(
    *, wealth: ContinuousState, consumption: ContinuousAction, work: DiscreteAction
) -> FloatND:
    return 1.03 * (wealth - consumption) + 1.0 + 1.5 * work


def _minus_bill(next_xi: ContinuousState) -> FloatND:
    return -0.2 * jnp.exp(0.3 * next_xi)


def _young_and_old(
    *,
    solver: Solver,
    points: Points,
    young_state: Literal["wealth", "cash"] = "wealth",
    bill: bool = False,
    old_off_grid: OffGrid = "extrapolate",
) -> tuple[Model, UserParams]:
    """Two periods young, two periods old, each regime on wealth points of its own."""

    def grid(
        *, values: tuple[float, ...], off_grid: OffGrid = "extrapolate"
    ) -> IrregSpacedGrid:
        if points == "in the grids":
            return IrregSpacedGrid(points=np.array(values), off_grid=off_grid)
        return IrregSpacedGrid(n_points=len(values), off_grid=off_grid)

    consumption = IrregSpacedGrid(points=np.array(_CONSUMPTION))
    laws = (
        {"wealth": _next_wealth}
        if young_state == "wealth"
        else {"wealth": _next_wealth_from_cash, "cash": _next_wealth_from_cash}
    )
    young = Regime(
        states={young_state: grid(values=_YOUNG_POINTS)},
        state_transitions=laws,
        actions={
            "consumption": consumption,
            "work": DiscreteGrid(category_class=_Work),
        },
        functions={"utility": _utility_young},
        constraints={
            "affordable": _affordable if young_state == "wealth" else _affordable_cash
        },
        solver=solver,
    )
    if bill:
        young = dataclasses.replace(
            young,
            shocks=("bills",),
            state_transitions={
                "wealth": AdditiveShockTransition(
                    base="before_bill", shock="minus_bill"
                )
            },
            functions={
                "utility": _utility_young,
                "before_bill": _before_bill,
                "minus_bill": _minus_bill,
            },
        )
    supplied: dict[str, UserParamsNode] = {
        "young": {young_state: {"points": jnp.asarray(_YOUNG_POINTS)}},
        "old": {"wealth": {"points": jnp.asarray(_OLD_POINTS)}},
    }
    model = Model(
        regimes={
            "young": young,
            "old": Regime(
                states={"wealth": grid(values=_OLD_POINTS, off_grid=old_off_grid)},
                state_transitions={"wealth": _next_wealth_old},
                actions={"consumption": consumption},
                functions={"utility": _utility_old},
                constraints={"affordable": _affordable},
                solver=solver,
            ),
            "dead": Regime(functions={"utility": _utility_dead}, solver=solver),
        },
        ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "young"},
        edges=_EDGES,
        fixed_params=supplied if points == "in the fixed params" else {},
        shocks=(
            {
                "bills": ShockGroup(
                    shocks={"xi": Normal(mu=0.0, sigma=1.0)},
                    nodes=Product(xi=GaussHermite(3)),
                )
            }
            if bill
            else {}
        ),
    )
    return model, {
        "discount_factor": 0.95,
        **(supplied if points == "in the params" else {}),
    }


def _solve_divorce(
    *, solver: Solver, points: Points
) -> dict[tuple[int, str], np.ndarray]:
    model, params = _divorce(solver=solver, points=points)
    return _values(model=model, params=params)


def _divorce(*, solver: Solver, points: Points) -> tuple[Model, UserParams]:
    """A couple that may divorce; as a single, her grids have points of their own."""
    plain, params = fm.divorce_model("actions_stay")
    regimes = {
        name: dataclasses.replace(regime, solver=solver)
        for name, regime in plain.user_regimes.items()
    }
    regimes["single_her"] = dataclasses.replace(
        regimes["single_her"],
        states={
            "wealth": (
                IrregSpacedGrid(points=np.array(_OUTSIDE_WEALTH))
                if points == "in the grids"
                else IrregSpacedGrid(n_points=len(_OUTSIDE_WEALTH))
            )
        },
        actions={
            "consumption": (
                IrregSpacedGrid(points=np.array(_OUTSIDE_CONSUMPTION))
                if points == "in the grids"
                else IrregSpacedGrid(n_points=len(_OUTSIDE_CONSUMPTION))
            )
        },
    )
    supplied: dict[str, UserParamsNode] = {
        "consumption": {"points": jnp.asarray(_OUTSIDE_CONSUMPTION)},
        "wealth": {"points": jnp.asarray(_OUTSIDE_WEALTH)},
    }
    model = Model(
        regimes=regimes,
        ages=fm.AGES,
        regime_id_class=fm.DivorceRegimeId,
        initial_nodes={fm.AGES.exact_values[0]: "couple"},
        edges={
            "couple": {"couple": (0, 1), "retired": (2,)},
            "single_her": {"single_her": (0, 1), "dead": (2,)},
            "single_him": {"single_him": (0, 1), "dead": (2,)},
        },
        fixed_params=(
            {"single_her": supplied} if points == "in the fixed params" else {}
        ),
    )
    if points == "in the params":
        params = {
            **params,
            "single_her": {"next_wealth": {"interest_rate": 0.03}, **supplied},
        }
    return model, params


def _state_value(*, predicate: ContinuousState) -> FloatND:
    return predicate


def _twice_the_state(*, predicate: ContinuousState) -> FloatND:
    return 2.0 * predicate


def _above(*, predicate: ContinuousState, points: float) -> BoolND:
    return predicate > points


def _middle(*, predicate: ContinuousState) -> ContinuousState:
    return 0.0 * predicate + 1.5


def _surely() -> FloatND:
    return jnp.asarray(1.0)


def _gated(*, first: Points, last: Points) -> tuple[Model, UserParams]:
    """Two regimes with a state called `predicate`, the name of a gate's function."""
    nodes = (1.0, 2.0)
    places = {"young": first, "old": last}

    def grid(name: str) -> IrregSpacedGrid:
        if places[name] == "in the grids":
            return IrregSpacedGrid(points=np.array(nodes))
        return IrregSpacedGrid(n_points=len(nodes))

    def supplied(place: Points) -> dict[str, UserParamsNode]:
        return {
            name: {"predicate": {"points": jnp.asarray(nodes)}}
            for name, chosen in places.items()
            if chosen == place
        }

    model = Model(
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_GatedRegimeId,
        initial_nodes={0: "young"},
        regimes={
            "young": Regime(
                states={"predicate": grid("young")},
                state_transitions={"predicate": fixed_transition("predicate")},
                functions={"utility": _state_value},
            ),
            "old": Regime(
                states={"predicate": grid("old")},
                functions={"utility": _twice_the_state},
            ),
        },
        edges={
            "young": Transition(
                targets={"old": 0},
                law=ByAge(cases={0: {"old": StochasticTransition(func=_surely)}}),
                gates={
                    "old": Gate(
                        predicate=_above,
                        routes={
                            "only": MemberRoute(
                                target_member=None,
                                fallback=ProjectedRegimeValue(
                                    regime="old", projection={"predicate": _middle}
                                ),
                            )
                        },
                    )
                },
            )
        },
        fixed_params=supplied("in the fixed params"),
    )
    return model, {
        "discount_factor": 0.5,
        "edges": {"young": {"old": {"predicate": {"points": 1.5}}}},
        **supplied("in the params"),
    }
