"""Process parameters supplied at run time belong to the regime that declares them.

Two regimes may carry a process of the same name, leave its parameters to `params`, and
get different values. The law of the regime an agent enters then governs the draw: its
nodes, its transition row and its simulated values. The reference in every test is the
same model with the same values written into its grids.
"""

import functools
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from lcm import (
    AgeGrid,
    ByAge,
    Gate,
    IrregSpacedGrid,
    JointTransition,
    LinSpacedGrid,
    MemberRoute,
    Model,
    NormalIIDProcess,
    ProjectedRegimeValue,
    Regime,
    TauchenAR1Process,
    Transition,
    categorical,
)
from lcm.consumption_savings_regime import ConsumptionSavingsRegime, LiquidMargin
from lcm.exceptions import InvalidValueFunctionError
from lcm.solvers import (
    DCEGM,
    FactoredGridSearch,
    GridSearch,
    RFCEnvelope,
    Solver,
)
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    FloatND,
    RegimeName,
    ScalarInt,
    UserParams,
    UserParamsNode,
)
from tests.conftest import DECIMAL_PRECISION, EXACT_KERNEL_SKIP_REASON

type Law = Literal["in the grids", "in the params", "in the fixed params"]
type Family = Literal["ar1", "iid"]
type Draws = Literal["continuous", "nodes"]

_IN_THE_GRIDS: Law = "in the grids"
_LAWS: dict[Family, dict[str, dict[str, float]]] = {
    "ar1": {
        "young": {"mu": 0.0, "rho": 0.3, "sigma": 0.2, "n_std": 2.0},
        "old": {"mu": 0.4, "rho": 0.8, "sigma": 0.5, "n_std": 2.0},
    },
    "iid": {
        "young": {"mu": 0.0, "sigma": 0.2, "n_std": 1.5},
        "old": {"mu": 0.4, "sigma": 0.6, "n_std": 2.5},
    },
}
_FAMILIES: tuple[Family, ...] = ("ar1", "iid")
_WEALTH = LinSpacedGrid(start=1.0, stop=12.0, n_points=8)
_CONSUMPTION = LinSpacedGrid(start=0.5, stop=8.0, n_points=9)
_SAVINGS = IrregSpacedGrid(points=np.linspace(0.0, 12.0, 25))
_EDGES = {
    "young": {"old": (0,)},
    "old": {"old": (1,), "dead": (2,)},
}
_SOLVERS = {
    "grid_search": GridSearch(),
    "contracted_grid_search": GridSearch(lottery_contraction=True),
    "factored_grid_search": FactoredGridSearch(),
}


@categorical(ordered=False)
class _RegimeId:
    young: ScalarInt
    old: ScalarInt
    dead: ScalarInt


@categorical(ordered=False)
class _TwoRegimeId:
    young: ScalarInt
    old: ScalarInt


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_the_entered_regimes_law_weights_its_values(
    *, solver: Solver, family: Family
) -> None:
    """Both regimes' values equal those of the model with the law in its grids."""
    _assert_same_values(
        got=_solve(solver=solver, family=family, law="in the params"),
        expected=_solve(solver=solver, family=family, law=_IN_THE_GRIDS),
    )


@pytest.mark.parametrize("family", _FAMILIES)
def test_a_law_in_the_fixed_params_weights_the_entered_regimes_values(
    family: Family,
) -> None:
    """Fixing each regime's law through `fixed_params` gives the same values."""
    got, expected = (
        _solve(solver=FactoredGridSearch(), family=family, law=law)
        for law in ("in the fixed params", _IN_THE_GRIDS)
    )
    _assert_same_values(got=got, expected=expected)


@pytest.mark.parametrize(
    ("solver", "family", "simulated_draws"),
    [
        (GridSearch(), "ar1", "continuous"),
        (GridSearch(lottery_contraction=True), "ar1", "continuous"),
        (FactoredGridSearch(), "ar1", "continuous"),
        (FactoredGridSearch(), "ar1", "nodes"),
        (FactoredGridSearch(), "iid", "continuous"),
        (FactoredGridSearch(), "iid", "nodes"),
    ],
)
def test_simulated_values_are_drawn_from_the_entered_regimes_law(
    *, solver: Solver, family: Family, simulated_draws: Draws
) -> None:
    """The simulated panel equals that of the model with the law in its grids."""
    got, expected = (
        _simulate(
            solver=solver, family=family, law=law, simulated_draws=simulated_draws
        )
        for law in ("in the params", _IN_THE_GRIDS)
    )
    _assert_same_panel(got=got, expected=expected)


@pytest.mark.parametrize("family", _FAMILIES)
def test_a_law_in_the_fixed_params_is_drawn_from_the_entered_regimes_law(
    family: Family,
) -> None:
    """Fixing each regime's law through `fixed_params` gives the same panel."""
    got, expected = (
        _simulate(solver=FactoredGridSearch(), family=family, law=law)
        for law in ("in the fixed params", _IN_THE_GRIDS)
    )
    _assert_same_panel(got=got, expected=expected)


@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_a_policy_lookup_uses_the_entered_regimes_law(solver: Solver) -> None:
    """The value of a young agent about to turn old follows the old regime's law."""
    got, expected = (
        _lookup(solver=solver, law=law) for law in ("in the params", _IN_THE_GRIDS)
    )
    np.testing.assert_array_almost_equal(got, expected, decimal=DECIMAL_PRECISION)


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
def test_dcegm_reads_the_entered_regimes_nodes_in_its_resources() -> None:
    """Income in next period's budget takes the entered regime's nodes."""
    _assert_same_values(
        got=_values(_savers(law="in the params")),
        expected=_values(_savers(law=_IN_THE_GRIDS)),
    )


@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_a_new_law_reuses_the_compiled_programs(solver: Solver) -> None:
    """A model solved again under another income law compiles nothing."""
    _assert_a_new_law_compiles_nothing(
        solved=_young_and_old(solver=solver, family="ar1", law="in the params"),
        fresh=_young_and_old(solver=solver, family="ar1", law="in the params"),
    )


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
def test_a_new_law_reuses_the_programs_of_dcegm() -> None:
    """A DC-EGM model solved again under another income law compiles nothing."""
    _assert_a_new_law_compiles_nothing(
        solved=_savers(law="in the params"), fresh=_savers(law="in the params")
    )


def _assert_a_new_law_compiles_nothing(
    *, solved: tuple[Model, UserParams], fresh: tuple[Model, UserParams]
) -> None:
    """Solve one model twice; the second solve agrees with the fresh model's."""
    model, params = solved
    model.solve(params=params, log_level="off")
    compiled = frozenset(model._solve_executable_cache.compiled)
    changed = {
        **params,
        "young": {"income": {**_LAWS["ar1"]["young"], "mu": 0.1}},
        "old": {"income": {**_LAWS["ar1"]["old"], "sigma": 0.4}},
    }

    got = _values((model, changed))

    assert compiled
    assert frozenset(model._solve_executable_cache.compiled) == compiled
    _assert_same_values(got=got, expected=_values((fresh[0], changed)))


@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_a_carried_law_may_be_partly_fixed_and_partly_supplied(solver: Solver) -> None:
    """Fixing the means and supplying the scales gives the law with both.

    Income is worth itself, so a young agent is worth `income + 0.5 * mu_old`.
    """
    model = _two_ages(
        young=NormalIIDProcess(n_points=3, gauss_hermite=False, n_std=1.0),
        old=NormalIIDProcess(n_points=3, gauss_hermite=False, n_std=1.0),
        solver=solver,
        fixed_params={"young": {"income": {"mu": 0.0}}, "old": {"income": {"mu": 1.0}}},
    )
    values = _young_values(
        model=model,
        params={"young": {"income": {"sigma": 0.5}}, "old": {"income": {"sigma": 1.0}}},
    )
    np.testing.assert_array_almost_equal(
        values, [0.0, 0.5, 1.0], decimal=DECIMAL_PRECISION
    )


@pytest.mark.parametrize("solver", _SOLVERS.values(), ids=_SOLVERS)
def test_a_joint_transition_lands_on_the_supplied_nodes(solver: Solver) -> None:
    """A lottery over 0.5 and 1.5 lands between the nodes 0, 1 and 2 of `mu = 1`."""
    values = _young_values(
        model=_lottery_model(solver=solver),
        params={"young": {"income": {"mu": 0.0}}, "old": {"income": {"mu": 1.0}}},
    )
    np.testing.assert_array_almost_equal(
        values, np.array([-1.0, 0.0, 1.0]) + 0.5 * 1.25, decimal=DECIMAL_PRECISION
    )


def test_a_joint_transition_off_the_supplied_nodes_is_refused() -> None:
    """With `mu = 5` the nodes start at 4, so an income of 0.5 has no value."""
    with pytest.raises(InvalidValueFunctionError):
        _young_values(
            model=_lottery_model(solver=GridSearch()),
            params={"young": {"income": {"mu": 0.0}}, "old": {"income": {"mu": 5.0}}},
        )


@pytest.mark.parametrize(("gate_mean", "continuation"), [(1.0, 0.5), (0.0, 0.0)])
def test_a_gate_and_a_process_of_the_same_name_keep_their_own_parameters(
    *, gate_mean: float, continuation: float
) -> None:
    """The gate reads its own `mu`; the process called `predicate` has another.

    The old agent is worth `predicate`, whose mean is 1, so an open gate adds 0.5.
    """
    model = Model(
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "young"},
        regimes={
            "dead": Regime(functions={"utility": _utility_dead}),
            **{
                name: Regime(
                    states={
                        "predicate": NormalIIDProcess(
                            n_points=3, gauss_hermite=False, n_std=1.0, sigma=1.0
                        )
                    },
                    functions={"utility": _utility_of_predicate},
                )
                for name in ("young", "old")
            },
        },
        edges={
            "young": Transition(
                law=ByAge(cases={0: "old"}),
                gates={
                    "old": Gate(
                        predicate=_is_open,
                        routes={
                            "only": MemberRoute(
                                fallback=ProjectedRegimeValue(
                                    regime="dead", projection={}
                                )
                            )
                        },
                    )
                },
            )
        },
    )
    values = _young_values(
        model=model,
        params={
            "young": {"predicate": {"mu": 0.0}},
            "old": {"predicate": {"mu": 1.0}},
            "edges": {"young": {"old": {"predicate": {"mu": gate_mean}}}},
        },
    )
    np.testing.assert_array_almost_equal(
        values, np.array([-1.0, 0.0, 1.0]) + continuation, decimal=DECIMAL_PRECISION
    )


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


def _assert_same_panel(*, got: pd.DataFrame, expected: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        got,
        expected,
        rtol=10.0**-DECIMAL_PRECISION,
        atol=10.0**-DECIMAL_PRECISION,
    )


def _values(built: tuple[Model, UserParams]) -> dict[tuple[int, str], np.ndarray]:
    model, params = built
    values = model.solve(params=params, log_level="off").values
    return {
        (period, regime): np.asarray(value)
        for period, by_regime in values.items()
        for regime, value in by_regime.items()
    }


@functools.cache
def _solve(
    *, solver: Solver, family: Family, law: Law
) -> dict[tuple[int, str], np.ndarray]:
    return _values(_young_and_old(solver=solver, family=family, law=law))


@functools.cache
def _simulate(
    *,
    solver: Solver,
    family: Family,
    law: Law,
    simulated_draws: Draws = "continuous",
) -> pd.DataFrame:
    model, params = _young_and_old(
        solver=solver, family=family, law=law, simulated_draws=simulated_draws
    )
    return model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.linspace(1.0, 12.0, 8),
            "income": jnp.zeros(8),
            "age": jnp.zeros(8),
            "regime_id": jnp.zeros(8, dtype=jnp.int32),
        },
        seed=3,
        log_level="off",
    ).to_dataframe()


def _lookup(*, solver: Solver, law: Law) -> FloatND:
    model, params = _young_and_old(solver=solver, family="ar1", law=law)
    return model.lookup_policy(
        params=params,
        solution=model.solve(params=params, log_level="off"),
        period=0,
        regime_name="young",
        states={"wealth": jnp.array([1.7, 4.2, 8.8]), "income": jnp.zeros(3)},
    ).value


def _process(
    *,
    family: Family,
    regime_name: RegimeName,
    law: Law,
    simulated_draws: Draws = "continuous",
) -> TauchenAR1Process | NormalIIDProcess:
    values = _LAWS[family][regime_name] if law == "in the grids" else {}
    if family == "ar1":
        return TauchenAR1Process(
            n_points=5,
            gauss_hermite=False,
            simulated_draws=simulated_draws,
            rho=values.get("rho"),
            sigma=values.get("sigma"),
            mu=values.get("mu"),
            n_std=values.get("n_std"),
        )
    return NormalIIDProcess(
        n_points=5,
        gauss_hermite=False,
        simulated_draws=simulated_draws,
        sigma=values.get("sigma"),
        mu=values.get("mu"),
        n_std=values.get("n_std"),
    )


def _supplied(family: Family) -> dict[str, UserParamsNode]:
    return {name: {"income": dict(law)} for name, law in _LAWS[family].items()}


def _utility(*, consumption: ContinuousAction, income: ContinuousState) -> FloatND:
    return jnp.log(consumption) + 0.3 * income


def _utility_of_consumption(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _utility_dead() -> FloatND:
    return jnp.asarray(0.0)


def _affordable(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction, income: ContinuousState
) -> ContinuousState:
    return jnp.clip(wealth - consumption + jnp.exp(income), 1.0, 12.0)


def _young_and_old(
    *,
    solver: Solver,
    family: Family,
    law: Law,
    simulated_draws: Draws = "continuous",
) -> tuple[Model, UserParams]:
    """One period young, two periods old, each regime with an income law of its own."""
    working = {
        name: Regime(
            states={
                "wealth": _WEALTH,
                "income": _process(
                    family=family,
                    regime_name=name,
                    law=law,
                    simulated_draws=simulated_draws,
                ),
            },
            state_transitions={"wealth": _next_wealth},
            actions={"consumption": _CONSUMPTION},
            functions={"utility": _utility},
            constraints={"affordable": _affordable},
            solver=solver,
        )
        for name in ("young", "old")
    }
    return _model(
        regimes={
            **working,
            "dead": Regime(functions={"utility": _utility_dead}, solver=solver),
        },
        law=law,
        supplied=_supplied(family),
    )


def _model(
    *,
    regimes: dict[str, Regime],
    law: Law,
    supplied: dict[str, UserParamsNode],
) -> tuple[Model, UserParams]:
    model = Model(
        regimes=regimes,
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "young"},
        edges=_EDGES,
        fixed_params=supplied if law == "in the fixed params" else {},
    )
    return model, {
        "discount_factor": 0.95,
        **(supplied if law == "in the params" else {}),
    }


def _resources(
    *, wealth: ContinuousState, income: ContinuousState, interest_rate: float
) -> FloatND:
    return (1.0 + interest_rate) * wealth + jnp.exp(income)


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


def _next_wealth_from_savings(savings: FloatND) -> ContinuousState:
    return savings


def _inverse_marginal_utility(marginal_continuation: FloatND) -> FloatND:
    return 1.0 / marginal_continuation


def _savers(*, law: Law) -> tuple[Model, UserParams]:
    """Two regimes solved by DC-EGM whose budgets include the income draw."""
    savers = {
        name: ConsumptionSavingsRegime(
            states={
                "wealth": _WEALTH,
                "income": _process(family="ar1", regime_name=name, law=law),
            },
            state_transitions={"wealth": _next_wealth_from_savings},
            actions={"consumption": _CONSUMPTION},
            functions={
                "utility": _utility_of_consumption,
                "resources": _resources,
                "savings": _savings,
                "inverse_marginal_utility": _inverse_marginal_utility,
            },
            solver=DCEGM(savings_grid=_SAVINGS, envelope=RFCEnvelope()),
            liquid=LiquidMargin(
                state="wealth",
                action="consumption",
                resources="resources",
                post_decision_state="savings",
            ),
        )
        for name in ("young", "old")
    }
    model, params = _model(
        regimes={**savers, "dead": Regime(functions={"utility": _utility_dead})},
        law=law,
        supplied=_supplied("ar1"),
    )
    return model, {**params, "interest_rate": 0.0}


def _income(income: ContinuousState) -> FloatND:
    return income


def _utility_of_predicate(predicate: ContinuousState) -> FloatND:
    return predicate


def _is_open(*, mu: float) -> BoolND:
    return jnp.asarray(mu > 0.0)


def _landing(lot: FloatND) -> ContinuousState:
    return lot


def _lottery_probabilities() -> FloatND:
    return jnp.array([0.25, 0.75])


def _two_ages(
    *,
    young: NormalIIDProcess,
    old: NormalIIDProcess,
    solver: Solver,
    fixed_params: UserParams | None = None,
    lottery: JointTransition | None = None,
) -> Model:
    """One period young and one period old, worth the income in each."""
    return Model(
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_TwoRegimeId,
        initial_nodes={0: "young"},
        edges={"young": {"old": (0,)}},
        regimes={
            "young": Regime(
                states={"income": young},
                functions={"utility": _income},
                joint_transitions={} if lottery is None else {"old": {"lot": lottery}},
                solver=solver,
            ),
            "old": Regime(
                states={"income": old}, functions={"utility": _income}, solver=solver
            ),
        },
        fixed_params=fixed_params or {},
    )


def _lottery_model(*, solver: Solver) -> Model:
    process = NormalIIDProcess(n_points=3, gauss_hermite=False, n_std=1.0, sigma=1.0)
    return _two_ages(
        young=process,
        old=process,
        solver=solver,
        lottery=JointTransition(
            support_size=2,
            support=jnp.array([0.5, 1.5]),
            probabilities=_lottery_probabilities,
            outputs={"income": _landing},
        ),
    )


def _young_values(*, model: Model, params: dict[str, UserParamsNode]) -> np.ndarray:
    solution = model.solve(params={"discount_factor": 0.5, **params}, log_level="off")
    return np.asarray(solution.values[0]["young"]).ravel()
