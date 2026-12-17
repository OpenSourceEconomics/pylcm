"""Tests for _lcm.pandas_utils and categorical.to_categorical_dtype."""

import dataclasses
from typing import cast

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from jax import Array
from pandas.api.types import CategoricalDtype

from _lcm.pandas_utils import (
    _age_level_mapping,
    _build_discrete_grid_lookup,
    _grid_level_mapping,
    _map_level,
    _scheduled_consumer,
    array_from_series,
    convert_series_in_params,
    initial_conditions_from_dataframe,
)
from _lcm.params.edges import edge_params, regime_kernel_params
from _lcm.params.processing import broadcast_to_template
from _lcm.params.regime_template import create_edge_vocabulary
from _lcm.regime_law import bind_regime_law
from lcm import (
    AgeGrid,
    AgeRange,
    ByAge,
    DeterministicTransition,
    DiscreteGrid,
    JointTransition,
    LinSpacedGrid,
    Model,
    Phased,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import InvalidParamsError
from lcm.regime import Regime as UserRegime
from lcm.typing import (
    ContinuousState,
    DiscreteState,
    FloatND,
    ScalarFloat,
    ScalarInt,
)
from tests.simulation.initial_conditions._models import (
    make_heterogeneous_health_model,
)
from tests.test_models.basic_discrete import (
    Health,
)
from tests.test_models.regime_markov import EDGES as REGIME_MARKOV_EDGES
from tests.test_models.regime_markov import get_model as get_regime_markov_model
from tests.test_models.stochastic import get_model as get_stochastic_model


def _next_regime_code() -> int:
    """Stand in for the law of a non-terminal regime."""
    return 0


_NON_TERMINAL_LAW = bind_regime_law(transition=_next_regime_code)


@categorical(ordered=False)
class Occupation:
    blue_collar: ScalarInt
    white_collar: ScalarInt


def test_level_code_lookups_hold_immutable_snapshots() -> None:
    age = _age_level_mapping(AgeGrid(start=60, inclusive_stop=62, step="Y"))
    occupation = _grid_level_mapping(
        name="occupation", grid=DiscreteGrid(category_class=Occupation)
    )
    for mapping, labels, expected in (
        (age, (62.0, 60.0, 62.0, 61.0), (2, 0, 2, 1)),
        (occupation, ("white_collar", "blue_collar", "white_collar"), (1, 0, 1)),
    ):
        assert isinstance(
            getattr(mapping.get_code_from_label, "__self__", None), frozendict
        )
        np.testing.assert_array_equal(
            _map_level(mapping=mapping, level_values=pd.Index(labels)), expected
        )


def test_to_categorical_dtype_returns_correct_type() -> None:
    result = Health.to_categorical_dtype()  # ty: ignore[missing-attribute]
    assert isinstance(result, CategoricalDtype)


def test_to_categorical_dtype_has_correct_categories() -> None:
    result = Health.to_categorical_dtype()  # ty: ignore[missing-attribute]
    assert list(result.categories) == ["bad", "good"]


def test_to_categorical_dtype_preserves_order() -> None:
    result = Occupation.to_categorical_dtype()  # ty: ignore[missing-attribute]
    assert list(result.categories) == ["blue_collar", "white_collar"]


def test_to_categorical_dtype_is_not_ordered() -> None:
    result = Occupation.to_categorical_dtype()  # ty: ignore[missing-attribute]
    assert result.ordered is False


def test_to_categorical_dtype_ordered() -> None:
    @categorical(ordered=True)
    class Severity:
        mild: ScalarInt
        moderate: ScalarInt
        severe: ScalarInt

    result = Severity.to_categorical_dtype()  # ty: ignore[missing-attribute]
    assert result.ordered is True
    assert list(result.categories) == ["mild", "moderate", "severe"]


def test_build_discrete_grid_lookup_basic() -> None:
    regimes = frozendict(
        {
            "a": UserRegime(
                states={"health": DiscreteGrid(category_class=Health)},
                functions={"utility": lambda: 0.0},
            ),
        }
    )
    lookup = _build_discrete_grid_lookup(regimes)
    assert "health" in lookup
    assert lookup["health"].categories == ("bad", "good")


def test_build_discrete_grid_lookup_ignores_continuous() -> None:
    regimes = frozendict(
        {
            "a": UserRegime(
                states={
                    "health": DiscreteGrid(category_class=Health),
                    "wealth": LinSpacedGrid(start=0, stop=100, n_points=10),
                },
                functions={"utility": lambda: 0.0},
            ),
        }
    )
    lookup = _build_discrete_grid_lookup(regimes)
    assert "wealth" not in lookup
    assert "health" in lookup


def test_build_discrete_grid_lookup_inconsistent_raises() -> None:
    @categorical(ordered=False)
    class HealthAlt:
        sick: ScalarInt
        healthy: ScalarInt

    regimes = frozendict(
        {
            "a": UserRegime(
                states={"health": DiscreteGrid(category_class=Health)},
                functions={"utility": lambda: 0.0},
            ),
            "b": UserRegime(
                states={"health": DiscreteGrid(category_class=HealthAlt)},
                functions={"utility": lambda: 0.0},
            ),
        }
    )
    with pytest.raises(ValueError, match="Inconsistent DiscreteGrid"):
        _build_discrete_grid_lookup(regimes)


def test_convert_series_heterogeneous_grids() -> None:
    """convert_series_in_params handles per-regime grid lookup."""
    model = make_heterogeneous_health_model()
    assert model.ages is not None
    ages = model.ages.exact_values
    sr = pd.Series([1.0, 2.0, 3.0, 4.0], index=pd.Index(ages, name="age"))
    # Should not raise despite heterogeneous health grids
    internal = broadcast_to_template(
        params={"bonus": sr}, template=model._params_template, required=False
    )
    convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )


def test_convert_series_next_function_no_outcome_axis() -> None:
    """Period-indexed Series on a next_* function should not get outcome axis."""

    @categorical(ordered=False)
    class _RId:
        a: ScalarInt
        dead: ScalarInt

    def _next_wealth(
        *,
        wealth: ContinuousState,
        rate: float,
        period: int,  # noqa: ARG001 - a law reads the period it is given
    ) -> ContinuousState:
        return wealth * rate

    def _utility(wealth: ContinuousState) -> FloatND:
        return wealth

    def _dead_utility() -> float:
        return 0.0

    a = UserRegime(
        states={"wealth": LinSpacedGrid(start=0, stop=100, n_points=5)},
        state_transitions={"wealth": _next_wealth},
        functions={"utility": _utility},
    )
    dead = UserRegime(functions={"utility": _dead_utility})
    m = Model(
        regimes={"a": a, "dead": dead},
        ages=AgeGrid(start=25, inclusive_stop=75, step="10Y"),
        regime_id_class=_RId,
        initial_nodes={25: "a"},
        edges={"a": {"dead": AgeRange(exclusive_stop=75)}},
    )
    assert m.ages is not None
    ages = m.ages.exact_values
    sr = pd.Series(range(len(ages)), index=pd.Index(ages, name="age"), dtype=float)
    # Should not raise KeyError on continuous state 'wealth'
    internal = broadcast_to_template(
        params={"rate": sr}, template=m._params_template, required=False
    )
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=m.user_regimes,
        laws=m.graph.laws,
        ages=m.ages,
        regime_names_to_ids=m.regime_names_to_ids,
        declared_transitions=m._declared_transitions,
        declared_vocabulary=m._declared_edge_vocabulary,
    )
    assert result is not None


def test_heterogeneous_health_solve_simulate() -> None:
    """Solve and simulate with heterogeneous discrete grids, check DataFrame output."""
    model = make_heterogeneous_health_model()
    df = pd.DataFrame(
        {
            "regime_name": ["pre65", "pre65", "post65", "post65"],
            "health": ["disabled", "good", "bad", "good"],
            "wealth": [10.0, 50.0, 30.0, 70.0],
            "age": [50.0, 50.0, 70.0, 70.0],
        }
    )
    ic = initial_conditions_from_dataframe(
        df=df,
        user_regimes=model.user_regimes,
        regime_names_to_ids=model.regime_names_to_ids,
    )
    result = model.simulate(
        log_level="debug",
        params={"bonus": 0.0, "discount_factor": 0.95},
        initial_conditions=ic,
    )
    out = result.to_dataframe()

    # health column should be Categorical with merged ordered categories
    assert isinstance(out["health"].dtype, CategoricalDtype)
    assert list(out["health"].cat.categories) == ["disabled", "bad", "good"]
    assert out["health"].cat.ordered

    # Period 0: pre65 agents have correct health labels
    period_0 = out.query("period == 0").sort_values("agent_id")
    assert list(period_0["health"]) == ["disabled", "good"]

    # Period 2: post65 agents have correct health labels
    period_2 = out.query("period == 2 and regime_name == 'post65'").sort_values(
        "agent_id"
    )
    assert list(period_2["health"]) == ["bad", "good"]


def test_heterogeneous_health_simulate_with_categorical_codes() -> None:
    """With use_categorical_codes=True, health column contains raw integer codes."""
    model = make_heterogeneous_health_model()
    df = pd.DataFrame(
        {
            "regime_name": ["pre65", "post65"],
            "health": ["disabled", "good"],
            "wealth": [10.0, 70.0],
            "age": [50.0, 70.0],
        }
    )
    ic = initial_conditions_from_dataframe(
        df=df,
        user_regimes=model.user_regimes,
        regime_names_to_ids=model.regime_names_to_ids,
    )
    result = model.simulate(
        log_level="debug",
        params={"bonus": 0.0, "discount_factor": 0.95},
        initial_conditions=ic,
    )
    out = result.to_dataframe(use_categorical_codes=True)

    # health column should contain integer codes, not Categorical
    assert not isinstance(out["health"].dtype, CategoricalDtype)


def _make_partner_probs_array() -> FloatND:
    """Build a (n_periods=3, n_work=2, n_partner=2, n_next_partner=2) array."""
    return jnp.array(
        [
            [[[0.3, 0.7], [0.6, 0.4]], [[0.1, 0.9], [0.5, 0.5]]],
            [[[0.4, 0.6], [0.8, 0.2]], [[0.2, 0.8], [0.7, 0.3]]],
            [[[0.5, 0.5], [0.9, 0.1]], [[0.3, 0.7], [0.6, 0.4]]],
        ]
    )


def _array_to_series(*, arr: FloatND, model: Model) -> pd.Series:
    """Convert a probs array to a labeled Series with named MultiIndex using ages."""
    partner_labels = ("single", "partnered")
    work_labels = ("work", "retire")
    assert model.ages is not None
    ages = model.ages.values

    records = []
    for p in range(model.n_periods):
        for w_idx, w_label in enumerate(work_labels):
            for s_idx, s_label in enumerate(partner_labels):
                for ns_idx, ns_label in enumerate(partner_labels):
                    records.append(
                        (
                            (float(ages[p]), w_label, s_label, ns_label),
                            float(arr[p, w_idx, s_idx, ns_idx]),
                        )
                    )

    index = pd.MultiIndex.from_tuples(
        [r[0] for r in records],
        names=["age", "labor_supply", "partner", "next_partner"],
    )
    return pd.Series([r[1] for r in records], index=index)


def test_array_from_series_transition_basic_round_trip() -> None:
    """4D transition probs via array_from_series."""
    model = get_stochastic_model(3)
    arr = _make_partner_probs_array()
    series = _array_to_series(arr=arr, model=model)
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    result = array_from_series(
        sr=series,
        func=func,
        param_name="probs_array",
        func_name="next_partner",
        user_regimes=model.user_regimes,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        regime_name="working_life",
        array_writer=None,
    )[0]
    np.testing.assert_allclose(result, arr, atol=1e-7)


def test_array_from_series_transition_reordered_levels() -> None:
    """Reordered MultiIndex levels still produce correct output."""
    model = get_stochastic_model(3)
    arr = _make_partner_probs_array()
    series = _array_to_series(arr=arr, model=model)
    # Reorder levels: put next_partner first, then partner, work, age
    series = series.reorder_levels(["next_partner", "partner", "labor_supply", "age"])  # ty: ignore[invalid-argument-type]
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    result = array_from_series(
        sr=series,
        func=func,
        param_name="probs_array",
        func_name="next_partner",
        user_regimes=model.user_regimes,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        regime_name="working_life",
        array_writer=None,
    )[0]
    np.testing.assert_allclose(result, arr, atol=1e-7)


def test_array_from_series_transition_wrong_level_names_raises() -> None:
    """Wrong MultiIndex level names raise ValueError."""
    model = get_stochastic_model(3)
    arr = _make_partner_probs_array()
    series = _array_to_series(arr=arr, model=model)
    # Rename outcome level to something wrong
    series.index = series.index.set_names(
        ["age", "labor_supply", "partner", "wrong_name"]
    )
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    with pytest.raises(ValueError, match="level names"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_partner",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="working_life",
            array_writer=None,
        )[0]


def test_array_from_series_transition_invalid_label_raises() -> None:
    """Invalid categorical label in transition probs raises ValueError."""
    model = get_stochastic_model(3)
    arr = _make_partner_probs_array()
    series = _array_to_series(arr=arr, model=model)
    # Replace one label with an invalid one
    new_index = series.index.set_levels(["single", "INVALID"], level="partner")  # ty: ignore[missing-attribute]
    series.index = new_index
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    with pytest.raises(ValueError, match="Invalid labels"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_partner",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="working_life",
            array_writer=None,
        )[0]


def test_array_from_series_transition_period_level_raises() -> None:
    """Using 'period' instead of 'age' should raise a clear error."""
    model = get_stochastic_model(3)
    index = pd.MultiIndex.from_tuples(
        [(0, "work", "single", "single")],
        names=["period", "labor_supply", "partner", "next_partner"],
    )
    series = pd.Series([1.0], index=index)
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    with pytest.raises(ValueError, match="age"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_partner",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="working_life",
            array_writer=None,
        )[0]


def test_array_from_series_transition_duplicate_level_names_raises() -> None:
    """Duplicate MultiIndex level names should raise."""
    model = get_stochastic_model(3)
    index = pd.MultiIndex.from_tuples(
        [(40.0, "work", "single", "single")],
        names=["age", "labor_supply", "labor_supply", "next_partner"],
    )
    series = pd.Series([1.0], index=index)
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    with pytest.raises(ValueError, match="duplicate"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_partner",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="working_life",
            array_writer=None,
        )[0]


def test_array_from_series_surplus_ages_do_not_supply_missing_rows() -> None:
    """Discarding surplus rows still leaves required coordinates missing."""
    model = get_stochastic_model(3)
    arr = _make_partner_probs_array()
    series = _array_to_series(arr=arr, model=model)
    # Replace age level with invalid values
    series.index = series.index.set_codes([0] * len(series), level="age").set_levels(  # ty: ignore[missing-attribute]
        [999.0], level="age"
    )
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    with pytest.raises(InvalidParamsError, match="missing required"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_partner",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="working_life",
            array_writer=None,
        )[0]


def test_array_from_series_transition_sparse_input_is_rejected() -> None:
    """Missing required time-category cells cannot become numerical placeholders."""
    model = get_stochastic_model(3)
    # Provide only two of the required time-category cells.
    index = pd.MultiIndex.from_tuples(
        [
            (40.0, "work", "single", "single"),
            (40.0, "work", "single", "partnered"),
        ],
        names=["age", "labor_supply", "partner", "next_partner"],
    )
    series = pd.Series([0.3, 0.7], index=index)
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    with pytest.raises(InvalidParamsError, match="missing required"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_partner",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="working_life",
            array_writer=None,
        )[0]


def _make_regime_probs_array() -> FloatND:
    """Build a (n_periods=3, n_health=2, n_regimes=2) array."""
    return jnp.array(
        [
            [[0.95, 0.05], [0.98, 0.02]],  # age 60: bad=95%, good=98%
            [[0.90, 0.10], [0.96, 0.04]],  # age 61
            [[0.0, 1.0], [0.0, 1.0]],  # age 62: certain death
        ]
    )


def _regime_array_to_series(*, arr: FloatND, model: Model) -> pd.Series:
    """Convert a regime probs array to a labeled Series using ages."""
    health_labels = ("bad", "good")
    regime_labels = ("alive", "dead")
    assert model.ages is not None
    ages = model.ages.values

    records = []
    for period_idx in range(model.n_periods):
        for h_idx, h_label in enumerate(health_labels):
            for r_idx, r_label in enumerate(regime_labels):
                records.append(
                    (
                        (float(ages[period_idx]), h_label, r_label),
                        float(arr[period_idx, h_idx, r_idx]),
                    )
                )

    index = pd.MultiIndex.from_tuples(
        [r[0] for r in records],
        names=["age", "health", "next_regime"],
    )
    return pd.Series([r[1] for r in records], index=index)


def _alive_regime_law() -> StochasticTransition:
    """Return the `StochasticTransition` the `alive` regime's edges declare."""
    return cast("StochasticTransition", REGIME_MARKOV_EDGES["alive"].law)


def test_convert_series_regime_transition_under_a_schedule() -> None:
    """A Series for a regime transition law's parameter is converted.

    The law returns a probability vector over regimes, so the Series carries a
    `next_regime` level that becomes the array's trailing outcome axis.
    """
    model = get_regime_markov_model()
    arr = _make_regime_probs_array()
    series = _regime_array_to_series(arr=arr, model=model)
    internal = broadcast_to_template(
        params={"edges": {"alive": {"probs_array": series}}},
        template=model._params_template,
        required=False,
    )
    assert model.ages is not None
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    np.testing.assert_allclose(
        cast("FloatND", edge_params(flat_params=result, source="alive")["probs_array"]),
        arr,
        atol=1e-7,
    )


def test_array_from_series_regime_transition_basic_round_trip() -> None:
    """Regime transition probs via array_from_series."""
    model = get_regime_markov_model()
    arr = _make_regime_probs_array()
    series = _regime_array_to_series(arr=arr, model=model)
    func = _alive_regime_law()
    assert model.ages is not None
    result = array_from_series(
        sr=series,
        func=func,
        param_name="probs_array",
        func_name="next_regime",
        user_regimes=model.user_regimes,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        regime_name="alive",
        array_writer=None,
    )[0]
    np.testing.assert_allclose(result, arr, atol=1e-7)


def test_array_from_series_regime_transition_reordered_levels() -> None:
    """Reordered MultiIndex levels for regime transitions."""
    model = get_regime_markov_model()
    arr = _make_regime_probs_array()
    series = _regime_array_to_series(arr=arr, model=model)
    series = series.reorder_levels(["next_regime", "health", "age"])  # ty: ignore[invalid-argument-type]
    func = _alive_regime_law()
    assert model.ages is not None
    result = array_from_series(
        sr=series,
        func=func,
        param_name="probs_array",
        func_name="next_regime",
        user_regimes=model.user_regimes,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        regime_name="alive",
        array_writer=None,
    )[0]
    np.testing.assert_allclose(result, arr, atol=1e-7)


def test_array_from_series_regime_transition_wrong_level_names_raises() -> None:
    """Wrong MultiIndex level names for regime transition raise ValueError."""
    model = get_regime_markov_model()
    arr = _make_regime_probs_array()
    series = _regime_array_to_series(arr=arr, model=model)
    series.index = series.index.set_names(["age", "health", "wrong_name"])
    func = _alive_regime_law()
    assert model.ages is not None
    with pytest.raises(ValueError, match="level names"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_regime",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="alive",
            array_writer=None,
        )[0]


def test_array_from_series_regime_transition_invalid_label_raises() -> None:
    """Invalid regime label in transition probs raises ValueError."""
    model = get_regime_markov_model()
    arr = _make_regime_probs_array()
    series = _regime_array_to_series(arr=arr, model=model)
    new_index = series.index.set_levels(["alive", "INVALID"], level="next_regime")  # ty: ignore[missing-attribute]
    series.index = new_index
    func = _alive_regime_law()
    assert model.ages is not None
    with pytest.raises(ValueError, match="Invalid labels"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_regime",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="alive",
            array_writer=None,
        )[0]


def _build_partner_probs_series(model: Model) -> pd.Series:
    """Build a 4D Series with age x labor_supply x partner x next_partner MultiIndex."""
    partner_labels = ("single", "partnered")
    work_labels = ("work", "retire")
    assert model.ages is not None
    assert model.ages is not None
    ages = model.ages.values

    records = []
    val = 1.0
    for period_idx in range(model.n_periods):
        for w_label in work_labels:
            for p_label in partner_labels:
                for np_label in partner_labels:
                    records.append(
                        (
                            (float(ages[period_idx]), w_label, p_label, np_label),
                            val,
                        )
                    )
                    val += 1.0

    index = pd.MultiIndex.from_tuples(
        [r[0] for r in records],
        names=["age", "labor_supply", "partner", "next_partner"],
    )
    return pd.Series([r[1] for r in records], index=index)


def test_array_from_series_fully_qualified() -> None:
    """Fully qualified func/param/regime produces correct 4D shape."""
    model = get_stochastic_model(3)
    series = _build_partner_probs_series(model)
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    result = array_from_series(
        sr=series,
        func=func,
        param_name="probs_array",
        func_name="next_partner",
        user_regimes=model.user_regimes,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        regime_name="working_life",
        array_writer=None,
    )[0]
    assert result.shape == (3, 2, 2, 2)
    # First element: age=40, work, single, single
    assert float(result[0, 0, 0, 0]) == pytest.approx(1.0)


def test_array_from_series_scalar_param() -> None:
    """Scalar parameter (no indexing params) returns 1D array from values."""
    model = get_stochastic_model(3)
    # labor_income(is_working, wage) -- is_working is a function output, not
    # a state or action, so wage has no indexing params.
    series = pd.Series([10.0])
    func = model.user_regimes["working_life"].get_all_functions()["labor_income"]
    assert model.ages is not None
    result = array_from_series(
        sr=series,
        func=func,
        param_name="wage",
        func_name="labor_income",
        user_regimes=model.user_regimes,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        regime_name="working_life",
        array_writer=None,
    )[0]
    np.testing.assert_allclose(result, jnp.array([10.0]))


def test_array_from_series_extra_ages_dropped() -> None:
    """Ages outside the model's AgeGrid are silently dropped."""
    model = get_stochastic_model(3)
    # Model ages: 40, 50, 60. Add data for ages 30 and 70.
    partner_labels = ("single", "partnered")
    work_labels = ("work", "retire")
    all_ages = [30.0, 40.0, 50.0, 60.0, 70.0]

    records = []
    val = 1.0
    for age in all_ages:
        for w_label in work_labels:
            for p_label in partner_labels:
                for np_label in partner_labels:
                    records.append(((age, w_label, p_label, np_label), val))
                    val += 1.0

    index = pd.MultiIndex.from_tuples(
        [r[0] for r in records],
        names=["age", "labor_supply", "partner", "next_partner"],
    )
    series = pd.Series([r[1] for r in records], index=index)
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    result = array_from_series(
        sr=series,
        func=func,
        param_name="probs_array",
        func_name="next_partner",
        user_regimes=model.user_regimes,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        regime_name="working_life",
        array_writer=None,
    )[0]
    assert result.shape == (3, 2, 2, 2)
    # age=30 was idx 0 in input (vals 1-8), age=40 was idx 1 (vals 9-16)
    assert float(result[0, 0, 0, 0]) == pytest.approx(9.0)


def test_array_from_series_missing_required_ages_are_rejected() -> None:
    """Missing required grid ages raise before array construction."""
    model = get_stochastic_model(3)
    # Only provide data for age=40, not 50 or 60
    records = []
    val = 1.0
    for w_label in ("work", "retire"):
        for p_label in ("single", "partnered"):
            for np_label in ("single", "partnered"):
                records.append(((40.0, w_label, p_label, np_label), val))
                val += 1.0

    index = pd.MultiIndex.from_tuples(
        [r[0] for r in records],
        names=["age", "labor_supply", "partner", "next_partner"],
    )
    series = pd.Series([r[1] for r in records], index=index)
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    with pytest.raises(InvalidParamsError, match="missing required"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_partner",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="working_life",
            array_writer=None,
        )[0]


def test_array_from_series_reordered_levels() -> None:
    """MultiIndex with levels in different order still produces correct output."""
    model = get_stochastic_model(3)
    series = _build_partner_probs_series(model)
    # Reorder: next_partner, partner, labor_supply, age
    series = series.reorder_levels(["next_partner", "partner", "labor_supply", "age"])  # ty: ignore[invalid-argument-type]
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    result = array_from_series(
        sr=series,
        func=func,
        param_name="probs_array",
        func_name="next_partner",
        user_regimes=model.user_regimes,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        regime_name="working_life",
        array_writer=None,
    )[0]
    assert result.shape == (3, 2, 2, 2)
    assert float(result[0, 0, 0, 0]) == pytest.approx(1.0)


def test_array_from_series_invalid_label_raises() -> None:
    """Invalid categorical label raises ValueError."""
    model = get_stochastic_model(3)
    index = pd.MultiIndex.from_tuples(
        [(40.0, "work", "INVALID", "single")],
        names=["age", "labor_supply", "partner", "next_partner"],
    )
    series = pd.Series([1.0], index=index)
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    with pytest.raises(ValueError, match="Invalid labels"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_partner",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="working_life",
            array_writer=None,
        )[0]


def test_array_from_series_wrong_level_names_raises() -> None:
    """Level names that don't match expected indexing params raise ValueError."""
    model = get_stochastic_model(3)
    index = pd.MultiIndex.from_tuples(
        [(40.0, "work", "single", "single")],
        names=["age", "labor_supply", "wrong_name", "next_partner"],
    )
    series = pd.Series([1.0], index=index)
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    with pytest.raises(ValueError, match="level names"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_partner",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="working_life",
            array_writer=None,
        )[0]


def test_array_from_series_integer_labels_rejected() -> None:
    """Integer labels on a categorical level raise ValueError."""
    model = get_stochastic_model(3)
    # Use integer labels (0, 1) instead of string category names
    index = pd.MultiIndex.from_tuples(
        [(40.0, 0, "single", "single"), (40.0, 1, "single", "single")],
        names=["age", "labor_supply", "partner", "next_partner"],
    )
    series = pd.Series([0.5, 0.5], index=index)
    func = model.user_regimes["working_life"].get_all_functions()["next_partner"]
    assert model.ages is not None
    with pytest.raises(ValueError, match="non-string labels"):
        array_from_series(
            sr=series,
            func=func,
            param_name="probs_array",
            func_name="next_partner",
            user_regimes=model.user_regimes,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            regime_name="working_life",
            array_writer=None,
        )[0]


def test_convert_series_function_level_series() -> None:
    """Series at function level is converted to 4D transition prob array."""
    model = get_stochastic_model(3)
    series = _build_partner_probs_series(model)
    params = {
        "working_life": {
            "next_partner": {"probs_array": series},
        },
    }
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    assert model.ages is not None
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    arr = cast(
        "Array",
        regime_kernel_params(flat_params=result, regime_name="working_life")[
            "next_partner__probs_array"
        ],
    )
    assert arr.shape == (3, 2, 2, 2)
    assert float(arr[0, 0, 0, 0]) == pytest.approx(1.0)


def test_convert_series_model_level_scalar_passthrough() -> None:
    """Scalar values at model level pass through unchanged."""
    model = get_stochastic_model(3)
    params = {"discount_factor": 0.95}
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    assert model.ages is not None
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    # Model-level param is broadcast to all regimes/functions that need it
    assert result["working_life"]["koopmans_aggregator__discount_factor"] == 0.95
    assert result["retirement"]["koopmans_aggregator__discount_factor"] == 0.95


def test_convert_series_regime_level_series() -> None:
    """Series at regime level is resolved via template and converted."""
    model = get_stochastic_model(3)
    series = _build_partner_probs_series(model)
    params = {
        "working_life": {
            "probs_array": series,
        },
    }
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    assert model.ages is not None
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    arr = cast(
        "Array",
        regime_kernel_params(flat_params=result, regime_name="working_life")[
            "next_partner__probs_array"
        ],
    )
    assert arr.shape == (3, 2, 2, 2)


def test_convert_series_mixed_dict() -> None:
    """Mix of scalars, arrays, and Series in one params dict."""
    model = get_stochastic_model(3)
    series = _build_partner_probs_series(model)
    params = {
        "discount_factor": 0.95,
        "working_life": {
            "utility": {"disutility_of_work": 0.5},
            "next_partner": {"probs_array": series},
            "next_wealth": {"interest_rate": 0.05},
            "labor_income": {"wage": jnp.array([10.0])},
        },
    }
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    assert model.ages is not None
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    assert result["working_life"]["koopmans_aggregator__discount_factor"] == 0.95
    assert result["working_life"]["utility__disutility_of_work"] == 0.5
    probs = cast("Array", result["working_life"]["next_partner__probs_array"])
    assert probs.shape == (3, 2, 2, 2)
    assert result["working_life"]["next_wealth__interest_rate"] == 0.05
    np.testing.assert_allclose(  # ty: ignore[no-matching-overload]
        result["working_life"]["labor_income__wage"], jnp.array([10.0])
    )


def test_convert_series_mapping_leaf() -> None:
    """Series inside a `UserMappingLeaf` is converted in place."""
    from lcm.params import UserMappingLeaf  # noqa: PLC0415

    model = get_stochastic_model(3)
    series = _build_partner_probs_series(model)
    leaf = UserMappingLeaf({"sub_key": series})
    params = {
        "working_life": {
            "next_partner": {"probs_array": leaf},
        },
    }
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    assert model.ages is not None
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    converted_leaf = result["working_life"]["next_partner__probs_array"]
    assert isinstance(converted_leaf, UserMappingLeaf)
    arr = cast("Array", converted_leaf.data["sub_key"])
    assert arr.shape == (3, 2, 2, 2)


def test_convert_series_nested_mapping_leaf() -> None:
    """Series inside nested `UserMappingLeaf` is recursively converted."""
    from lcm.params import UserMappingLeaf  # noqa: PLC0415

    model = get_stochastic_model(3)
    series = _build_partner_probs_series(model)
    inner = UserMappingLeaf({"sub": series})
    outer = UserMappingLeaf({"inner_leaf": inner})
    params = {
        "working_life": {
            "next_partner": {"probs_array": outer},
        },
    }
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    assert model.ages is not None
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    converted = result["working_life"]["next_partner__probs_array"]
    assert isinstance(converted, UserMappingLeaf)
    inner_converted = converted.data["inner_leaf"]
    assert isinstance(inner_converted, UserMappingLeaf)
    assert not isinstance(inner_converted.data["sub"], pd.Series)
    assert cast("Array", inner_converted.data["sub"]).shape == (3, 2, 2, 2)


def test_convert_series_unknown_param_raises() -> None:
    """Unknown param name raises InvalidParamsError."""
    from lcm.exceptions import InvalidParamsError  # noqa: PLC0415

    model = get_stochastic_model(3)
    params = {"nonexistent_param": pd.Series([1.0])}
    with pytest.raises(InvalidParamsError, match="Unknown keys"):
        broadcast_to_template(
            params=params, template=model._params_template, required=False
        )


def test_convert_series_with_derived_categoricals() -> None:
    """Derived variable indexing requires explicit derived_categoricals."""
    # In the stochastic model, next_partner(period, labor_supply, partner, probs_array)
    # uses labor_supply — which is a DiscreteGrid action in working_life.
    # Simulate the case where the converter needs extra categoricals by building
    # a model where a function indexes by a variable not in the model grids.
    # Use the existing stochastic model: next_partner indexes by labor_supply,
    # which IS in the working_life action grids. But for the retirement regime,
    # labor_supply is NOT an action — it's a fixed param. So if we provide
    # probs_array for retirement's next_partner (which also indexes by
    # labor_supply in the source code), we need derived_categoricals to resolve it.
    from tests.test_models.stochastic import LaborSupply  # noqa: PLC0415

    model = get_stochastic_model(3)
    labor_grid = DiscreteGrid(category_class=LaborSupply)

    # Build a Series indexed by age x labor_supply x partner x next_partner
    assert model.ages is not None
    assert model.ages is not None
    ages = model.ages.values
    records = []
    val = 1.0
    for period_idx in range(model.n_periods):
        for w_label in ("work", "retire"):
            for p_label in ("single", "partnered"):
                for np_label in ("single", "partnered"):
                    records.append(
                        (
                            (float(ages[period_idx]), w_label, p_label, np_label),
                            val,
                        )
                    )
                    val += 1.0

    index = pd.MultiIndex.from_tuples(
        [r[0] for r in records],
        names=["age", "labor_supply", "partner", "next_partner"],
    )
    series = pd.Series([r[1] for r in records], index=index)

    # Without derived_categoricals, this should fail (retirement doesn't have
    # labor_supply as an action)
    params = {"retirement": {"next_partner": {"probs_array": series}}}
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    with pytest.raises(ValueError, match="Unrecognised indexing parameter"):
        convert_series_in_params(
            flat_params=internal,
            user_regimes=model.user_regimes,
            laws=model.graph.laws,
            ages=model.ages,
            regime_names_to_ids=model.regime_names_to_ids,
            declared_transitions=model._declared_transitions,
            declared_vocabulary=model._declared_edge_vocabulary,
        )

    # With derived_categoricals on the regime, it succeeds
    updated_regimes = frozendict(
        {
            name: (
                dataclasses.replace(
                    r, derived_categoricals={"labor_supply": labor_grid}
                )
                if name == "retirement"
                else r
            )
            for name, r in model.user_regimes.items()
        }
    )
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=updated_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    arr = cast("Array", result["retirement"]["next_partner__probs_array"])
    assert arr.shape == (3, 2, 2, 2)


def test_convert_series_per_target_transition() -> None:
    """Per-target state transitions should be convertible."""
    from lcm import AgeGrid, StochasticTransition  # noqa: PLC0415
    from lcm.typing import Period  # noqa: PLC0415

    @categorical(ordered=False)
    class _RId:
        working: ScalarInt
        retired: ScalarInt

    def _health_probs(
        *, period: Period, health: DiscreteState, probs_array: FloatND
    ) -> FloatND:
        return probs_array[period, health]

    def _utility(*, health: DiscreteState, wealth: ContinuousState) -> FloatND:
        return wealth + health

    def _next_wealth(wealth: ContinuousState) -> ContinuousState:
        return wealth

    working = UserRegime(
        states={
            "health": DiscreteGrid(category_class=Health),
            "wealth": LinSpacedGrid(start=0, stop=10, n_points=5),
        },
        state_transitions={
            "health": {
                "working": StochasticTransition(func=_health_probs),
                "retired": StochasticTransition(func=_health_probs),
            },
            "wealth": _next_wealth,
        },
        functions={"utility": _utility},
    )
    retired = UserRegime(
        states={
            "health": DiscreteGrid(category_class=Health),
            "wealth": LinSpacedGrid(start=0, stop=10, n_points=5),
        },
        functions={"utility": _utility},
    )
    model = Model(
        regimes={"working": working, "retired": retired},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_RId,
        initial_nodes={0: "working"},
        edges={
            "working": Transition(
                targets={"working": 0, "retired": (0, 1)},
                law=DeterministicTransition(
                    func=lambda age: jnp.where(age >= 1, _RId.retired, _RId.working)
                ),
            )
        },
    )

    index = pd.MultiIndex.from_tuples(
        [
            (0.0, "bad", "bad"),
            (0.0, "bad", "good"),
            (0.0, "good", "bad"),
            (0.0, "good", "good"),
            (1.0, "bad", "bad"),
            (1.0, "bad", "good"),
            (1.0, "good", "bad"),
            (1.0, "good", "good"),
        ],
        names=["age", "health", "next_health"],
    )
    sr = pd.Series([0.9, 0.1, 0.2, 0.8, 0.8, 0.2, 0.3, 0.7], index=index)

    params = {"working": {"working": {"next_health": {"probs_array": sr}}}}
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    assert model.ages is not None
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    arr = cast("Array", result["working"]["working__next_health__probs_array"])
    assert arr.shape == (3, 2, 2)


def test_build_outcome_mapping_qualified_func_name() -> None:
    """`_build_outcome_mapping` should handle qualified names."""
    from _lcm.pandas_utils import _build_outcome_mapping  # noqa: PLC0415

    model = get_stochastic_model(3)
    from _lcm.pandas_utils import _build_discrete_grid_lookup  # noqa: PLC0415

    grids = _build_discrete_grid_lookup(model.user_regimes)
    result = _build_outcome_mapping(
        func_name="next_health__working",
        grids=grids,
        user_regimes=model.user_regimes,
        regime_names_to_ids=model.regime_names_to_ids,
    )
    assert result.size == 2
    assert result.name == "next_health"


def test_convert_series_structured_derived_categoricals() -> None:
    """Regime-level derived_categoricals should allow different grids per regime."""
    from lcm import AgeGrid  # noqa: PLC0415

    @categorical(ordered=False)
    class _RId:
        regime_a: ScalarInt
        regime_b: ScalarInt

    @categorical(ordered=False)
    class _ChoiceA:
        x: ScalarInt
        y: ScalarInt

    @categorical(ordered=False)
    class _ChoiceB:
        x: ScalarInt
        y: ScalarInt
        z: ScalarInt

    # "derived" is a DAG function output used as an index in both regimes,
    # but with different cardinalities (2 vs 3 categories). Since it's a
    # function output (not a state/action), it needs external categoricals.
    def func_a(*, wealth: ContinuousState, derived: FloatND, rates: FloatND) -> FloatND:  # noqa: ARG001
        return rates[derived]

    def func_b(*, wealth: ContinuousState, derived: FloatND, rates: FloatND) -> FloatND:  # noqa: ARG001
        return rates[derived]

    def _derived_a(wealth: ContinuousState) -> FloatND:
        return jnp.where(wealth > 5, 1, 0)

    def _derived_b(wealth: ContinuousState) -> FloatND:
        return jnp.where(wealth > 7, 2, jnp.where(wealth > 3, 1, 0))

    def _next_wealth_sc(wealth: ContinuousState) -> ContinuousState:
        return wealth

    regime_a = UserRegime(
        states={"wealth": LinSpacedGrid(start=0, stop=10, n_points=5)},
        state_transitions={"wealth": _next_wealth_sc},
        functions={"utility": func_a, "derived": _derived_a},
        derived_categoricals={"derived": DiscreteGrid(category_class=_ChoiceA)},
    )
    regime_b = UserRegime(
        states={"wealth": LinSpacedGrid(start=0, stop=10, n_points=5)},
        functions={"utility": func_b, "derived": _derived_b},
        derived_categoricals={"derived": DiscreteGrid(category_class=_ChoiceB)},
    )
    model = Model(
        regimes={"regime_a": regime_a, "regime_b": regime_b},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_RId,
        initial_nodes={0: "regime_a"},
        edges={"regime_a": {"regime_b": 0}},
    )

    # "derived" has 2 outcomes in regime_a (_ChoiceA: x,y) and 3 in
    # regime_b (_ChoiceB: x,y,z). Each regime declares its own grid.
    sr_a = pd.Series([1.0, 2.0], index=pd.Index(["x", "y"], name="derived"))
    sr_b = pd.Series([1.0, 2.0, 3.0], index=pd.Index(["x", "y", "z"], name="derived"))

    params = {
        "regime_a": {"utility": {"rates": sr_a}},
        "regime_b": {"utility": {"rates": sr_b}},
    }
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    assert model.ages is not None
    result_both = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    assert cast("Array", result_both["regime_a"]["utility__rates"]).shape == (2,)
    assert cast("Array", result_both["regime_b"]["utility__rates"]).shape == (3,)


def _keep_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _wealth_utility(wealth: ContinuousState) -> FloatND:
    return wealth


def _wealth_plus_health_utility(
    *, health: DiscreteState, wealth: ContinuousState
) -> FloatND:
    return wealth + health


def test_convert_series_runtime_grid_param() -> None:
    """Runtime grid points should be convertible or give a clear error."""
    from lcm import AgeGrid, IrregSpacedGrid  # noqa: PLC0415

    @categorical(ordered=False)
    class _RId:
        alive: ScalarInt
        dead: ScalarInt

    alive = UserRegime(
        states={"wealth": IrregSpacedGrid(n_points=4)},
        state_transitions={"wealth": _keep_wealth},
        functions={"utility": _wealth_utility},
    )
    dead = UserRegime(
        states={"wealth": IrregSpacedGrid(n_points=4)},
        functions={"utility": _wealth_utility},
    )
    model = Model(
        regimes={"alive": alive, "dead": dead},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_RId,
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
    )

    sr = pd.Series([1.0, 2.0, 5.0, 10.0])
    params = {"alive": {"wealth": {"points": sr}}}
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    assert model.ages is not None
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    np.testing.assert_allclose(result["alive"]["wealth__points"], sr.to_numpy())  # ty: ignore[no-matching-overload]


def test_convert_series_sequence_leaf_traversal() -> None:
    """Series inside a `UserSequenceLeaf` should be converted to JAX arrays."""
    from _lcm.params.sequence_leaf import UserSequenceLeaf  # noqa: PLC0415

    model = get_stochastic_model(3)
    sr = pd.Series([10.0])
    leaf = UserSequenceLeaf((sr, 42))
    params = {"working_life": {"labor_income": {"wage": leaf}}}
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    assert model.ages is not None
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )
    converted = result["working_life"]["labor_income__wage"]
    assert isinstance(converted, UserSequenceLeaf)
    assert not isinstance(converted.data[0], pd.Series)
    np.testing.assert_allclose(converted.data[0], jnp.array([10.0]))  # ty: ignore[no-matching-overload]


def test_resolve_categoricals_conflict_raises() -> None:
    """Derived categoricals that conflict with model grids raise ValueError."""
    from _lcm.pandas_utils import _resolve_categoricals  # noqa: PLC0415

    model = get_stochastic_model(3)

    @categorical(ordered=False)
    class WrongPartner:
        x: ScalarInt
        y: ScalarInt

    conflicting_regime = dataclasses.replace(
        model.user_regimes["working_life"],
        derived_categoricals={"partner": DiscreteGrid(category_class=WrongPartner)},
    )
    with pytest.raises(ValueError, match="conflicts with model grid"):
        _resolve_categoricals(
            user_regimes=frozendict({"working_life": conflicting_regime}),
            regime_name="working_life",
        )


def test_convert_series_cross_grid_transition() -> None:
    """Outcome axis must use the TARGET regime's grid, not the source's.

    When a per-target StochasticTransition crosses grid sizes (e.g. 3-state
    source → 2-state target), the converted array's last dimension must
    match the target's grid size (2), not the source's (3).
    """
    from lcm import StochasticTransition  # noqa: PLC0415
    from lcm.typing import Period  # noqa: PLC0415

    @categorical(ordered=True)
    class _HealthPre:
        disabled: ScalarInt
        bad: ScalarInt
        good: ScalarInt

    @categorical(ordered=True)
    class _HealthPost:
        bad: ScalarInt
        good: ScalarInt

    @categorical(ordered=False)
    class _RId:
        pre65: ScalarInt
        post65: ScalarInt

    def _health_probs_same(
        *, period: Period, health: DiscreteState, health_trans_probs: FloatND
    ) -> FloatND:
        return health_trans_probs[period, health]

    def _health_probs_cross(
        *, period: Period, health: DiscreteState, health_trans_probs_cross: FloatND
    ) -> FloatND:
        return health_trans_probs_cross[period, health]

    pre65 = UserRegime(
        states={
            "health": DiscreteGrid(category_class=_HealthPre),
            "wealth": LinSpacedGrid(start=0, stop=10, n_points=5),
        },
        state_transitions={
            "health": {
                "pre65": StochasticTransition(func=_health_probs_same),
                "post65": StochasticTransition(func=_health_probs_cross),
            },
            "wealth": _keep_wealth,
        },
        functions={"utility": _wealth_plus_health_utility},
    )
    post65 = UserRegime(
        states={
            "health": DiscreteGrid(category_class=_HealthPost),
            "wealth": LinSpacedGrid(start=0, stop=10, n_points=5),
        },
        functions={"utility": _wealth_plus_health_utility},
    )
    model = Model(
        regimes={"pre65": pre65, "post65": post65},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_RId,
        initial_nodes={0: "pre65"},
        edges={"pre65": {"post65": 0}},
    )

    # Cross-grid transition probs: 3 source states → 2 target states
    index_cross = pd.MultiIndex.from_tuples(
        [
            (0.0, "disabled", "bad"),
            (0.0, "disabled", "good"),
            (0.0, "bad", "bad"),
            (0.0, "bad", "good"),
            (0.0, "good", "bad"),
            (0.0, "good", "good"),
        ],
        names=["age", "health", "next_health"],
    )
    sr_cross = pd.Series([0.65, 0.35, 0.81, 0.19, 0.06, 0.94], index=index_cross)

    params = {
        "pre65": {
            "post65": {"next_health": {"health_trans_probs_cross": sr_cross}},
        },
    }
    internal = broadcast_to_template(
        params=params, template=model._params_template, required=False
    )
    assert model.ages is not None
    result = convert_series_in_params(
        flat_params=internal,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        ages=model.ages,
        regime_names_to_ids=model.regime_names_to_ids,
        declared_transitions=model._declared_transitions,
        declared_vocabulary=model._declared_edge_vocabulary,
    )

    arr = cast(
        "Array", result["pre65"]["post65__next_health__health_trans_probs_cross"]
    )
    # Shape: (n_ages=2, n_source_health=3, n_target_health=2)
    # The final period is unread by this transition and needs no observation.
    assert arr.shape == (2, 3, 2)


def test_resolve_categoricals_includes_derived_when_no_regime_name() -> None:
    """derived_categoricals are included even when regime_name is None."""
    from _lcm.pandas_utils import _resolve_categoricals  # noqa: PLC0415

    model = get_stochastic_model(3)

    @categorical(ordered=False)
    class ExtraVar:
        a: ScalarInt
        b: ScalarInt

    updated_regimes = frozendict(
        {
            name: dataclasses.replace(
                r, derived_categoricals={"extra": DiscreteGrid(category_class=ExtraVar)}
            )
            for name, r in model.user_regimes.items()
        }
    )
    grids = _resolve_categoricals(
        user_regimes=updated_regimes,
        regime_name=None,
    )
    assert "extra" in grids


def _impute_occupation() -> DiscreteState:
    return jnp.int32(0)


def _evolve_occupation(occupation: DiscreteState) -> ScalarInt:
    return occupation


def _occupation_pair_regime() -> UserRegime:
    return UserRegime(
        states={
            "wealth": LinSpacedGrid(start=0, stop=100, n_points=10),
            "occupation": Phased(
                solve=_impute_occupation,
                simulate=DiscreteGrid(category_class=Occupation),
            ),
        },
        state_transitions={
            "wealth": _keep_wealth,
            "occupation": _evolve_occupation,
        },
        functions={"utility": _wealth_utility},
    )


def test_build_discrete_grid_lookup_unwraps_carried_state() -> None:
    """A carried state's discrete grid appears in the lookup.

    The carried value is a categorical state in simulation output, so its
    label/code mapping must be discoverable like any other discrete grid.
    """
    lookup = _build_discrete_grid_lookup(frozendict({"a": _occupation_pair_regime()}))
    assert "occupation" in lookup
    assert lookup["occupation"].categories == ("blue_collar", "white_collar")


def test_initial_conditions_map_discrete_pair_labels_to_codes() -> None:
    """String labels seed a discrete carried state as integer codes."""
    df = pd.DataFrame(
        {
            "regime_name": ["a", "a"],
            "wealth": [10.0, 50.0],
            "occupation": ["white_collar", "blue_collar"],
            "age": [25.0, 25.0],
        }
    )
    conditions = initial_conditions_from_dataframe(
        df=df,
        user_regimes=frozendict({"a": _occupation_pair_regime()}),
        regime_names_to_ids=frozendict({"a": jnp.int32(0)}),
    )
    assert jnp.array_equal(
        conditions["occupation"],
        jnp.array([Occupation.white_collar, Occupation.blue_collar]),
    )


# JointTransition parameter roles use one extra qname level for support and
# probabilities; output parameters retain the ordinary target-local next_* path.
def _series_joint_support(
    *, support_shift: FloatND, period: ScalarInt
) -> frozendict[str, FloatND]:
    shift = support_shift[period]
    return frozendict({"wealth": jnp.asarray([shift, shift + 1.0])})


def _series_joint_probabilities(
    *, probability_by_period: FloatND, period: ScalarInt
) -> FloatND:
    probability = probability_by_period[period]
    return jnp.asarray([probability, 1.0 - probability])


def _series_joint_next_wealth(
    *,
    match: frozendict[str, FloatND],
    output_shift: FloatND,
    scalar_offset: ScalarFloat,
    period: ScalarInt,
) -> FloatND:
    return match["wealth"] + output_shift[period] + scalar_offset


def test_convert_series_resolves_joint_support_probability_and_output_roles() -> None:
    """Nested joint qnames resolve to the callable that declares each Series param."""
    source = UserRegime(
        functions={"utility": lambda: jnp.asarray(0.0)},
        joint_transitions={
            "target": {
                "match": JointTransition(
                    support_size=2,
                    support=_series_joint_support,
                    probabilities=_series_joint_probabilities,
                    outputs={"wealth": _series_joint_next_wealth},
                )
            }
        },
    )
    target = UserRegime(
        states={"wealth": LinSpacedGrid(start=0.0, stop=10.0, n_points=11)},
        functions={"utility": _wealth_utility},
    )
    ages = AgeGrid(start=20, inclusive_stop=21, step="Y")
    age_index = pd.Index([20.0, 21.0], name="age")
    flat_params = frozendict(
        {
            "source": frozendict(
                {
                    "target__match__support__support_shift": pd.Series(
                        [1.0, 2.0], index=age_index
                    ),
                    "target__match__probabilities__probability_by_period": pd.Series(
                        [0.25, 0.75], index=age_index
                    ),
                    "target__next_wealth__output_shift": pd.Series(
                        [3.0, 4.0], index=age_index
                    ),
                    # Keep this scalar joint output beside the Series leaves.
                    # It does not name a target-regime function.
                    "target__next_wealth__scalar_offset": 0.5,
                }
            )
        }
    )

    converted = convert_series_in_params(
        flat_params=flat_params,
        ages=ages,
        user_regimes=frozendict({"source": source, "target": target}),
        laws=frozendict({"source": _NON_TERMINAL_LAW}),
        regime_names_to_ids=frozendict(
            {"source": jnp.int32(0), "target": jnp.int32(1)}
        ),
        declared_transitions=frozendict({}),
        declared_vocabulary=create_edge_vocabulary(
            user_regimes=frozendict({"source": source, "target": target})
        ),
    )["source"]

    np.testing.assert_allclose(
        np.asarray(converted["target__match__support__support_shift"]), [1.0, 2.0]
    )
    np.testing.assert_allclose(
        np.asarray(converted["target__match__probabilities__probability_by_period"]),
        [0.25, 0.75],
    )
    np.testing.assert_allclose(
        np.asarray(converted["target__next_wealth__output_shift"]), [3.0, 4.0]
    )
    assert converted["target__next_wealth__scalar_offset"] == 0.5


def _series_joint_next_health(
    *,
    health: ScalarInt,
    match: FloatND,
    transition_matrix: FloatND,
) -> ScalarInt:
    """Read a source row; the Series' next_health level supplies its outcome axis."""
    return jnp.argmax(transition_matrix[health]) + jnp.asarray(0 * match, jnp.int32)


def test_joint_output_series_uses_the_explicit_target_for_its_outcome_axis() -> None:
    """A target-only categorical output resolves its Series axis on that target."""
    source = UserRegime(
        states={"health": DiscreteGrid(category_class=Health)},
        functions={"utility": lambda health: jnp.asarray(health, dtype=float)},
        joint_transitions={
            "target": {
                "match": JointTransition(
                    support_size=1,
                    support=jnp.asarray([0], dtype=jnp.int32),
                    probabilities=lambda: jnp.asarray([1.0]),
                    outputs={"health": _series_joint_next_health},
                )
            }
        },
    )
    target = UserRegime(
        states={"health": DiscreteGrid(category_class=Health)},
        functions={"utility": lambda health: jnp.asarray(health, dtype=float)},
    )
    index = pd.MultiIndex.from_tuples(
        [
            ("bad", "bad"),
            ("bad", "good"),
            ("good", "bad"),
            ("good", "good"),
        ],
        names=["health", "next_health"],
    )
    series = pd.Series([0.9, 0.1, 0.2, 0.8], index=index)

    converted = convert_series_in_params(
        flat_params=frozendict(
            {"source": frozendict({"target__next_health__transition_matrix": series})}
        ),
        ages=AgeGrid(start=20, inclusive_stop=21, step="Y"),
        user_regimes=frozendict({"source": source, "target": target}),
        laws=frozendict({"source": _NON_TERMINAL_LAW}),
        regime_names_to_ids=frozendict(
            {"source": jnp.int32(0), "target": jnp.int32(1)}
        ),
        declared_transitions=frozendict({}),
        declared_vocabulary=create_edge_vocabulary(
            user_regimes=frozendict({"source": source, "target": target})
        ),
    )["source"]["target__next_health__transition_matrix"]

    np.testing.assert_allclose(np.asarray(converted), [[0.9, 0.1], [0.2, 0.8]])


def test_schedule_without_a_callable_law_cannot_consume_a_parameter() -> None:
    """A parameter aimed at a schedule whose laws are all regime names raises a
    parameter error naming the parameter."""
    with pytest.raises(InvalidParamsError, match=r"'rate'.*no callable law"):
        _scheduled_consumer(func=ByAge(cases={61: "a"}), param_name="rate")


def _no_utility() -> FloatND:
    return jnp.asarray(0.0)


@pytest.mark.parametrize("names", [("a", "b", "c"), ("c", "b", "a")])
def test_build_discrete_grid_lookup_names_every_regime_of_a_conflict(
    names: tuple[str, str, str],
) -> None:
    """A conflict names every regime by its categories, whatever the regime order."""

    @categorical(ordered=False)
    class HealthAlt:
        sick: ScalarInt
        healthy: ScalarInt

    category_class = {"a": Health, "b": HealthAlt, "c": Health}
    regimes = frozendict(
        {
            name: UserRegime(
                states={"health": DiscreteGrid(category_class=category_class[name])},
                functions={"utility": _no_utility},
            )
            for name in names
        }
    )
    with pytest.raises(ValueError, match="Inconsistent DiscreteGrid") as error:
        _build_discrete_grid_lookup(regimes)

    assert "regime 'a' and regime 'c'" in str(error.value)
