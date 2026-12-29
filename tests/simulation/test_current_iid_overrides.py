"""Public tagged current innovations preserve original rows and producing laws."""

import re
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from _lcm.simulation.current_iid_overrides import split_current_iid_inputs
from _lcm.simulation.entry_inputs import capture_simulation_entry_inputs
from lcm import (
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    LinSpacedGrid,
    Model,
    PeriodRange,
    Periods,
    Regime,
    SimulationResult,
    categorical,
)
from lcm.exceptions import (
    ExecutionPlanningError,
    InvalidInitialConditionsError,
    InvalidSimulationInputError,
    ShockDeclarationError,
)
from lcm.shocks import (
    BaseInnovations,
    Discrete,
    MonteCarlo,
    Normal,
    PhysicalValues,
    ShockGroup,
    Uniform,
)
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    FloatND,
    IntND,
    ScalarInt,
)
from tests.test_shock_overrides import _keys, _plan


@categorical(ordered=False)
class _Regimes:
    first: ScalarInt
    middle: ScalarInt
    last: ScalarInt


@categorical(ordered=False)
class _Actions:
    off: ScalarInt
    on: ScalarInt


def _utility(*, eps: FloatND, action: DiscreteAction) -> FloatND:
    return eps * (2 * action - 1)


def _model(*, budgeted: bool = False, group: ShockGroup | None = None) -> Model:
    return Model(
        regimes={
            name: Regime(
                functions={"utility": _utility},
                actions={"action": DiscreteGrid(category_class=_Actions)},
                shocks=("risk",),
            )
            for name in ("first", "middle", "last")
        },
        shocks={
            "risk": group
            or ShockGroup(
                shocks={"eps": Normal(mu=1, sigma=None)},
                nodes=MonteCarlo(2, seed=7),
            )
        },
        n_periods=3,
        initial_nodes=InitialNodes(by_period={0: "first", 1: "middle", 2: "last"}),
        edges={
            "first": {"middle": Periods(values=(0,))},
            "middle": {"last": Periods(values=(1,))},
        },
        regime_id_class=_Regimes,
        execution_config=ExecutionConfig(
            axis_widths={"agent": 2},
            device_memory_bytes=2**27 if budgeted else None,
        ),
    )


@pytest.mark.parametrize("base", [False, True])
@pytest.mark.parametrize("budgeted", [False, True])
@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
def test_public_path_tag_binds_the_current_law(*, base: bool, budgeted: bool) -> None:
    """A base path changes with parameters; a physical path retains its bits."""
    model = _model(budgeted=budgeted)
    values = np.asarray([[2, 3, 4], [-2, -3, -4]], dtype=jnp.asarray(0.0).dtype)
    for scale in (1.0, 3.0):
        frame = model.simulate(
            params={"discount_factor": 0.5, "risk": {"eps__sigma": scale}},
            initial_conditions={
                "period": np.zeros(2, dtype=np.int32),
                "regime_id": np.zeros(2, dtype=np.int32),
            },
            shock_paths={
                "eps": BaseInnovations(values=values)
                if base
                else PhysicalValues(values=values)
            },
            seed=91,
            log_level="off",
            runtime_checks=False,
        ).to_dataframe(use_categorical_codes=True)
        expected = 1 + scale * values if base else values
        for period in range(3):
            np.testing.assert_array_equal(
                frame.query("period == @period")["eps"], expected[:, period]
            )
            np.testing.assert_array_equal(
                frame.query("period == @period")["action"], expected[:, period] > 0
            )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_public_entry_is_dated_and_path_tag_takes_precedence() -> None:
    """Only actual entry cells consume entry inputs, in original caller order."""
    model = _model()
    values = np.asarray([5, 7, 9], dtype=jnp.asarray(0.0).dtype)
    initial = {
        "period": np.asarray([2, 0, 1], dtype=np.int32),
        "regime_id": np.asarray([2, 0, 1], dtype=np.int32),
        "eps": PhysicalValues(values=values),
    }
    frame = model.simulate(
        params={"discount_factor": 0.5, "risk": {"eps__sigma": 2.0}},
        initial_conditions=initial,
        seed=91,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe()
    for row, period in enumerate(initial["period"]):
        # Result rows preserve caller agent identity despite late entry/chunks.
        selected = frame.loc[(frame["agent_id"] == row) & (frame["period"] == period)]
        np.testing.assert_array_equal(selected["eps"], values[row])
    baseline = model.simulate(
        params={"discount_factor": 0.5, "risk": {"eps__sigma": 2.0}},
        initial_conditions={
            name: value for name, value in initial.items() if name != "eps"
        },
        seed=91,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe()
    for row, entry in enumerate(initial["period"]):
        np.testing.assert_array_equal(
            frame.loc[(frame["agent_id"] == row) & (frame["period"] > entry), "eps"],
            baseline.loc[
                (baseline["agent_id"] == row) & (baseline["period"] > entry), "eps"
            ],
        )
    overridden = model.simulate(
        params={"discount_factor": 0.5, "risk": {"eps__sigma": 2.0}},
        initial_conditions=initial,
        shock_paths={"eps": BaseInnovations(values=np.ones(3, dtype=values.dtype))},
        seed=91,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe()
    np.testing.assert_array_equal(overridden["eps"], 3.0)


@pytest.mark.parametrize("budgeted", [False, True])
@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_seeded_partial_correlated_base_entry_matches_a_path_at_entry(
    *, budgeted: bool
) -> None:
    """A seed completes a correlated base frame around the supplied entry column."""
    model = _model(
        budgeted=budgeted,
        group=ShockGroup(
            # `eps` leads: a base innovation equals the realised value only for the
            # first shock of a correlated group.
            shocks={"nu": Normal(mu=0, sigma=1), "eps": Normal(mu=0, sigma=1)},
            order=("eps", "nu"),
            nodes=MonteCarlo(2, seed=7),
            correlation=((1.0, 0.5), (0.5, 1.0)),
        ),
    )
    initial = {
        "period": np.zeros(2, dtype=np.int32),
        "regime_id": np.zeros(2, dtype=np.int32),
    }
    values = np.asarray([0.25, -0.75], dtype=jnp.asarray(0.0).dtype)
    params = {"discount_factor": 0.5}
    entry = model.simulate(
        params=params,
        initial_conditions={**initial, "eps": BaseInnovations(values=values)},
        seed=3,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)
    path = model.simulate(
        params=params,
        initial_conditions=initial,
        shock_paths={
            "eps": BaseInnovations(values=np.repeat(values[:, None], 3, axis=1))
        },
        seed=3,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)
    assert_frame_equal(
        entry.loc[entry["period"] == 0].reset_index(drop=True),
        path.loc[path["period"] == 0].reset_index(drop=True),
        check_exact=True,
    )
    np.testing.assert_array_equal(entry.loc[entry["period"] == 0, "eps"], values)


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_untagged_current_iid_path_has_a_migration_error() -> None:
    with pytest.raises(
        InvalidSimulationInputError, match=r"BaseInnovations|PhysicalValues"
    ):
        _model().simulate(
            params={"discount_factor": 0.5, "risk": {"eps__sigma": 1.0}},
            initial_conditions={
                "period": np.zeros(1, dtype=np.int32),
                "regime_id": np.zeros(1, dtype=np.int32),
            },
            shock_paths={"eps": np.ones(3, dtype=jnp.asarray(0.0).dtype)},
            log_level="off",
            runtime_checks=False,
        )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_wrapped_original_buffer_is_charged_before_conversion() -> None:
    """A wrapper cannot hide its existing device allocation from entry admission."""
    original = jnp.ones(8)
    with pytest.raises(ExecutionPlanningError):
        capture_simulation_entry_inputs(
            execution=replace(_model()._execution, device_memory_bytes=1),
            params={},
            initial_conditions={"eps": BaseInnovations(values=original)},
            solution=None,
        )


@pytest.mark.parametrize("tiny", [False, True])
@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
def test_inactive_observation_preserves_joint_draw_and_derivative(
    *, tiny: bool
) -> None:
    """Unread partial correlated observations cannot condition a joint frame."""
    group = ShockGroup(
        shocks={"x": Normal(mu=0, sigma=None), "y": Normal(mu=0, sigma=1)},
        order=("y", "x"),
        nodes=MonteCarlo(2, seed=1),
        correlation=((1.0, 0.5), (0.5, 1.0)),
    )
    plan, keys = _plan(group=group), _keys(group=group)

    def draw(*, scale: FloatND, supplied: bool) -> FloatND:
        frame = plan.realise(
            keys=frozendict(keys),
            group_params=frozendict({"risk": frozendict({"x__sigma": scale})}),
            arguments=frozendict({"period": jnp.int32(0), "age": jnp.int32(0)}),
            overrides=frozendict(
                {"x": PhysicalValues(values=jnp.asarray(jnp.nan))} if supplied else {}
            ),
            override_active=frozendict({"x": jnp.asarray(a=False)} if supplied else {}),
        )
        return jnp.where(
            frame.valid, frame.physical["x"] + frame.physical["y"], jnp.nan
        )

    dtype = np.dtype(jnp.asarray(0.0).dtype)
    scale_value = 0.5 * np.sqrt(np.finfo(dtype).tiny) if tiny else 2.0
    expected = jax.jit(
        jax.value_and_grad(lambda scale: draw(scale=scale, supplied=False))
    )(jnp.asarray(scale_value))
    actual = jax.jit(
        jax.value_and_grad(lambda scale: draw(scale=scale, supplied=True))
    )(jnp.asarray(scale_value))
    assert np.all(np.isfinite(np.asarray(expected))), (
        "ordinary forward value/gradient must be finite"
    )
    np.testing.assert_array_equal(actual, expected)
    invalid = plan.realise(
        keys=frozendict(keys),
        group_params=frozendict({"risk": frozendict({"x__sigma": 2.0})}),
        arguments=frozendict({"period": jnp.int32(0), "age": jnp.int32(0)}),
        overrides=frozendict({"x": PhysicalValues(values=jnp.asarray(1.0))}),
        override_active=frozendict({"x": jnp.asarray(a=True)}),
    )
    assert not bool(invalid.valid)


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
def test_agent_vmap_keeps_inactive_inverse_arithmetic_and_gradients_safe(
    *, uniform: bool, mixed: bool
) -> None:
    """An agent mask protects unread tiny scales even after vmap batching."""
    group = ShockGroup(
        shocks={
            "x": Uniform(start=0, stop=None) if uniform else Normal(mu=0, sigma=None)
        },
        nodes=MonteCarlo(2, seed=1),
    )
    plan, keys = _plan(group=group), _keys(group=group)
    parameter = "x__stop" if uniform else "x__sigma"
    dtype = np.dtype(jnp.asarray(0.0).dtype)
    tiny = 0.5 * np.sqrt(np.finfo(dtype).tiny)
    active = jnp.asarray([False, mixed])
    scales = jnp.where(active, 2.0, tiny)
    supplied = jnp.where(active, 0.0, jnp.nan)

    # keyword-only-exempt: library-callback=jax.value_and_grad
    def draw(scale: FloatND, enabled: BoolND, value: FloatND) -> FloatND:
        frame = plan.realise(
            keys=frozendict(keys),
            group_params=frozendict({"risk": frozendict({parameter: scale})}),
            arguments=frozendict({"period": jnp.int32(0), "age": jnp.int32(0)}),
            overrides=frozendict({"x": PhysicalValues(values=value)}),
            override_active=frozendict({"x": enabled}),
        )
        return jnp.where(frame.valid, frame.physical["x"], jnp.nan)

    def ordinary(scale: FloatND) -> FloatND:
        frame = plan.realise(
            keys=frozendict(keys),
            group_params=frozendict({"risk": frozendict({parameter: scale})}),
            arguments=frozendict({"period": jnp.int32(0), "age": jnp.int32(0)}),
        )
        return jnp.where(frame.valid, frame.physical["x"], jnp.nan)

    expected = jax.jit(jax.vmap(jax.value_and_grad(ordinary)))(scales)
    expected = tuple(jnp.where(active, 0.0, leaf) for leaf in expected)
    actual = jax.jit(jax.vmap(jax.value_and_grad(draw)))(scales, active, supplied)
    assert np.all(np.isfinite(np.asarray(expected)))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_superseded_physical_cell_does_not_undo_an_active_correlated_base() -> None:
    group = ShockGroup(
        shocks={"x": Normal(mu=0, sigma=1), "y": Normal(mu=0, sigma=1)},
        order=("y", "x"),
        nodes=MonteCarlo(2, seed=1),
        correlation=((1.0, 0.5), (0.5, 1.0)),
    )
    plan = _plan(group=group)
    keys = _keys(group=group)
    base = BaseInnovations(values=jnp.asarray(2.0))
    expected = plan.realise(
        keys=frozendict(keys),
        group_params=frozendict({}),
        arguments=frozendict({"period": jnp.int32(0), "age": jnp.int32(0)}),
        overrides=frozendict({"x": base}),
    )
    actual = plan.realise(
        keys=frozendict(keys),
        group_params=frozendict({}),
        arguments=frozendict({"period": jnp.int32(0), "age": jnp.int32(0)}),
        overrides=frozendict(
            {"x": base, "y": PhysicalValues(values=jnp.asarray(jnp.nan))}
        ),
        override_active=frozendict(
            {"x": jnp.asarray(a=True), "y": jnp.asarray(a=False)}
        ),
    )
    assert bool(actual.valid)
    np.testing.assert_array_equal(actual.physical["y"], expected.physical["y"])


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_tagged_inputs_refuse_narrowing_before_public_consumption() -> None:
    with pytest.raises(ShockDeclarationError, match="narrow"):
        PhysicalValues(values=np.ones(3, dtype=np.int64))


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("masked", [False, True])
def test_physical_dtype_precedes_inactive_sanitization(*, masked: bool) -> None:
    group = ShockGroup(shocks={"x": Normal(mu=0, sigma=1)}, nodes=MonteCarlo(2, seed=7))
    dtype = np.float32 if jax.config.jax_enable_x64 else np.float16
    with pytest.raises(ShockDeclarationError, match="producing law's dtype"):
        _plan(group=group).realise(
            keys=frozendict(_keys(group=group)),
            group_params=frozendict({}),
            arguments=frozendict({"period": jnp.int32(0), "age": jnp.int32(0)}),
            overrides=frozendict(
                {"x": PhysicalValues(values=np.asarray(0.5, dtype=dtype))}
            ),
            override_active=frozendict({"x": jnp.asarray(a=False)} if masked else {}),
        )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_public_partial_correlated_frame_has_an_explicit_refusal() -> None:
    group = ShockGroup(
        shocks={"eps": Normal(mu=0, sigma=1), "other": Normal(mu=0, sigma=1)},
        order=("other", "eps"),
        correlation=((1.0, 0.5), (0.5, 1.0)),
        nodes=MonteCarlo(2, seed=7),
    )
    with pytest.raises(ShockDeclarationError, match="complete physical frame"):
        _model(group=group).simulate(
            params={"discount_factor": 0.5},
            initial_conditions={
                "period": np.zeros(1, dtype=np.int32),
                "regime_id": np.zeros(1, dtype=np.int32),
            },
            shock_paths={
                "eps": PhysicalValues(values=np.ones(3, dtype=jnp.asarray(0.0).dtype))
            },
            log_level="off",
            runtime_checks=False,
        )


def _simulate_correlated_paths(
    *, paths: dict[str, BaseInnovations | PhysicalValues], runtime_checks: bool
) -> pd.DataFrame:
    group = ShockGroup(
        shocks={"eps": Normal(mu=0, sigma=1), "other": Normal(mu=0, sigma=1)},
        order=("other", "eps"),
        correlation=((1.0, 0.5), (0.5, 1.0)),
        nodes=MonteCarlo(2, seed=7),
    )
    return (
        _model(group=group)
        .simulate(
            params={"discount_factor": 0.5},
            initial_conditions={
                "period": np.zeros(2, dtype=np.int32),
                "regime_id": np.zeros(2, dtype=np.int32),
            },
            shock_paths=paths,
            seed=3,
            log_level="off",
            runtime_checks=runtime_checks,
        )
        .to_dataframe(use_categorical_codes=True)
    )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("runtime_checks", [False, True])
def test_public_mixed_correlated_frame_has_an_explicit_refusal(
    *, runtime_checks: bool
) -> None:
    """A physical cell beside a base cell of one correlated group is refused."""
    dtype = jnp.asarray(0.0).dtype
    with pytest.raises(ShockDeclarationError, match="complete physical frame"):
        _simulate_correlated_paths(
            paths={
                "eps": PhysicalValues(values=np.ones(3, dtype=dtype)),
                "other": BaseInnovations(values=np.zeros(3, dtype=dtype)),
            },
            runtime_checks=runtime_checks,
        )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("runtime_checks", [False, True])
def test_public_complete_correlated_frame_keeps_supplied_bits(
    *, runtime_checks: bool
) -> None:
    """A complete correlated physical frame is admitted and replayed exactly."""
    eps = np.asarray([[0.5, -1.0, 2.0], [-0.25, 1.5, -2.0]])
    eps = eps.astype(jnp.asarray(0.0).dtype)
    frame = _simulate_correlated_paths(
        paths={
            "eps": PhysicalValues(values=eps),
            "other": PhysicalValues(values=-eps),
        },
        runtime_checks=runtime_checks,
    )
    for period in range(3):
        rows = frame.query("period == @period").sort_values("agent_id")
        np.testing.assert_array_equal(rows["eps"], eps[:, period])
        np.testing.assert_array_equal(rows["action"], eps[:, period] > 0)


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("shape", [(), (4, 3), (2,)])
def test_public_path_shape_and_coverage_are_explicit(shape: tuple[int, ...]) -> None:
    with pytest.raises(InvalidSimulationInputError, match=r"shape|cover"):
        _model().simulate(
            params={"discount_factor": 0.5, "risk": {"eps__sigma": 1.0}},
            initial_conditions={
                "period": np.zeros(1, dtype=np.int32),
                "regime_id": np.zeros(1, dtype=np.int32),
            },
            shock_paths={
                "eps": BaseInnovations(
                    values=np.ones(shape, dtype=jnp.asarray(0.0).dtype)
                )
            },
            log_level="off",
            runtime_checks=False,
        )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_unknown_tagged_name_is_not_ignored() -> None:
    with pytest.raises(InvalidSimulationInputError, match="not a named current-IID"):
        _model().simulate(
            params={"discount_factor": 0.5, "risk": {"eps__sigma": 1.0}},
            initial_conditions={
                "period": np.zeros(1, dtype=np.int32),
                "regime_id": np.zeros(1, dtype=np.int32),
            },
            shock_paths={
                "unknown": BaseInnovations(
                    values=np.ones(3, dtype=jnp.asarray(0.0).dtype)
                )
            },
            log_level="off",
            runtime_checks=False,
        )


@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
def test_budgeted_call_cache_retains_tag_schema_without_freezing_values() -> None:
    model = _model(budgeted=True)
    dtype = jnp.asarray(0.0).dtype
    for record, supplied, expected in (
        (PhysicalValues, 1.0, 1.0),
        (BaseInnovations, 1.0, 3.0),
        (BaseInnovations, 2.0, 5.0),
        (PhysicalValues, 2.0, 2.0),
    ):
        frame = model.simulate(
            params={"discount_factor": 0.5, "risk": {"eps__sigma": 2.0}},
            initial_conditions={
                "period": np.zeros(1, dtype=np.int32),
                "regime_id": np.zeros(1, dtype=np.int32),
            },
            shock_paths={"eps": record(values=np.full(3, supplied, dtype=dtype))},
            seed=91,
            log_level="off",
            runtime_checks=False,
        ).to_dataframe()
        np.testing.assert_array_equal(frame["eps"], expected)


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_unread_path_prefix_does_not_consume_invalid_values() -> None:
    dtype = jnp.asarray(0.0).dtype
    paths = np.asarray([[np.nan, np.nan, 5], [1, 2, 3], [np.nan, 4, 6]], dtype=dtype)
    frame = (
        _model()
        .simulate(
            params={"discount_factor": 0.5, "risk": {"eps__sigma": 2.0}},
            initial_conditions={
                "period": np.asarray([2, 0, 1], dtype=np.int32),
                "regime_id": np.asarray([2, 0, 1], dtype=np.int32),
            },
            shock_paths={"eps": PhysicalValues(values=paths)},
            seed=91,
            log_level="off",
            runtime_checks=False,
        )
        .to_dataframe()
    )
    np.testing.assert_array_equal(
        frame["eps"],
        paths[
            frame["agent_id"].to_numpy(dtype=int), frame["period"].to_numpy(dtype=int)
        ],
    )


@categorical(ordered=True)
class _OrderedOffer:
    unavailable: ScalarInt
    offered: ScalarInt


@categorical(ordered=False)
class _UnorderedOffer:
    unavailable: ScalarInt
    offered: ScalarInt


@categorical(ordered=False)
class _OfferRegime:
    alive: ScalarInt
    done: ScalarInt


def _offer_utility(*, eps: IntND, action: DiscreteAction) -> FloatND:
    return jnp.where(action == eps, 2.0, -1.0)


def _recorded_offer(*, eps: IntND) -> IntND:
    return eps


@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
def test_discrete_override_labels_codes_and_saved_raw_values(
    *, tmp_path: Path, physical: bool, ordered: bool
) -> None:
    """Tagged categorical draws retain labels, order and raw codes after loading."""
    model = Model(
        regimes={
            name: Regime(
                functions={
                    "utility": _offer_utility,
                    "recorded_offer": _recorded_offer,
                },
                output_only_functions=("recorded_offer",),
                actions={"action": DiscreteGrid(category_class=_Actions)},
                shocks=("offer",),
            )
            for name in ("alive", "done")
        },
        shocks={
            "offer": ShockGroup(
                shocks={
                    "eps": Discrete(
                        categories=_OrderedOffer if ordered else _UnorderedOffer,
                        probs=(0.5, 0.5),
                    )
                }
            )
        },
        n_periods=2,
        initial_nodes=InitialNodes(by_period={0: "alive", 1: "done"}),
        edges={"alive": {"done": Periods(values=(0,))}},
        regime_id_class=_OfferRegime,
        execution_config=ExecutionConfig(
            axis_widths={"agent": 2}, device_memory_bytes=2**27
        ),
    )
    assert model.reachability.visited_nodes == frozenset({(0, "alive"), (1, "done")})
    starts = np.asarray([0, 1, 0], dtype=np.int32)
    expected = np.asarray([[0, 1], [1, 0], [1, 1]], dtype=np.int32)
    payload = (
        PhysicalValues(values=expected)
        if physical
        else BaseInnovations(
            values=np.where(expected == 0, 0.25, 0.75).astype(jnp.asarray(0.0).dtype)
        )
    )
    result = model.simulate(
        params={"discount_factor": 0.5},
        initial_conditions={
            "period": starts,
            "regime_id": starts,
        },
        shock_paths={"eps": payload},
        seed=91,
        log_level="off",
        runtime_checks=False,
    )
    labels = result.to_dataframe(additional_targets=["recorded_offer"])
    codes = result.to_dataframe(
        additional_targets=["recorded_offer"], use_categorical_codes=True
    )
    assert isinstance(labels["eps"].dtype, pd.CategoricalDtype)
    assert tuple(labels["eps"].cat.categories) == ("unavailable", "offered")
    assert labels["eps"].cat.ordered is ordered
    rows = codes["agent_id"].to_numpy()
    periods = codes["period"].to_numpy()
    np.testing.assert_array_equal(codes["eps"], expected[rows, periods])
    np.testing.assert_array_equal(codes["action"], codes["eps"])
    np.testing.assert_array_equal(codes["recorded_offer"], codes["eps"])
    np.testing.assert_array_equal(labels["eps"].cat.codes, codes["eps"])
    raw = {
        (regime_name, period): np.array(data.shocks["eps"], copy=True)
        for regime_name, periods in result.raw_results.items()
        for period, data in periods.items()
    }
    randomness = result.randomness
    directory = result.save(
        directory=tmp_path / "result", df_additional_targets=["recorded_offer"]
    )
    loaded = SimulationResult.load(directory=directory)
    assert_frame_equal(
        loaded.to_dataframe(additional_targets=["recorded_offer"]), labels
    )
    assert_frame_equal(
        loaded.to_dataframe(
            additional_targets=["recorded_offer"], use_categorical_codes=True
        ),
        codes,
    )
    assert loaded.randomness == randomness
    for (regime_name, period), values in raw.items():
        np.testing.assert_array_equal(
            loaded.raw_results[regime_name][period].shocks["eps"], values
        )


def _tag(*, tagged: bool) -> BaseInnovations | np.ndarray:
    values = np.zeros(1, dtype=jnp.asarray(0.0).dtype)
    return BaseInnovations(values=values) if tagged else values


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("names", [("eps", "spare"), ("spare", "eps")])
@pytest.mark.parametrize("where", ["entry", "path"])
def test_every_mistagged_current_iid_input_is_named(
    *, names: tuple[str, str], where: str
) -> None:
    """One error names every untagged named shock and every tagged other name."""
    supplied = {name: _tag(tagged=name == "spare") for name in names}
    with pytest.raises(
        InvalidInitialConditionsError
        if where == "entry"
        else InvalidSimulationInputError
    ) as info:
        split_current_iid_inputs(
            initial=supplied if where == "entry" else {},
            paths=supplied if where == "path" else None,
            names=frozenset({"eps"}),
        )
    assert re.search(
        rf"{where} 'eps' requires BaseInnovations.*Tagged {where} 'spare' is not",
        str(info.value),
        flags=re.DOTALL,
    )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("names", [("eps", "eta"), ("eta", "eps")])
def test_every_current_iid_path_of_invalid_shape_is_named(
    names: tuple[str, str],
) -> None:
    """One error names every tagged path whose shape fits no path layout."""
    group = ShockGroup(
        shocks={name: Normal(mu=1, sigma=1) for name in names},
        order=names,
        nodes=MonteCarlo(2, seed=7),
    )
    with pytest.raises(InvalidSimulationInputError) as info:
        _model(group=group).simulate(
            params={"discount_factor": 0.5},
            initial_conditions={
                "period": np.zeros(1, dtype=np.int32),
                "regime_id": np.zeros(1, dtype=np.int32),
            },
            shock_paths={
                name: BaseInnovations(
                    values=np.ones((4, 3), dtype=jnp.asarray(0.0).dtype)
                )
                for name in names
            },
            log_level="off",
            runtime_checks=False,
        )
    assert re.search(
        r"path 'eps' requires shape.*path 'eta' requires shape",
        str(info.value),
        flags=re.DOTALL,
    )


@categorical(ordered=False)
class _SaverRegimes:
    single: ScalarInt
    final: ScalarInt


@categorical(ordered=False)
class _StagedSaverRegimes:
    single: ScalarInt
    final: ScalarInt
    wait: ScalarInt


def _spending_utility(
    *, wealth: ContinuousState, share: ContinuousAction, eps: FloatND
) -> FloatND:
    return jnp.log(share * wealth) + eps


def _next_wealth_with_shock(
    *, wealth: ContinuousState, share: ContinuousAction, eps: FloatND
) -> ContinuousState:
    return (1.0 - share) * wealth + 3.0 + eps


def _shock_is_nonnegative(*, eps: FloatND) -> BoolND:
    return eps >= 0


def _wealth_utility(*, wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def _no_utility() -> FloatND:
    return jnp.asarray(0.0)


def _saver_with_shock(
    *, stages: tuple[tuple[str, tuple[str, ...]], ...] | None
) -> Model:
    grid = LinSpacedGrid(start=1.0, stop=30.0, n_points=30)
    regimes = {
        "single": Regime(
            states={"wealth": grid},
            actions={"share": LinSpacedGrid(start=0.1, stop=0.9, n_points=9)},
            state_transitions={"wealth": _next_wealth_with_shock},
            functions={"utility": _spending_utility},
            constraints={"nonnegative": _shock_is_nonnegative},
            shocks=("risk",),
        ),
        "final": Regime(
            states={"wealth": grid}, functions={"utility": _wealth_utility}
        ),
    }
    if stages is not None:
        regimes["wait"] = Regime(functions={"utility": _no_utility})
    return Model(
        n_periods=3,
        stages=stages,
        regimes=regimes,
        regime_id_class=_SaverRegimes if stages is None else _StagedSaverRegimes,
        shocks={
            "risk": ShockGroup(
                shocks={"eps": Uniform(start=0.0, stop=1.0)},
                nodes=MonteCarlo(2, seed=7),
            )
        },
        initial_nodes=InitialNodes(
            by_period={0: "single" if stages is None else ("single", "wait")}
        ),
        edges={
            "single": {
                "single": PeriodRange(exclusive_stop=1),
                "final": PeriodRange(start=1, exclusive_stop=2),
            }
        },
        fixed_params={"discount_factor": 1.0},
        # With a budget, the check of the initial conditions runs in cohorts.
        execution_config=ExecutionConfig(device_memory_bytes=2**28),
    )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_a_supplied_path_is_read_at_the_stage_of_the_starting_regime() -> None:
    """A saver of the second stage uses the columns of its own steps from the start.

    The other columns hold a shock at which no action is allowed. Oracles: the law
    of motion by hand, and the model without stages with one column per period.
    """
    shocks = np.array([[0.1, 0.4, 0.0], [0.3, 0.2, 0.0]])
    by_step = np.stack([np.full((2, 3), -1.0), shocks], axis=-1).reshape(2, 6)
    stages = (("rest", ("wait",)), ("spend", ("single", "final")))
    paths = []
    for declared, values in ((None, shocks), (stages, by_step)):
        model = _saver_with_shock(stages=declared)
        frame = model.simulate(
            params={},
            initial_conditions={
                "period": np.zeros(2, dtype=np.int32),
                "regime_id": np.full(
                    2, int(model.regime_names_to_ids["single"]), dtype=np.int32
                ),
                "wealth": jnp.array([4.0, 6.0]),
            },
            shock_paths={
                "eps": PhysicalValues(values=values.astype(jnp.asarray(0.0).dtype))
            },
            seed=0,
            log_level="off",
        ).to_dataframe()
        frame = frame.sort_values(["agent_id", "period"])
        paths.append(
            (
                frame["wealth"].to_numpy().reshape(2, 3),
                frame["share"].to_numpy().reshape(2, 3),
            )
        )
    (plain_wealth, plain_share), (wealth, share) = paths
    np.testing.assert_allclose(
        wealth[:, 1:],
        (1.0 - share[:, :-1]) * wealth[:, :-1] + 3.0 + shocks[:, :-1],
        rtol=1e-5,
    )
    np.testing.assert_allclose(wealth, plain_wealth, rtol=1e-6)
    np.testing.assert_allclose(share, plain_share, rtol=1e-6, equal_nan=True)
