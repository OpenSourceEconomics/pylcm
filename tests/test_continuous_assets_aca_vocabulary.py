"""Continuous sharding with unsharded interpolation and carried process states.

The synthetic model isolates phase and coordinate contracts; it is not an ACA
production solve. Run topology witnesses in a fresh eight-device process.
"""

from collections.abc import Mapping
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.regime_building.max_Q_over_a import (
    get_max_Q_over_a,
    get_streaming_max_Q_over_a,
)
from lcm import (
    AgeGrid,
    DiscreteGrid,
    ExecutionConfig,
    GridBreakpoint,
    LinSpacedGrid,
    LogNormalIIDProcess,
    Model,
    NormalIIDProcess,
    Phased,
    PiecewiseLinSpacedGrid,
    Regime,
    RouwenhorstAR1Process,
    TauchenAR1Process,
    categorical,
    fixed_transition,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.regime import StateEntry
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    RegimeName,
    ScalarInt,
)
from tests.single_member import SELF, SELF_PARETO_WEIGHTS, with_member_axis


@categorical(ordered=False)
class _Preference:
    first: ScalarInt
    second: ScalarInt


@categorical(ordered=False)
class _Decision:
    first: ScalarInt
    second: ScalarInt
    third: ScalarInt


@categorical(ordered=False)
class _RegimeId:
    working: ScalarInt
    dead: ScalarInt


def _utility(
    *,
    assets: ContinuousState,
    aime: ContinuousState,
    decision: DiscreteAction,
    pref_type: DiscreteState,
    shock: ContinuousState,
    persistent: ContinuousState,
    pension: ContinuousState,
) -> FloatND:
    return (
        -100
        - (assets - 5) ** 2 / 32
        - aime**2 / 8
        - 20 * (decision - pref_type) ** 2
        + shock / 8
        + persistent / 16
        + pension / 4
    )


def _terminal(*, assets: ContinuousState, pref_type: DiscreteState) -> FloatND:
    return -40 - (assets - 5) ** 2 / 8 + pref_type


def _impute(aime: ContinuousState) -> ContinuousState:
    return aime / 2


def _carry(pension: ContinuousState) -> FloatND:
    return pension + 2


def _next_assets(*, assets: ContinuousState, decision: DiscreteAction) -> FloatND:
    return 15 - assets + (decision - 1) / 4


def _next_aime(aime: ContinuousState) -> FloatND:
    return 3 - aime / 2


def _model(
    *,
    sharded: bool = True,
    widths: tuple[int, int] = (1, 1),
    state_overrides: Mapping[str, StateEntry] | None = None,
    extra_shard: bool = False,
    budget: int = 2**30,
) -> Model:
    devices = tuple(device.id for device in jax.devices()[:8]) if sharded else (0,)
    return Model(
        regimes={
            "working": Regime(
                actions={"decision": DiscreteGrid(category_class=_Decision)},
                functions={"utility": _utility},
                state_transitions={
                    "assets": _next_assets,
                    "aime": _next_aime,
                    "pref_type": fixed_transition("pref_type"),
                    "pension": _carry,
                },
            ),
            "dead": Regime(
                functions={"utility": _terminal},
                states={"pension": None},
            ),
        },
        states={
            "assets": LinSpacedGrid(start=-4, stop=19, n_points=24),
            "aime": PiecewiseLinSpacedGrid(
                start=0,
                stop=4,
                breakpoints=(GridBreakpoint(value=1),),
                points_per_segment=(2, 2),
            ),
            "pref_type": DiscreteGrid(category_class=_Preference),
            "shock": NormalIIDProcess(
                n_points=3,
                gauss_hermite=True,
                mu=0.0,
                sigma=1.0,
            ),
            "persistent": RouwenhorstAR1Process(
                n_points=3,
                rho=0.5,
                sigma=1.0,
                mu=0.0,
            ),
            "pension": Phased(
                solve=_impute,
                simulate=LinSpacedGrid(start=0, stop=20, n_points=2),
            ),
            **(state_overrides or {}),
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_RegimeId,
        execution_config=ExecutionConfig(
            devices=devices,
            sharded_states=(("assets", "pref_type") if extra_shard else ("assets",))
            if sharded
            else (),
            axis_widths={"action_product": widths[0], "cell": widths[1], "agent": 32},
            device_memory_bytes=budget,
        ),
        initial_nodes={0: "working"},
        edges={"working": {"working": 0, "dead": 1}},
    )


def test_assets_sharding_keeps_effective_phase_axes() -> None:
    """Piecewise AIME and unfolded nodes are solve axes; carried pension is not."""
    model = _model()
    assert model._regimes["working"].solution.state_names == (
        "pref_type",
        "shock",
        "persistent",
        "assets",
        "aime",
    )
    assert model._regimes["dead"].solution.state_names == ("pref_type", "assets")
    aime_grid = model.user_regimes["working"].states["aime"]
    assert isinstance(aime_grid, PiecewiseLinSpacedGrid)
    np.testing.assert_array_equal(
        aime_grid.to_jax(),
        np.array(
            [
                0.0,
                np.nextafter(
                    np.float64(1) if jax.config.jax_enable_x64 else np.float32(1),
                    np.float64(0) if jax.config.jax_enable_x64 else np.float32(0),
                ),
                1.0,
                4.0,
            ]
        ),
    )
    shock_grid = model.user_regimes["working"].states["shock"]
    assert isinstance(shock_grid, NormalIIDProcess)


TAUCHEN_AND_LOG_NORMAL = {
    "shock": LogNormalIIDProcess(n_points=3, gauss_hermite=True, mu=0.0, sigma=0.5),
    "persistent": TauchenAR1Process(
        n_points=3, gauss_hermite=False, rho=0.5, sigma=1.0, mu=0.0, n_std=2.0
    ),
}


@pytest.mark.parametrize(
    "overrides",
    [
        {"persistent": TAUCHEN_AND_LOG_NORMAL["persistent"]},
        {
            "persistent": TauchenAR1Process(
                n_points=3, gauss_hermite=True, rho=0.5, sigma=1.0, mu=0.0
            )
        },
        {"shock": TAUCHEN_AND_LOG_NORMAL["shock"]},
        TAUCHEN_AND_LOG_NORMAL,
    ],
    ids=["tauchen_binned", "tauchen_gauss_hermite", "log_normal", "both"],
)
def test_fixed_tauchen_and_log_normal_processes_admit_continuous_sharding(
    *, overrides: dict[str, StateEntry]
) -> None:
    """Fixed Tauchen and unfolded Gauss-Hermite log-normal nodes stay unsharded."""
    model = _model(state_overrides=overrides)
    assert model._execution.continuous_sharded_state == "assets"


@pytest.mark.parametrize(
    "unsupported",
    [
        "runtime_process",
        "runtime_tauchen",
        "binned_log_normal",
        "extra_linear",
        "second_shard",
    ],
)
def test_unsupported_compositions_refuse_before_solve(*, unsupported: str) -> None:
    """Unvalidated runtime and multiple-shard compositions stay refused."""

    overrides = {}
    if unsupported == "runtime_process":
        overrides["shock"] = NormalIIDProcess(n_points=3, gauss_hermite=True, mu=0.0)
    if unsupported == "runtime_tauchen":
        overrides["persistent"] = TauchenAR1Process(
            n_points=3, gauss_hermite=False, rho=0.5, mu=0.0, n_std=2.0
        )
    if unsupported == "binned_log_normal":
        overrides["shock"] = LogNormalIIDProcess(
            n_points=3, gauss_hermite=False, mu=0.0, sigma=0.5, n_std=2.0
        )
    if unsupported == "extra_linear":
        overrides["aime"] = LinSpacedGrid(start=0, stop=4, n_points=4)
    with pytest.raises(ExecutionPlanningError, match="Continuous sharding"):
        _model(
            state_overrides=overrides,
            extra_shard=unsupported == "second_shard",
        )


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("width", [1, 5, 24])
def test_middle_assets_axis_retains_named_coordinates(
    *, streamed: bool, width: int
) -> None:
    """Dense and streamed tiling restore a sharded axis between named coordinates."""

    def q(
        *,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        pref_type: DiscreteState,
        assets: ContinuousState,
        aime: ContinuousState,
        decision: DiscreteAction,
    ) -> tuple[FloatND, BoolND]:
        del next_regime_to_V_arr
        return -4000.0 + 100 * pref_type + 10 * assets + aime - (
            decision - 1
        ) ** 2, jnp.asarray(pref_type >= 0)

    builder = (
        partial(
            get_streaming_max_Q_over_a,
            action_width_keyword="action_width",
            members=SELF,
            pareto_weights=SELF_PARETO_WEIGHTS,
        )
        if streamed
        else partial(get_max_Q_over_a, members=SELF, pareto_weights=SELF_PARETO_WEIGHTS)
    )
    function = builder(
        Q_and_F=with_member_axis(q),
        batch_sizes=frozendict.fromkeys(("pref_type", "assets", "aime"), 0),
        action_names=("decision",),
        state_names=("pref_type", "assets", "aime"),
        cell_width_keyword="cell_width",
        untiled_state_names=("assets",),
    )
    got = jax.jit(
        function,
        static_argnames=("cell_width", "action_width") if streamed else ("cell_width",),
    )(
        next_regime_to_V_arr=frozendict({}),
        pref_type=jnp.arange(2),
        assets=jnp.arange(24),
        aime=jnp.array([0, 1, 4]),
        decision=jnp.arange(3),
        cell_width=width,
        **({"action_width": 2} if streamed else {}),
    )
    expected = (
        -4000
        + 100 * np.arange(2)[:, None, None]
        + 10 * np.arange(24)[None, :, None]
        + np.array([0, 1, 4])[None, None, :]
    )
    np.testing.assert_array_equal(got[0], expected[..., np.newaxis])
