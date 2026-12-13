"""End-to-end: a minimal 2-regime-uncertainty model with state-conditioned income sigma.

The acceptance test for the DAG wiring: a precautionary-savings model whose IID income
shock has a `sigma` conditioned on a discrete `uncertainty` state must build and solve,
its value must depend on `uncertainty` iff the two regime sigmas differ, and the
unsupported families (Gauss-Hermite IID, Rouwenhorst) must be rejected at construction.
"""

import functools
from collections.abc import Callable, Iterator, Mapping

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.regime_building.processing import (
    _validate_conditioning_codes_agree_across_regimes,
)
from lcm import (
    AgeGrid,
    AgeRange,
    DeterministicTransition,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    NormalIIDProcess,
    Regime,
    RouwenhorstAR1Process,
    StochasticTransition,
    TauchenAR1Process,
    TauchenNormalMixtureAR1Process,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import ModelInitializationError
from lcm.processes import StateConditioned
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    FloatND,
    Period,
    RegimeName,
    ScalarInt,
    UserParams,
)
from tests.conftest import DECIMAL_PRECISION


@categorical(ordered=False)
class RegimeId:
    alive: ScalarInt
    dead: ScalarInt


@categorical(ordered=True)
class Uncertainty:
    low: ScalarInt
    high: ScalarInt


def next_wealth(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    income: ContinuousState,
    interest_rate: float,
) -> FloatND:
    return (1 + interest_rate) * (wealth - consumption) + jnp.exp(income)


def next_uncertainty(uncertainty: DiscreteState) -> FloatND:
    """Absorbing: each uncertainty regime stays put."""
    return jnp.where(
        uncertainty == Uncertainty.low,
        jnp.array([1.0, 0.0]),
        jnp.array([0.0, 1.0]),
    )


def next_regime(*, age: int, final_age_alive: float) -> ScalarInt:
    return jnp.where(age >= final_age_alive, RegimeId.dead, RegimeId.alive)


def wealth_constraint(
    *, consumption: ContinuousAction, wealth: ContinuousState
) -> FloatND:
    return consumption <= wealth


def utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _alive_edges(*, final_age_alive: int) -> dict[RegimeName, Transition]:
    """Stay alive before `final_age_alive`; die from any age up to and including it.

    `next_regime` chooses between the two edges where both exist.
    """
    return {
        "alive": Transition(
            targets={
                "alive": AgeRange(exclusive_stop=final_age_alive),
                "dead": AgeRange(exclusive_stop=final_age_alive + 10),
            },
            law=DeterministicTransition(func=next_regime),
        )
    }


def _income_process(
    *, sigma_low: float, sigma_high: float, n_points: int = 5
) -> NormalIIDProcess:
    return NormalIIDProcess(
        n_points=n_points,
        gauss_hermite=False,
        mu=0.0,
        n_std=3.0,
        sigma=StateConditioned(
            on="uncertainty", by={"low": sigma_low, "high": sigma_high}
        ),
    )


@functools.cache
def _get_model(*, sigma_low: float, sigma_high: float, n_periods: int = 5) -> Model:
    final_age_alive = 20 + (n_periods - 2) * 10
    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=20.0, n_points=6),
            "income": _income_process(sigma_low=sigma_low, sigma_high=sigma_high),
            "uncertainty": DiscreteGrid(category_class=Uncertainty),
        },
        state_transitions={
            "wealth": next_wealth,
            "uncertainty": StochasticTransition(func=next_uncertainty),
        },
        actions={"consumption": LinSpacedGrid(start=0.1, stop=5.0, n_points=7)},
        constraints={"wealth_constraint": wealth_constraint},
        functions={"utility": utility},
    )
    dead = Regime(
        functions={"utility": lambda: 0.0},
    )
    return Model(
        regimes={"alive": alive, "dead": dead},
        regime_id_class=RegimeId,
        ages=AgeGrid(start=20, inclusive_stop=20 + (n_periods - 1) * 10, step="10Y"),
        fixed_params={"final_age_alive": final_age_alive},
        initial_nodes={20: "alive"},
        edges=_alive_edges(final_age_alive=final_age_alive),
    )


def _params() -> UserParams:
    return {
        "discount_factor": 0.95,
        "alive": {"next_wealth": {"interest_rate": 0.03}},
    }


def _solve(
    *, sigma_low: float, sigma_high: float
) -> Mapping[int, Mapping[RegimeName, FloatND]]:
    return (
        _get_model(sigma_low=sigma_low, sigma_high=sigma_high)
        .solve(params=_params(), log_level="debug")
        .values
    )


def _value_arrays(
    values: Mapping[int, Mapping[RegimeName, FloatND]],
) -> Iterator[FloatND]:
    for regime_to_value in values.values():
        yield from regime_to_value.values()


def _uncertainty_axis_maxdiff(
    V: Mapping[int, Mapping[RegimeName, FloatND]],
) -> float:
    """Max |V(...,uncertainty=low) - V(...,uncertainty=high)| over the alive-regime
    value leaves (the only state axis of size 2 is `uncertainty`)."""
    m = 0.0
    for leaf in _value_arrays(V):
        a = np.asarray(leaf)
        if a.ndim >= 1 and 2 in a.shape:
            ax = list(a.shape).index(2)
            m = max(m, float(np.abs(np.take(a, 0, ax) - np.take(a, 1, ax)).max()))
    return m


def test_conditioned_model_solves() -> None:
    """The milestone: the state-conditioned model builds and solves, V finite."""
    V = _solve(sigma_low=0.05, sigma_high=0.30)
    assert V is not None
    for leaf in _value_arrays(V):
        assert np.all(np.isfinite(np.asarray(leaf)))


def test_equal_sigma_makes_uncertainty_irrelevant() -> None:
    """Degeneracy: if both regimes share sigma, the conditioning collapses and the value
    is *exactly* independent of the uncertainty state."""
    assert _uncertainty_axis_maxdiff(_solve(sigma_low=0.30, sigma_high=0.30)) == 0.0


def test_higher_uncertainty_changes_value() -> None:
    """Conditioning is live: distinct per-regime sigmas make the value depend on the
    uncertainty state (the precautionary response flows through the transition CDF)."""
    assert _uncertainty_axis_maxdiff(_solve(sigma_low=0.02, sigma_high=0.60)) > 1e-3


def _simulate_income_by_uncertainty(
    *, sigma_low: float, sigma_high: float, n: int = 4000
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate `n` agents, half starting `low`, half `high`; return income by regime.

    `uncertainty` is absorbing, so each half stays in its regime for the whole path and
    the simulated `income` column is a clean draw from that regime's law.
    """
    model = _get_model(sigma_low=sigma_low, sigma_high=sigma_high)
    half = n // 2
    result = model.simulate(
        params=_params(),
        log_level="debug",
        initial_conditions={
            "wealth": jnp.full(n, 10.0),
            "income": jnp.zeros(n),
            "uncertainty": jnp.array(
                [Uncertainty.low] * half + [Uncertainty.high] * half
            ),
            "age": jnp.full(n, 20.0),
            "regime_id": jnp.array([RegimeId.alive] * n),
        },
        seed=1234,
    ).to_dataframe()
    # Age 20 income is the initial condition, and dead-regime rows are NaN; keep only
    # the drawn alive ones. `uncertainty` comes back as its category label.
    drawn = result[(result["age"] > 20) & result["income"].notna()]
    low = drawn[drawn["uncertainty"] == "low"]["income"].to_numpy()
    high = drawn[drawn["uncertainty"] == "high"]["income"].to_numpy()
    assert low.size > 100, "no low-regime draws to test"
    assert high.size > 100, "no high-regime draws to test"
    return low, high


def test_simulated_shock_variance_follows_the_conditioned_sigma() -> None:
    """The simulated draw uses the sigma the time-t conditioning state selects.

    A draw that kept the scalar node-placing sigma would simulate both categories at
    `max(sigma_low, sigma_high)` — solving one DGP and simulating another — while every
    solve-only test still passed.
    """
    sigma_low, sigma_high = 0.05, 0.30
    low, high = _simulate_income_by_uncertainty(
        sigma_low=sigma_low, sigma_high=sigma_high
    )
    assert low.std() == pytest.approx(sigma_low, rel=0.15)
    assert high.std() == pytest.approx(sigma_high, rel=0.15)
    # A draw on the node-placing sigma would make this ratio 1.0 (both at 0.30).
    assert low.std() / high.std() == pytest.approx(sigma_low / sigma_high, rel=0.2)


def test_equal_sigma_simulates_one_law() -> None:
    """Degeneracy in simulation: equal sigmas leave both regimes the same spread."""
    low, high = _simulate_income_by_uncertainty(sigma_low=0.25, sigma_high=0.25)
    assert low.std() == pytest.approx(high.std(), rel=0.15)


_AR1_RHO = 0.6


def _ar1_model(*, sigma_low: float, sigma_high: float) -> Model:
    """The alive/dead model with a state-conditioned Tauchen AR(1) income process."""
    income = TauchenAR1Process(
        n_points=15,
        gauss_hermite=False,
        rho=_AR1_RHO,
        mu=0.0,
        n_std=4.0,
        sigma=StateConditioned(
            on="uncertainty", by={"low": sigma_low, "high": sigma_high}
        ),
    )
    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=40.0, n_points=8),
            "income": income,
            "uncertainty": DiscreteGrid(category_class=Uncertainty),
        },
        state_transitions={
            "wealth": next_wealth,
            "uncertainty": StochasticTransition(func=next_uncertainty),
        },
        actions={"consumption": LinSpacedGrid(start=0.1, stop=5.0, n_points=7)},
        constraints={"wealth_constraint": wealth_constraint},
        functions={"utility": utility},
    )
    dead = Regime(
        functions={"utility": lambda: 0.0},
    )
    return Model(
        regimes={"alive": alive, "dead": dead},
        regime_id_class=RegimeId,
        ages=AgeGrid(start=20, inclusive_stop=70, step="10Y"),
        fixed_params={"final_age_alive": 60},
        initial_nodes={20: "alive"},
        edges=_alive_edges(final_age_alive=60),
    )


def test_ar1_simulated_innovation_std_follows_the_conditioned_sigma() -> None:
    """An AR(1) draw scales its innovation by the sigma the time-t state selects.

    For an AR(1) the level variance mixes rho and sigma, so the discriminating statistic
    is the residual `income_{t+1} - rho*income_t` — that is what the conditioned sigma
    scales. `uncertainty` is absorbing here, so each agent's residuals are a clean
    draw from a single innovation law.
    """
    sigma_low, sigma_high, n = 0.05, 0.30, 6000
    half = n // 2
    result = (
        _ar1_model(sigma_low=sigma_low, sigma_high=sigma_high)
        .simulate(
            params=_params(),
            log_level="debug",
            initial_conditions={
                "wealth": jnp.full(n, 20.0),
                "income": jnp.zeros(n),
                "uncertainty": jnp.array(
                    [Uncertainty.low] * half + [Uncertainty.high] * half
                ),
                "age": jnp.full(n, 20.0),
                "regime_id": jnp.array([RegimeId.alive] * n),
            },
            seed=7,
        )
        .to_dataframe()
    )
    panel = result.sort_values(["agent_id", "period"]).copy()
    panel["inc_lag"] = panel.groupby("agent_id")["income"].shift(1)
    panel["resid"] = panel["income"] - _AR1_RHO * panel["inc_lag"]
    drawn = panel[
        (panel["age"] > 20) & panel["income"].notna() & panel["inc_lag"].notna()
    ]
    low = drawn[drawn["uncertainty"] == "low"]["resid"].to_numpy()
    high = drawn[drawn["uncertainty"] == "high"]["resid"].to_numpy()
    assert low.size > 100
    assert high.size > 100
    # Drawing both regimes at the common grid sigma (0.30) would collapse the
    # low residual std to ~0.30 rather than 0.05.
    assert low.std() == pytest.approx(sigma_low, rel=0.15)
    assert high.std() == pytest.approx(sigma_high, rel=0.15)


def next_uncertainty_switching(*, age: int, uncertainty: DiscreteState) -> FloatND:
    """Switch low -> high once `age` reaches 30; `high` is absorbing (so NOT static)."""
    to_high = jnp.asarray((age >= 30) | (uncertainty == Uncertainty.high))[..., None]
    return jnp.where(to_high, jnp.array([0.0, 1.0]), jnp.array([1.0, 0.0]))


@functools.cache
def _get_switching_model(*, sigma_low: float, sigma_high: float) -> Model:
    """The `_get_model` twin whose `uncertainty` MOVES over the life cycle."""
    final_age_alive = 50
    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=20.0, n_points=6),
            "income": _income_process(sigma_low=sigma_low, sigma_high=sigma_high),
            "uncertainty": DiscreteGrid(category_class=Uncertainty),
        },
        state_transitions={
            "wealth": next_wealth,
            "uncertainty": StochasticTransition(func=next_uncertainty_switching),
        },
        actions={"consumption": LinSpacedGrid(start=0.1, stop=5.0, n_points=7)},
        constraints={"wealth_constraint": wealth_constraint},
        functions={"utility": utility},
    )
    dead = Regime(
        functions={"utility": lambda: 0.0},
    )
    return Model(
        regimes={"alive": alive, "dead": dead},
        regime_id_class=RegimeId,
        ages=AgeGrid(start=20, inclusive_stop=60, step="10Y"),
        fixed_params={"final_age_alive": final_age_alive},
        initial_nodes={20: "alive"},
        edges=_alive_edges(final_age_alive=final_age_alive),
    )


def test_simulated_sigma_tracks_the_conditioning_state_THROUGH_TIME() -> None:
    """The gather must read the CURRENT period's `uncertainty`, not a frozen one.

    Every other simulate test here rides `next_uncertainty`, which is ABSORBING: each
    agent keeps its regime for life, so `uncertainty_t == uncertainty_{t+1}` and the
    draw's *timing* is unobservable. Gathering sigma at the current state, at the
    initial state, or one period stale all produce identical output — so none of those
    tests can tell a correctly-timed gather from a frozen one.

    Here `uncertainty` MOVES: all agents start `low` and switch to `high` at age 30.
    `income_{t+1}` is drawn from the state at `t`, so with ages 20/30/40/50 the law is

        income@30 ~ sigma(u@20=low)    income@40 ~ sigma(u@30=low)
        income@50 ~ sigma(u@40=high)

    Pairing each draw with the LAGGED `uncertainty` therefore separates the two sigmas,
    and it fails under both realistic mis-wirings: a gather frozen at the initial state
    leaves income@50 at sigma_low, while an off-by-one (contemporaneous) gather draws
    income@40 at sigma_high and inflates the low group.
    """
    sigma_low, sigma_high, n = 0.05, 0.30, 4000
    result = (
        _get_switching_model(sigma_low=sigma_low, sigma_high=sigma_high)
        .simulate(
            params=_params(),
            log_level="debug",
            initial_conditions={
                "wealth": jnp.full(n, 10.0),
                "income": jnp.zeros(n),
                "uncertainty": jnp.array([Uncertainty.low] * n),
                "age": jnp.full(n, 20.0),
                "regime_id": jnp.array([RegimeId.alive] * n),
            },
            seed=20260717,
        )
        .to_dataframe()
    )

    panel = result.sort_values(["agent_id", "period"]).copy()
    # The sigma that drew `income_t` is the one keyed by `uncertainty_{t-1}`.
    panel["sigma_state"] = panel.groupby("agent_id")["uncertainty"].shift(1)
    drawn = panel[(panel["age"] > 20) & panel["income"].notna()]

    # Pin the switch actually happened, so a degenerate panel cannot pass this test.
    assert set(drawn["sigma_state"].dropna()) == {"low", "high"}

    low = drawn[drawn["sigma_state"] == "low"]["income"].to_numpy()
    high = drawn[drawn["sigma_state"] == "high"]["income"].to_numpy()
    assert low.size > 100
    assert high.size > 100
    assert low.std() == pytest.approx(sigma_low, rel=0.15)
    assert high.std() == pytest.approx(sigma_high, rel=0.15)


def _model_with_income(
    income_proc: NormalIIDProcess | TauchenAR1Process | RouwenhorstAR1Process,
) -> Model:
    """Build the same alive/dead model with a swapped-in income process."""
    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=20.0, n_points=6),
            "income": income_proc,
            "uncertainty": DiscreteGrid(category_class=Uncertainty),
        },
        state_transitions={
            "wealth": next_wealth,
            "uncertainty": StochasticTransition(func=next_uncertainty),
        },
        actions={"consumption": LinSpacedGrid(start=0.1, stop=5.0, n_points=7)},
        constraints={"wealth_constraint": wealth_constraint},
        functions={"utility": utility},
    )
    dead = Regime(
        functions={"utility": lambda: 0.0},
    )
    return Model(
        regimes={"alive": alive, "dead": dead},
        regime_id_class=RegimeId,
        ages=AgeGrid(start=20, inclusive_stop=40, step="10Y"),
        initial_nodes={20: "alive"},
        edges={"alive": {"dead": 20}},
    )


def test_gauss_hermite_state_conditioned_rejected() -> None:
    """Gauss-Hermite placement with StateConditioned is rejected.

    Its nodes scale with sigma, so a conditioned sigma would bin one law on a quadrature
    rule chosen for another.
    """
    income = NormalIIDProcess(
        n_points=5,
        gauss_hermite=True,
        mu=0.0,
        sigma=StateConditioned(on="uncertainty", by={"low": 0.1, "high": 0.3}),
    )
    with pytest.raises(ModelInitializationError, match="Gauss-Hermite"):
        _model_with_income(income).solve(params=_params(), log_level="debug")


def test_rouwenhorst_state_conditioned_rejected() -> None:
    """Rouwenhorst with StateConditioned is rejected.

    Its transition depends on rho only, so fixing the nodes leaves sigma no channel.
    """
    income = RouwenhorstAR1Process(
        n_points=5,
        rho=0.9,
        mu=0.0,
        sigma=StateConditioned(on="uncertainty", by={"low": 0.1, "high": 0.3}),
    )
    with pytest.raises(ModelInitializationError, match="only supported for CDF-binned"):
        _model_with_income(income).solve(params=_params(), log_level="debug")


def test_unknown_conditioning_state_rejected() -> None:
    """`on` naming a non-existent (or non-discrete) state raises a clear error."""
    income = NormalIIDProcess(
        n_points=5,
        gauss_hermite=False,
        mu=0.0,
        n_std=3.0,
        sigma=StateConditioned(on="nope", by={"low": 0.1, "high": 0.3}),
    )
    with pytest.raises(ModelInitializationError, match="must name a DiscreteGrid"):
        _model_with_income(income).solve(params=_params(), log_level="debug")


@categorical(ordered=True)
class UncertaintyReversed:
    """Same two categories as `Uncertainty`, opposite code order."""

    high: ScalarInt
    low: ScalarInt


def test_cross_regime_code_map_mismatch_rejected() -> None:
    """F4: the sigma array is ordered by the TARGET grid but indexed by the SOURCE code.

    Those agree only if every regime maps the conditioning categories to the same
    integer codes. A regime that reverses them would silently swap the two volatilities,
    so v1 requires one shared map.
    """
    all_grids = {
        "alive": frozendict({"uncertainty": DiscreteGrid(category_class=Uncertainty)}),
        "retired": frozendict(
            {"uncertainty": DiscreteGrid(category_class=UncertaintyReversed)}
        ),
    }
    with pytest.raises(ModelInitializationError, match="map categories to the same"):
        _validate_conditioning_codes_agree_across_regimes(
            on="uncertainty", all_grids=frozendict(all_grids)
        )


def test_matching_code_maps_accepted() -> None:
    """The same categorical in every regime is the normal, allowed case."""
    all_grids = {
        "alive": frozendict({"uncertainty": DiscreteGrid(category_class=Uncertainty)}),
        "retired": frozendict(
            {"uncertainty": DiscreteGrid(category_class=Uncertainty)}
        ),
        "dead": frozendict(),  # regimes without the conditioning state are skipped
    }
    _validate_conditioning_codes_agree_across_regimes(
        on="uncertainty", all_grids=frozendict(all_grids)
    )


def test_gauss_hermite_tauchen_state_conditioned_rejected() -> None:
    """F6: the GH rejection is blanket, as documented — Tauchen included, not just IID.

    GH nodes are placed from the *grid* sigma, so a conditioned sigma would bin one law
    on a quadrature rule chosen for another.
    """
    income = TauchenAR1Process(
        n_points=5,
        gauss_hermite=True,
        rho=0.9,
        mu=0.0,
        sigma=StateConditioned(on="uncertainty", by={"low": 0.1, "high": 0.3}),
    )
    with pytest.raises(ModelInitializationError, match="Gauss-Hermite"):
        _model_with_income(income).solve(params=_params(), log_level="debug")


def test_runtime_grid_param_rejected() -> None:
    """A grid parameter left for runtime is rejected on a conditioned process.

    The conditioned branch is chosen *before* the runtime-parameter mechanism, so
    `get_gridpoints` would return all-NaN and the closure would capture those nodes
    permanently.
    """
    income = NormalIIDProcess(
        n_points=5,
        gauss_hermite=False,
        mu=None,
        n_std=3.0,
        sigma=StateConditioned(on="uncertainty", by={"low": 0.1, "high": 0.3}),
    )
    with pytest.raises(ModelInitializationError, match="every grid parameter fixed"):
        _model_with_income(income).solve(params=_params(), log_level="debug")


def test_runtime_grid_param_on_supplied_nodes_names_the_public_constructor() -> None:
    """The refusal tells the user to pass the parameter to `on_nodes`."""
    income = TauchenAR1Process.on_nodes(
        nodes=np.array([-1.0, 0.0, 1.0]),
        rho=None,
        sigma=StateConditioned(on="uncertainty", by={"low": 0.1, "high": 0.3}),
    )
    with pytest.raises(ModelInitializationError, match=r"TauchenAR1Process\.on_nodes"):
        _model_with_income(income).solve(params=_params(), log_level="debug")


def next_uncertainty_age_only(age: int) -> FloatND:
    """`uncertainty` driven by age alone, so `state_conditioned` is its ONLY reader."""
    return jnp.where(
        jnp.asarray(age >= 30)[..., None],
        jnp.array([0.0, 1.0]),
        jnp.array([1.0, 0.0]),
    )


def _alive_regime_without_local_uncertainty() -> Regime:
    """The alive regime with NO `uncertainty` of its own (it arrives model-level)."""
    return Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=20.0, n_points=6),
            "income": _income_process(sigma_low=0.05, sigma_high=0.30),
        },
        state_transitions={"wealth": next_wealth},
        actions={"consumption": LinSpacedGrid(start=0.1, stop=5.0, n_points=7)},
        constraints={"wealth_constraint": wealth_constraint},
        functions={"utility": utility},
    )


def _dead_regime() -> Regime:
    return Regime(
        functions={"utility": lambda: 0.0},
    )


def test_model_level_conditioning_state_survives_pruning() -> None:
    """A model-level state read only as a conditioner survives broadcast pruning.

    `state_conditioned.on` is grid metadata rather than a user function, so the
    pruner's callable-DAG ancestry cannot reach it on its own. A model-level
    `uncertainty` that reaches nothing else must still survive in the regime whose
    process conditions on it — and must still be pruned from regimes where nothing
    reads it, so this pins both directions.
    """
    model = Model(
        regimes={
            "alive": _alive_regime_without_local_uncertainty(),
            "dead": _dead_regime(),
        },
        regime_id_class=RegimeId,
        ages=AgeGrid(start=20, inclusive_stop=60, step="10Y"),
        fixed_params={"final_age_alive": 50},
        states={"uncertainty": DiscreteGrid(category_class=Uncertainty)},
        state_transitions={"uncertainty": StochasticTransition(func=next_uncertainty)},
        initial_nodes={20: "alive"},
        edges=_alive_edges(final_age_alive=50),
    )
    assert (
        "uncertainty" not in model.pruned_variables["alive"]
    )  # kept: the process reads it
    assert "uncertainty" in model.pruned_variables["dead"]  # pruned: nothing reads it


def test_conditioning_only_state_is_not_reported_unused() -> None:
    """A state read only through `state_conditioned` counts as used.

    The generated weights function takes the conditioning state as an argument, so it
    is used even when no other law mentions it — here the transition depends on `age`
    alone. That is the natural case: sigma conditioned on an exogenous volatility
    regime.
    """
    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=20.0, n_points=6),
            "income": _income_process(sigma_low=0.05, sigma_high=0.30),
            "uncertainty": DiscreteGrid(category_class=Uncertainty),
        },
        state_transitions={
            "wealth": next_wealth,
            "uncertainty": StochasticTransition(func=next_uncertainty_age_only),
        },
        actions={"consumption": LinSpacedGrid(start=0.1, stop=5.0, n_points=7)},
        constraints={"wealth_constraint": wealth_constraint},
        functions={"utility": utility},
    )
    model = Model(
        regimes={"alive": alive, "dead": _dead_regime()},
        regime_id_class=RegimeId,
        ages=AgeGrid(start=20, inclusive_stop=60, step="10Y"),
        fixed_params={"final_age_alive": 50},
        initial_nodes={20: "alive"},
        edges=_alive_edges(final_age_alive=50),
    )
    assert model is not None


def _conditioned_income(*, n_points: int, n_std: float) -> NormalIIDProcess:
    """A conditioned IID income process with the grid geometry under test."""
    return NormalIIDProcess(
        gauss_hermite=False,
        sigma=StateConditioned(on="uncertainty", by={"low": 0.1, "high": 0.3}),
        mu=0.0,
        n_points=n_points,
        n_std=n_std,
    )


@pytest.mark.parametrize(
    "n_std",
    [
        # `n_std` is NOT required to be positive by the process itself, so a sign slip
        # silently reverses the axis rather than failing.
        pytest.param(-3.0, id="descending-neg-n_std"),
        pytest.param(0.0, id="collapsed-n_std-0"),
    ],
)
def test_non_increasing_node_axis_rejected(n_std: float) -> None:
    """A node axis that is finite but not strictly increasing is rejected.

    The row bins on node midpoints, so only a strictly increasing axis makes the CDF
    differences probabilities. A descending axis is the dangerous case: nodes
    [3, 1.5, 0, -1.5, -3] give the row

        [1.0, -0.00620967, -0.98758066, -0.00620967, 1.0]

    which **sums to exactly 1.0** — so a row-sum or normalization check passes — while
    carrying negative mass. A payoff of 1 at the zero node then evaluates to -0.9876
    instead of +0.9876, reversing a comparison against a sure 0.5. Both configurations
    here are reachable from the public constructor; the same slip via `sigma` is not,
    since a conditioned process derives it from `state_conditioned.by`.
    """
    income = _conditioned_income(n_points=5, n_std=n_std)
    with pytest.raises(ModelInitializationError, match="strictly increasing"):
        _model_with_income(income).solve(params=_params(), log_level="debug")


def test_singleton_node_axis_rejected() -> None:
    """One node leaves no midpoint edges, so a singleton axis is rejected.

    The row assembler would return an empty (shape `(0,)`) vector rather than the only
    coherent one-state row `[1.0]`.
    """
    income = _conditioned_income(n_points=1, n_std=3.0)
    with pytest.raises(ModelInitializationError, match="at least 2 nodes"):
        _model_with_income(income).solve(params=_params(), log_level="debug")


# --- Cross-regime conditioning ---------------------------------------------------- #
#
# A conditioned process in a TARGET regime has its transition weight built into every
# SOURCE regime that can reach it, evaluated at the source's own `on` state. So the
# conditioner is a dependency of the source too — invisible to the broadcast pruner and
# the usage validator, which walk only the callable DAG and only local processes. A
# source regime carrying the conditioner solely via that cross-regime transition must
# therefore survive both, or the model fails to build or solve.


@categorical(ordered=False)
class Phase:
    young: ScalarInt
    old: ScalarInt
    gone: ScalarInt


_PHASE_EDGES = {"young": {"young": (20, 30), "old": 40}, "old": {"old": 50, "gone": 60}}


def next_uncertainty_phase_age(age: int) -> FloatND:
    """Age-only law: `uncertainty` is used ONLY through the conditioned process."""
    return jnp.where(
        jnp.asarray(age >= 30)[..., None],
        jnp.array([0.0, 1.0]),
        jnp.array([1.0, 0.0]),
    )


def next_uncertainty_phase_absorbing(uncertainty: DiscreteState) -> FloatND:
    return jnp.where(
        uncertainty == Uncertainty.low,
        jnp.array([1.0, 0.0]),
        jnp.array([0.0, 1.0]),
    )


def _uncond_income(n_points: int = 5) -> NormalIIDProcess:
    return NormalIIDProcess(
        n_points=n_points, gauss_hermite=False, mu=0.0, sigma=0.30, n_std=4.0
    )


def _cond_income(
    *, sigma_low: float, sigma_high: float, n_points: int = 5
) -> NormalIIDProcess:
    return NormalIIDProcess(
        n_points=n_points,
        gauss_hermite=False,
        mu=0.0,
        n_std=4.0,
        sigma=StateConditioned(
            on="uncertainty", by={"low": sigma_low, "high": sigma_high}
        ),
    )


def _cross_regime_alive(
    *,
    income_proc: NormalIIDProcess,
    uncertainty_law: Callable[..., FloatND],
    local_uncertainty: bool,
) -> Regime:
    """An alive regime with income `income_proc`; `uncertainty` local or model-level."""
    states = {
        "wealth": LinSpacedGrid(start=1.0, stop=30.0, n_points=6),
        "income": income_proc,
    }
    transitions = {"wealth": next_wealth}
    if local_uncertainty:
        states["uncertainty"] = DiscreteGrid(category_class=Uncertainty)
        transitions["uncertainty"] = StochasticTransition(func=uncertainty_law)
    return Regime(
        states=states,
        state_transitions=transitions,
        actions={"consumption": LinSpacedGrid(start=0.1, stop=5.0, n_points=7)},
        constraints={"wealth_constraint": wealth_constraint},
        functions={"utility": utility},
    )


def next_wealth_no_income(
    *, wealth: ContinuousState, consumption: ContinuousAction, interest_rate: float
) -> FloatND:
    """Wealth law for a regime that carries no income process."""
    return (1 + interest_rate) * (wealth - consumption)


def _cross_params() -> UserParams:
    return {
        "discount_factor": 0.95,
        "young": {"next_wealth": {"interest_rate": 0.03}},
        "old": {"next_wealth": {"interest_rate": 0.03}},
    }


def test_cross_regime_regime_local_conditioner_builds_and_solves() -> None:
    """A regime-local conditioner used only via a target's process counts as used.

    Source income is unconditioned, target income conditioned, and `uncertainty` has an
    age-only law, so the source reads it for nothing else. It is still a real input to
    `weight_old__next_income`, which is built into the source's Q.
    """
    young = _cross_regime_alive(
        income_proc=_uncond_income(),
        uncertainty_law=next_uncertainty_phase_age,
        local_uncertainty=True,
    )
    old = _cross_regime_alive(
        income_proc=_cond_income(sigma_low=0.05, sigma_high=0.30),
        uncertainty_law=next_uncertainty_phase_age,
        local_uncertainty=True,
    )
    gone = Regime(
        functions={"utility": lambda: 0.0},
    )
    model = Model(
        regimes={"young": young, "old": old, "gone": gone},
        regime_id_class=Phase,
        ages=AgeGrid(start=20, inclusive_stop=70, step="10Y"),
        fixed_params={},
        initial_nodes={20: "young"},
        edges=_PHASE_EDGES,
    )
    V = model.solve(params=_cross_params(), log_level="debug").values
    for leaf in _value_arrays(V):
        assert np.all(np.isfinite(np.asarray(leaf)))


def test_cross_regime_model_level_conditioner_survives_pruning() -> None:
    """A model-level conditioner used only via a reachable target's process survives.

    The pruner keeps it in every source reaching the process (young, old) and may prune
    it from the terminal `gone`, which reaches nothing. Pruning it from young would fail
    the solve for a missing DAG argument.
    """
    young = _cross_regime_alive(
        income_proc=_uncond_income(),
        uncertainty_law=next_uncertainty_phase_age,
        local_uncertainty=False,
    )
    old = _cross_regime_alive(
        income_proc=_cond_income(sigma_low=0.05, sigma_high=0.30),
        uncertainty_law=next_uncertainty_phase_age,
        local_uncertainty=False,
    )
    gone = Regime(
        functions={"utility": lambda: 0.0},
    )
    model = Model(
        regimes={"young": young, "old": old, "gone": gone},
        regime_id_class=Phase,
        ages=AgeGrid(start=20, inclusive_stop=70, step="10Y"),
        fixed_params={},
        states={"uncertainty": DiscreteGrid(category_class=Uncertainty)},
        state_transitions={
            "uncertainty": StochasticTransition(func=next_uncertainty_phase_age)
        },
        initial_nodes={20: "young"},
        edges=_PHASE_EDGES,
    )
    assert "uncertainty" not in model.pruned_variables["young"]  # source: reaches old
    assert "uncertainty" not in model.pruned_variables["old"]  # carries the process
    assert "uncertainty" in model.pruned_variables["gone"]  # terminal: reaches nothing
    V = model.solve(params=_cross_params(), log_level="debug").values
    for leaf in _value_arrays(V):
        assert np.all(np.isfinite(np.asarray(leaf)))


def test_cross_regime_draw_uses_the_target_spec_at_the_time_t_state() -> None:
    """A cross-regime draw reads the target's spec, indexed by the time-t state.

    Income is conditioned only in `old`, and `uncertainty` is absorbing so each agent
    keeps its starting value. Entering `old`, the draw uses old's per-category sigmas —
    the target's declaration — selected by the agent's uncertainty at t, so the spread
    must follow sigma_low / sigma_high rather than one common sigma.
    """
    sigma_low, sigma_high, n = 0.05, 0.30, 6000
    half = n // 2
    young = _cross_regime_alive(
        income_proc=_uncond_income(9),
        uncertainty_law=next_uncertainty_phase_absorbing,
        local_uncertainty=True,
    )
    old = _cross_regime_alive(
        income_proc=_cond_income(
            sigma_low=sigma_low, sigma_high=sigma_high, n_points=9
        ),
        uncertainty_law=next_uncertainty_phase_absorbing,
        local_uncertainty=True,
    )
    gone = Regime(
        functions={"utility": lambda: 0.0},
    )
    model = Model(
        regimes={"young": young, "old": old, "gone": gone},
        regime_id_class=Phase,
        ages=AgeGrid(start=20, inclusive_stop=70, step="10Y"),
        fixed_params={},
        initial_nodes={20: "young"},
        edges=_PHASE_EDGES,
    )
    result = model.simulate(
        params=_cross_params(),
        log_level="debug",
        initial_conditions={
            "wealth": jnp.full(n, 15.0),
            "income": jnp.zeros(n),
            "uncertainty": jnp.array(
                [Uncertainty.low] * half + [Uncertainty.high] * half
            ),
            "age": jnp.full(n, 20.0),
            "regime_id": jnp.array([Phase.young] * n),
        },
        seed=11,
    ).to_dataframe()
    drawn = result[(result["regime_name"] == "old") & result["income"].notna()]
    low = drawn[drawn["uncertainty"] == "low"]["income"].to_numpy()
    high = drawn[drawn["uncertainty"] == "high"]["income"].to_numpy()
    assert low.size > 100
    assert high.size > 100
    assert low.std() == pytest.approx(sigma_low, rel=0.15)
    assert high.std() == pytest.approx(sigma_high, rel=0.15)


def test_conditioned_process_the_source_lacks_is_rejected() -> None:
    """A conditioned process cannot be entered at its unconditional law.

    An ordinary IID draw does not depend on any current value, so a source that never
    carries it can still hand the target its unconditional row. A conditioned draw does
    depend on one — the time-t conditioning state — exactly as an AR(1) draw depends on
    the previous value, so entering it at the unconditional row would price every
    agent on the widest category. The source must carry the process, declare an entry
    law, or not reach the regime at all.
    """
    young = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=30.0, n_points=6),
            "uncertainty": DiscreteGrid(category_class=Uncertainty),
        },
        state_transitions={
            "wealth": next_wealth_no_income,
            "uncertainty": StochasticTransition(func=next_uncertainty_phase_absorbing),
        },
        actions={"consumption": LinSpacedGrid(start=0.1, stop=5.0, n_points=7)},
        constraints={"wealth_constraint": wealth_constraint},
        functions={"utility": utility},
    )
    old = _cross_regime_alive(
        income_proc=_cond_income(sigma_low=0.05, sigma_high=0.60),
        uncertainty_law=next_uncertainty_phase_absorbing,
        local_uncertainty=True,
    )
    gone = Regime(
        functions={"utility": lambda: 0.0},
    )
    with pytest.raises(ModelInitializationError, match="does not carry 'income'"):
        Model(
            regimes={"young": young, "old": old, "gone": gone},
            regime_id_class=Phase,
            ages=AgeGrid(start=20, inclusive_stop=70, step="10Y"),
            fixed_params={},
            initial_nodes={20: "young"},
            edges=_PHASE_EDGES,
        )


def test_conditioned_process_may_be_entered_with_an_explicit_law() -> None:
    """A source that declares where entrants land may still reach the process.

    Refusing the unconditional row does not refuse entry itself: an entry law names the
    physical value an entrant starts at, which needs no conditioning. From the next
    period on, the target carries the process and conditions it normally.
    """
    young = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=30.0, n_points=6),
            "uncertainty": DiscreteGrid(category_class=Uncertainty),
        },
        state_transitions={
            "wealth": next_wealth_no_income,
            "uncertainty": StochasticTransition(func=next_uncertainty_phase_absorbing),
            "income": {"old": lambda: jnp.array(0.0)},
        },
        actions={"consumption": LinSpacedGrid(start=0.1, stop=5.0, n_points=7)},
        constraints={"wealth_constraint": wealth_constraint},
        functions={"utility": utility},
    )
    old = _cross_regime_alive(
        income_proc=_cond_income(sigma_low=0.05, sigma_high=0.60),
        uncertainty_law=next_uncertainty_phase_absorbing,
        local_uncertainty=True,
    )
    gone = Regime(
        functions={"utility": lambda: 0.0},
    )
    model = Model(
        regimes={"young": young, "old": old, "gone": gone},
        regime_id_class=Phase,
        ages=AgeGrid(start=20, inclusive_stop=70, step="10Y"),
        fixed_params={},
        initial_nodes={20: "young"},
        edges=_PHASE_EDGES,
    )
    V = model.solve(params=_cross_params(), log_level="debug").values
    for leaf in _value_arrays(V):
        assert np.all(np.isfinite(np.asarray(leaf)))


@categorical(ordered=True)
class Education:
    low: ScalarInt
    middle: ScalarInt
    high: ScalarInt


@categorical(ordered=False)
class WorkRegimeId:
    working: ScalarInt
    dead: ScalarInt


_WAGE_LAW = {
    "low": {
        "mu": 0.10,
        "rho": 0.90,
        "p1": 0.8,
        "mu1": 0.0,
        "sigma1": 0.10,
        "mu2": -0.2,
        "sigma2": 0.40,
    },
    "middle": {
        "mu": 0.20,
        "rho": 0.93,
        "p1": 0.85,
        "mu1": 0.0,
        "sigma1": 0.08,
        "mu2": -0.2,
        "sigma2": 0.35,
    },
    "high": {
        "mu": 0.35,
        "rho": 0.95,
        "p1": 0.9,
        "mu1": 0.0,
        "sigma1": 0.07,
        "mu2": -0.1,
        "sigma2": 0.30,
    },
}


def _by_education(param: str) -> StateConditioned:
    return StateConditioned(
        on="education", by={edu: law[param] for edu, law in _WAGE_LAW.items()}
    )


def next_wealth_from_wage(
    *, wealth: ContinuousState, consumption: ContinuousAction, log_wage: ContinuousState
) -> ContinuousState:
    return wealth - consumption + jnp.exp(log_wage)


def utility_by_education(
    *, consumption: ContinuousAction, education: DiscreteState
) -> FloatND:
    return jnp.log(consumption) + 0.1 * education


def next_work_regime(*, period: Period, survival_prob: float) -> FloatND:
    survival = jnp.where(period <= 1, survival_prob, 0.0)
    return jnp.array([survival, 1 - survival])


def _education_model(
    log_wage_process: TauchenAR1Process | TauchenNormalMixtureAR1Process,
) -> Model:
    """A working/dead model whose log wage is a process next to fixed `education`.

    Three working ages: the wage law enters the first one's value through the
    second one's, which depends on the wage.
    """
    ages = AgeGrid(start=60, inclusive_stop=63, step="1Y")
    working = Regime(
        states={
            "education": DiscreteGrid(category_class=Education),
            "log_wage": log_wage_process,
            "wealth": LinSpacedGrid(start=1, stop=50, n_points=10),
        },
        state_transitions={
            "education": fixed_transition("education"),
            "wealth": next_wealth_from_wage,
        },
        actions={"consumption": LinSpacedGrid(start=1, stop=50, n_points=20)},
        constraints={"wealth_constraint": wealth_constraint},
        functions={"utility": utility_by_education},
    )
    return Model(
        regimes={
            "working": working,
            "dead": Regime(functions={"utility": lambda: 0.0}),
        },
        edges={
            "working": Transition(
                targets={
                    "working": ages.exact_values[:2],
                    "dead": ages.exact_values[:-1],
                },
                law=StochasticTransition(func=next_work_regime),
            )
        },
        ages=ages,
        regime_id_class=WorkRegimeId,
        initial_nodes={ages.exact_values[0]: "working"},
    )


_EDUCATION_PARAMS = {
    "working": {"discount_factor": 0.95},
    "edges": {"working": {"survival_prob": 0.9}},
}


def _working_values_by_education(
    log_wage_process: TauchenAR1Process | TauchenNormalMixtureAR1Process,
) -> dict[str, list[np.ndarray]]:
    """Solve and return, per education category, the working value of each period."""
    values = (
        _education_model(log_wage_process)
        .solve(params=_EDUCATION_PARAMS, log_level="off")
        .values
    )
    working = [
        np.asarray(values[t]["working"])
        for t in sorted(values)
        if "working" in values[t]
    ]
    # `education` is the only axis with three points.
    return {
        edu: [np.take(v, code, axis=v.shape.index(3)) for v in working]
        for code, edu in enumerate(("low", "middle", "high"))
    }


def _tauchen(
    *,
    mu: float | StateConditioned,
    rho: float | StateConditioned,
    sigma: float | StateConditioned,
) -> TauchenAR1Process:
    return TauchenAR1Process(
        n_points=5, gauss_hermite=False, n_std=2.0, mu=mu, rho=rho, sigma=sigma
    )


def _mixture(
    *,
    mu: float | StateConditioned,
    rho: float | StateConditioned,
    p1: float | StateConditioned,
    mu1: float | StateConditioned,
    sigma1: float | StateConditioned,
    mu2: float | StateConditioned,
    sigma2: float | StateConditioned,
) -> TauchenNormalMixtureAR1Process:
    return TauchenNormalMixtureAR1Process(
        n_points=5,
        n_std=2.0,
        mu=mu,
        rho=rho,
        p1=p1,
        mu1=mu1,
        sigma1=sigma1,
        mu2=mu2,
        sigma2=sigma2,
    )


@pytest.mark.parametrize(
    "conditioned",
    [("mu",), ("rho",), ("sigma",), ("mu", "rho", "sigma")],
    ids="-".join,
)
def test_conditioned_tauchen_solves_each_category_under_its_own_law(
    conditioned: tuple[str, ...],
) -> None:
    """Each category's value is the one under that category's law on the same nodes."""
    fixed = {"mu": 0.2, "rho": 0.9, "sigma": 0.3}
    field = {"mu": "mu", "rho": "rho", "sigma": "sigma1"}
    process = _tauchen(
        **fixed | {name: _by_education(field[name]) for name in conditioned}
    )
    got = _working_values_by_education(process)
    for edu, law in _WAGE_LAW.items():
        scalar = fixed | {name: law[field[name]] for name in conditioned}
        expected = _working_values_by_education(
            TauchenAR1Process.on_nodes(
                nodes=process.get_gridpoints(),
                mu=scalar["mu"],
                rho=scalar["rho"],
                sigma=scalar["sigma"],
            )
        )
        for got_period, expected_period in zip(got[edu], expected[edu], strict=True):
            np.testing.assert_allclose(
                got_period, expected_period, rtol=10.0**-DECIMAL_PRECISION
            )


def test_conditioned_mixture_component_solves_the_widest_category_under_its_law() -> (
    None
):
    """The category that places the nodes has the value of its unconditioned law."""
    got = _working_values_by_education(
        _mixture(**_WAGE_LAW["low"] | {"sigma1": _by_education("sigma1")})
    )
    expected = _working_values_by_education(_mixture(**_WAGE_LAW["low"]))
    for got_period, expected_period in zip(got["low"], expected["low"], strict=True):
        np.testing.assert_allclose(
            got_period, expected_period, rtol=10.0**-DECIMAL_PRECISION
        )


def test_mixture_conditioned_on_equal_values_solves_the_unconditioned_law() -> None:
    """Every parameter conditioned on one value per category is that scalar law."""
    law = _WAGE_LAW["middle"]
    got = _working_values_by_education(
        _mixture(
            **{
                name: StateConditioned(on="education", by=dict.fromkeys(_WAGE_LAW, v))
                for name, v in law.items()
            }
        )
    )
    expected = _working_values_by_education(_mixture(**law))
    for edu in _WAGE_LAW:
        for got_period, expected_period in zip(got[edu], expected[edu], strict=True):
            np.testing.assert_allclose(
                got_period, expected_period, rtol=10.0**-DECIMAL_PRECISION
            )


def test_mixture_conditioned_in_every_parameter_solves() -> None:
    """A mixture with every parameter conditioned solves to finite values."""
    got = _working_values_by_education(
        _mixture(**{name: _by_education(name) for name in _WAGE_LAW["low"]})
    )
    for periods in got.values():
        for values in periods:
            assert np.isfinite(values).all()


def test_simulated_ar1_follows_the_conditioned_intercept_and_persistence() -> None:
    """A draw's conditional mean is `mu + rho * y` at the category's own values."""
    n_per_education, start = 3000, 1.0
    n = 3 * n_per_education
    process = _tauchen(mu=_by_education("mu"), rho=_by_education("rho"), sigma=0.1)
    panel = (
        _education_model(process)
        .simulate(
            params=_EDUCATION_PARAMS,
            log_level="off",
            initial_conditions={
                "education": jnp.repeat(jnp.arange(3), n_per_education),
                "log_wage": jnp.full(n, start),
                "wealth": jnp.full(n, 20.0),
                "age": jnp.full(n, 60.0),
                "regime_id": jnp.full(n, WorkRegimeId.working),
            },
            seed=11,
        )
        .to_dataframe()
    )
    drawn = panel[(panel["age"] == 61) & panel["log_wage"].notna()]
    for edu, law in _WAGE_LAW.items():
        wages = drawn[drawn["education"] == edu]["log_wage"].to_numpy()
        assert wages.size > 1000
        # Standard error 0.1 / sqrt(2700); the categories' means are 0.1 apart.
        assert wages.mean() == pytest.approx(law["mu"] + law["rho"] * start, abs=0.01)


def test_conditioned_parameter_under_gauss_hermite_is_rejected() -> None:
    """Gauss-Hermite nodes belong to one law, so no parameter can be conditioned."""
    process = TauchenAR1Process(
        n_points=5, gauss_hermite=True, mu=_by_education("mu"), rho=0.9, sigma=0.1
    )
    with pytest.raises(ModelInitializationError, match="Gauss-Hermite"):
        _education_model(process)
