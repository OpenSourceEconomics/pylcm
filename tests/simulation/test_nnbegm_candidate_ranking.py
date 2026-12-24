"""Canonical ranking of the published NNBEGM replay bank."""

import dataclasses
import functools
from collections.abc import Callable
from fractions import Fraction
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from jax._src.interpreters.batching import BatchTracer

from _lcm.egm.outer_inversion import DeclaredOuterInverse
from _lcm.egm.outer_replay_capability import OuterReplayCapability
from _lcm.egm.published_policy import NNBEGMSimPolicy
from _lcm.engine import NNBEGMPolicyRead, Regime
from _lcm.simulation import compile as simulation_compile
from _lcm.simulation import simulate as simulation_module
from _lcm.simulation.simulate import _replay_nnbegm_candidates
from _lcm.solution.feasibility import BoundedResult
from _lcm.typing import EconFunctionArg
from lcm import ExecutionConfig, LinSpacedGrid
from lcm.exceptions import RegimeInitializationError
from lcm.solver_api import SIMULATION_POLICY
from lcm.typing import BoolND, ContinuousAction, ContinuousState, FloatND, RegimeName
from tests.conftest import assert_agrees_to_ulp
from tests.simulation.test_finite_replay_payload_transport import (
    CandidateBank,
    RankedBank,
    _RecordingRuntime,
)
from tests.test_models import n_nbegm_toy as toy
from tests.test_models.n_nbegm_toy import RegimeId

_PARAMS = {"discount_factor": 0.95}


def _state_dependent_affine_outer_target(
    *,
    illiquid: ContinuousState,
    illiquid_investment: ContinuousAction,
) -> ContinuousAction:
    """Map the outer action affinely with a slope that varies by state."""
    return illiquid + (1.0 + 0.1 * illiquid) * illiquid_investment


def _simulate_rows(
    *, wealth: np.ndarray, illiquid: np.ndarray, agent_batch_size: int = 0
) -> pd.DataFrame:
    n_agents = len(wealth)
    result = toy.build_model(
        variant="n_nbegm",
        n_periods=2,
        execution_config=ExecutionConfig(
            axis_widths={} if agent_batch_size == 0 else {"agent": agent_batch_size}
        ),
    ).simulate(
        params=_PARAMS,
        initial_conditions={
            "wealth": jnp.asarray(wealth),
            "illiquid": jnp.asarray(illiquid),
            "age": jnp.full(n_agents, 20.0),
            "regime_id": jnp.full(n_agents, RegimeId.alive, dtype=jnp.int32),
        },
        log_level="debug",
        seed=17,
    )
    return (
        result.to_dataframe()
        .query("regime_name == 'alive' and period == 0")
        .sort_index()
    )


def test_public_replay_ranks_the_bank_by_its_published_values() -> None:
    """The pinned off-grid witness emits the candidate its published value ranks.

    Keeper plus the declared OUTER_GRID are the complete represented bank. The
    interpolated published values choose target 20/7 at this state, although
    canonical Q at the reconstructed actions would prefer 30/7: the replay
    reads the solved policy and does not re-rank it.
    """
    row = _simulate_rows(
        wealth=np.array([1.0467]),
        illiquid=np.array([2.04]),
    ).iloc[0]

    target = float(row["illiquid"] + row["illiquid_investment"])
    is_fp32 = jnp.asarray(0.0).dtype == jnp.float32
    np.testing.assert_allclose(
        target,
        20.0 / 7.0,
        rtol=0.0,
        atol=3e-5 if is_fp32 else 3e-10,
    )


def test_a_state_dependent_outer_slope_is_refused_where_it_is_declared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slope that varies by state has no single coefficient, so it is refused.

    N-NB-EGM recovers the outer action by dividing the declared map's
    coefficient out of the retained target. That division is exact only for a
    constant power-of-two coefficient; a coefficient that varies by state
    rounds, and a rounded action reaches a stock away from the node the solve
    ranked. The refusal names the map and how to declare one that inverts,
    rather than publishing a policy whose replay silently disagrees.
    """
    monkeypatch.setattr(toy, "new_illiquid", _state_dependent_affine_outer_target)
    model = toy.build_model(variant="n_nbegm", n_periods=2)

    with pytest.raises(RegimeInitializationError) as refusal:
        model.solve(params=_PARAMS, log_level="debug")

    message = str(refusal.value)
    assert "illiquid_investment" in message
    assert "affine" in message


def _constant_surfaces(values: list[float]) -> jnp.ndarray:
    working_dtype = jnp.asarray(0.0).dtype
    return jnp.repeat(
        jnp.asarray(values, dtype=working_dtype)[:, None], repeats=2, axis=1
    )


@functools.cache
def _synthetic_regime_template() -> Regime:
    model = toy.build_model(variant="n_nbegm", n_periods=2)
    return model._regimes["alive"]


def _synthetic_replay(
    *,
    inner: list[float],
    outer: list[float],
    marker: list[float],
    q_and_f: Callable[..., tuple[jax.Array, jax.Array]],
    state: jnp.ndarray | None = None,
    discrete_codes: list[list[int]] | None = None,
) -> tuple[frozendict[str, jnp.ndarray], jnp.ndarray]:
    """Run the real replay reduction on constant synthetic candidate surfaces."""
    if state is None:
        state = jnp.array([0.37])
    discrete_names = ("choice",) if discrete_codes is not None else ()
    candidate_codes = (
        ()
        if discrete_codes is None
        else tuple(tuple(int(code) for code in row) for row in discrete_codes)
    )
    code_domains = frozendict(
        {}
        if discrete_codes is None
        else {
            "choice": tuple(sorted({int(row[0]) for row in discrete_codes})),
        }
    )
    policy = NNBEGMSimPolicy(
        candidate_inner_action=_constant_surfaces(inner),
        candidate_outer_target=_constant_surfaces(outer),
        candidate_value=_constant_surfaces(marker),
        outer_grid_values=jnp.asarray(outer, dtype=jnp.asarray(0.0).dtype),
        candidate_discrete_actions=(
            None
            if discrete_codes is None
            else jnp.asarray(discrete_codes, dtype=jnp.int32)
        ),
        state_names=("state",),
        inner_action_name="inner",
        outer_action_name="outer",
        n_keeper_candidates=0,
        # The domain the fixture declares below: replay now reads it off the
        # published capability rather than re-deriving it from the regime.
        replay_capability=OuterReplayCapability(
            inverse=DeclaredOuterInverse(coefficient=Fraction(1), low=0.0, high=200.0),
            undeclared_functions=(),
            unbindable_functions=(),
            unavailable_keeper_states=(),
            unaddressable_passive_states=(),
            unaddressable_discrete_actions=(),
        ),
        discrete_action_names=discrete_names,
    )

    def outer_target(*, outer: jax.Array) -> frozendict[str, jax.Array]:
        return frozendict({"outer_target": outer})

    def ample_resources(state: jax.Array) -> jax.Array:
        return state + 1000.0

    template = _synthetic_regime_template()
    regime = dataclasses.replace(
        template,
        simulation=dataclasses.replace(
            template.simulation,
            grids=frozendict(
                {
                    "state": LinSpacedGrid(start=0.0, stop=1.0, n_points=2),
                    # Declared wide enough to contain every outer target these
                    # stubs use as a candidate marker: replay drops a candidate
                    # whose recovered stock leaves the outer state's domain, so
                    # a fixture must declare a domain its own targets fit in.
                    "outer_state": LinSpacedGrid(start=0.0, stop=200.0, n_points=2),
                }
            ),
            Q_and_F=frozendict({0: q_and_f}),
            # The synthetic bank carries no constraints of the toy it borrows from.
            constraint_order=(),
            feasibility_pools_by_period=frozendict(
                {0: (frozendict({"resources": ample_resources}), frozendict({}))}
            ),
            egm_policy_read=NNBEGMPolicyRead(
                outer_target_function_by_period=frozendict({0: outer_target}),
                outer_post_decision="outer_target",
                outer_no_adjustment_target=None,
                outer_state_name="outer_state",
                inner_action_name="inner",
                outer_action_name="outer",
                state_names=("state",),
                state_axis_lengths_by_period=frozendict({0: (2,)}),
                row_discrete_state_names=(),
                row_passive_state_names=(),
                row_axis_lengths_by_period=frozendict({0: ()}),
                discrete_action_names=discrete_names,
                discrete_action_code_domains=code_domains,
                candidate_discrete_action_codes=candidate_codes,
                candidate_count=len(inner),
                float_dtype=str(jnp.asarray(0.0).dtype),
                integer_dtype=str(jnp.asarray(0, dtype=jnp.int32).dtype),
                outer_grid_values=tuple(float(value) for value in outer),
                n_keeper_candidates=0,
                outer_state_domain_by_period=frozendict({0: (0.0, 200.0)}),
                resources_target="resources",
                savings_lower_bound=0.0,
            ),
        ),
    )
    states = frozendict({"state": jnp.asarray(state)})
    return _replay_nnbegm_candidates(
        optimal_actions=frozendict({}),
        regime=regime,
        sim_policy=policy,
        states=frozendict(
            {**states, "outer_state": jnp.zeros_like(jnp.asarray(state))}
        ),
        flat_params=frozendict({}),
        period=0,
        age=jnp.int32(20),
        canonical_states=states,
        action_names=("inner", "outer", *discrete_names),
        next_regime_to_V_arr=frozendict({}),
    )


def _q_equal_to_outer(
    *,
    inner: jax.Array,
    outer: jax.Array,
    state: jax.Array,
    next_regime_to_V_arr: frozendict[RegimeName, jax.Array],
    period: int,
    age: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Canonical Q that reports the outer action, feasible everywhere."""
    del inner, state, next_regime_to_V_arr, period, age
    return outer, jnp.ones_like(outer, dtype=bool)


def test_published_value_ranks_and_canonical_q_reports_the_winner() -> None:
    """The highest published value wins; canonical Q supplies only its value.

    Canonical Q here would prefer the last candidate; it is never consulted
    for the ranking. A candidate with a non-finite published value is not live.
    """
    actions, value = _synthetic_replay(
        inner=[0, 1, 2, 3],
        outer=[100, 101, 102, 103],
        marker=[0, 5, 1, np.nan],
        q_and_f=_q_equal_to_outer,
    )

    np.testing.assert_array_equal(np.asarray(actions["inner"]), [1.0])
    np.testing.assert_array_equal(np.asarray(actions["outer"]), [101.0])
    np.testing.assert_array_equal(np.asarray(value), [101.0])


@pytest.mark.parametrize(
    ("q_value", "feasible"),
    [(1.0, False), (np.nan, True), (np.inf, True), (-np.inf, True)],
)
def test_a_winner_canonical_q_rejects_publishes_no_action(
    *, q_value: float, feasible: bool
) -> None:
    """An infeasible or non-finitely scored winner fails closed, not to a runner-up."""

    def q_and_f(
        *,
        inner: jax.Array,
        outer: jax.Array,
        state: jax.Array,
        next_regime_to_V_arr: frozendict[RegimeName, jax.Array],
        period: int,
        age: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        del outer, state, next_regime_to_V_arr, period, age
        winner = inner == 1
        return (
            jnp.where(winner, q_value, 2.0),
            jnp.where(winner, feasible, jnp.ones_like(winner)),
        )

    actions, value = _synthetic_replay(
        inner=[0, 1, 2],
        outer=[100, 101, 102],
        marker=[0, 5, 1],
        q_and_f=q_and_f,
    )

    assert np.all(np.isnan(np.asarray(actions["inner"])))
    assert np.all(np.isnan(np.asarray(actions["outer"])))
    np.testing.assert_array_equal(np.asarray(value), [-np.inf])


def test_strict_winner_is_permutation_invariant_and_exact_ties_are_first() -> None:
    """Strict published rankings survive reordering; exact ties take row order."""
    base_actions, base_value = _synthetic_replay(
        inner=[10, 20, 30],
        outer=[1, 4, 2],
        marker=[1, 4, 2],
        q_and_f=_q_equal_to_outer,
    )
    permuted_actions, permuted_value = _synthetic_replay(
        inner=[30, 10, 20],
        outer=[2, 1, 4],
        marker=[2, 1, 4],
        q_and_f=_q_equal_to_outer,
    )
    np.testing.assert_array_equal(np.asarray(base_actions["inner"]), [20.0])
    np.testing.assert_array_equal(np.asarray(permuted_actions["inner"]), [20.0])
    np.testing.assert_array_equal(np.asarray(base_value), [4.0])
    np.testing.assert_array_equal(np.asarray(permuted_value), [4.0])

    tied_actions, tied_value = _synthetic_replay(
        inner=[11, 22],
        outer=[3, 4],
        marker=[7, 7],
        q_and_f=_q_equal_to_outer,
    )
    np.testing.assert_array_equal(np.asarray(tied_actions["inner"]), [11.0])
    np.testing.assert_array_equal(np.asarray(tied_actions["outer"]), [3.0])
    np.testing.assert_array_equal(np.asarray(tied_value), [3.0])


def test_discrete_times_outer_bank_emits_the_winner_complete_tuple() -> None:
    """The winner's exact discrete code travels with its inner and outer actions."""

    def q_and_f(
        *,
        inner: jax.Array,
        outer: jax.Array,
        choice: jax.Array,
        state: jax.Array,
        next_regime_to_V_arr: frozendict[RegimeName, jax.Array],
        period: int,
        age: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        del inner, state, next_regime_to_V_arr, period, age
        return 10.0 * outer + choice, jnp.ones_like(outer, dtype=bool)

    actions, value = _synthetic_replay(
        inner=[1, 2, 3, 4],
        outer=[0, 0, 1, 1],
        marker=[70, 80, 90, 100],
        discrete_codes=[[0], [1], [0], [1]],
        q_and_f=q_and_f,
    )
    np.testing.assert_array_equal(np.asarray(actions["inner"]), [4.0])
    np.testing.assert_array_equal(np.asarray(actions["outer"]), [1.0])
    np.testing.assert_array_equal(np.asarray(actions["choice"]), [1])
    np.testing.assert_array_equal(np.asarray(value), [11.0])

    tied_actions, _ = _synthetic_replay(
        inner=[1, 2, 3, 4],
        outer=[0, 0, 1, 1],
        marker=[7, 7, 7, 7],
        discrete_codes=[[0], [1], [0], [1]],
        q_and_f=q_and_f,
    )
    np.testing.assert_array_equal(np.asarray(tied_actions["inner"]), [1.0])
    np.testing.assert_array_equal(np.asarray(tied_actions["choice"]), [0])


def test_empty_valid_set_and_out_of_support_fail_closed() -> None:
    """No foreign fallback replaces the existing NaN/-1/-inf sentinels."""

    def q_and_f(
        *,
        inner: jax.Array,
        outer: jax.Array,
        choice: jax.Array,
        state: jax.Array,
        next_regime_to_V_arr: frozendict[RegimeName, jax.Array],
        period: int,
        age: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        del outer, choice, state, next_regime_to_V_arr, period, age
        value = jnp.where(inner == 1, jnp.nan, jnp.inf)
        return value, jnp.ones_like(inner, dtype=bool)

    actions, value = _synthetic_replay(
        inner=[1, 2],
        outer=[3, 4],
        marker=[0, 0],
        discrete_codes=[[0], [1]],
        q_and_f=q_and_f,
        state=jnp.array([0.5, 1.5]),
    )
    assert np.all(np.isnan(np.asarray(actions["inner"])))
    assert np.all(np.isnan(np.asarray(actions["outer"])))
    np.testing.assert_array_equal(np.asarray(actions["choice"]), [-1, -1])
    np.testing.assert_array_equal(np.asarray(value), [-np.inf, -np.inf])


def _literal_bracket(*, points: np.ndarray, query: float) -> tuple[int, float]:
    """Return the enclosing cell and literal linear weight for an in-grid query."""
    assert points[0] <= query <= points[-1]
    left = int(np.searchsorted(points, query, side="right") - 1)
    left = min(max(left, 0), len(points) - 2)
    weight = (query - points[left]) / (points[left + 1] - points[left])
    return left, float(weight)


def _literal_bilinear(
    *,
    surface: np.ndarray,
    wealth: float | np.ndarray,
    illiquid: float,
    wealth_grid: np.ndarray,
    illiquid_grid: np.ndarray,
) -> float | np.ndarray:
    """Independent scalar/vector bilinear interpolation with no production calls."""
    wealth_arr = np.asarray(wealth, dtype=float)
    flat = wealth_arr.reshape(-1)
    iy, ty = _literal_bracket(points=illiquid_grid, query=illiquid)
    assert np.all((wealth_grid[0] <= flat) & (flat <= wealth_grid[-1]))
    ix = np.searchsorted(wealth_grid, flat, side="right") - 1
    ix = np.clip(ix, 0, len(wealth_grid) - 2)
    tx = (flat - wealth_grid[ix]) / (wealth_grid[ix + 1] - wealth_grid[ix])
    out = (
        (1.0 - tx) * (1.0 - ty) * surface[ix, iy]
        + tx * (1.0 - ty) * surface[ix + 1, iy]
        + (1.0 - tx) * ty * surface[ix, iy + 1]
        + tx * ty * surface[ix + 1, iy + 1]
    )
    reshaped = out.reshape(wealth_arr.shape)
    return float(reshaped) if reshaped.ndim == 0 else reshaped


@functools.cache
def _public_bank_data() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Solve once and expose immutable arrays as data to the independent oracle."""
    model = toy.build_model(variant="n_nbegm", n_periods=2)
    values = model.solve(
        params=_PARAMS,
        log_level="debug",
    )
    policies = values.replay_artifacts.project(SIMULATION_POLICY)
    policy = policies[0]["alive"]
    assert isinstance(policy, NNBEGMSimPolicy)
    assert policy.state_names == ("wealth", "illiquid")
    return (
        np.asarray(policy.candidate_inner_action),
        np.asarray(policy.candidate_outer_target),
        np.asarray(policy.candidate_value),
        np.asarray(values.values[1]["dead"])[..., 0],
        np.asarray(toy.WEALTH_GRID.to_jax()),
        np.asarray(toy.ILLIQUID_GRID.to_jax()),
    )


def _scalar_bank_oracle(*, wealth: float, illiquid: float) -> dict[str, float | int]:
    """Literal candidate reconstruction, published-value strict max, toy Q."""
    inner_bank, target_bank, marker_bank, terminal_v, wealth_grid, illiquid_grid = (
        _public_bank_data()
    )
    best: dict[str, float | int] | None = None
    for index in range(inner_bank.shape[0]):
        consumption = cast(
            "float",
            _literal_bilinear(
                surface=inner_bank[index],
                wealth=wealth,
                illiquid=illiquid,
                wealth_grid=wealth_grid,
                illiquid_grid=illiquid_grid,
            ),
        )
        target = cast(
            "float",
            _literal_bilinear(
                surface=target_bank[index],
                wealth=wealth,
                illiquid=illiquid,
                wealth_grid=wealth_grid,
                illiquid_grid=illiquid_grid,
            ),
        )
        investment = target - illiquid
        marker = cast(
            "float",
            _literal_bilinear(
                surface=marker_bank[index],
                wealth=wealth,
                illiquid=illiquid,
                wealth_grid=wealth_grid,
                illiquid_grid=illiquid_grid,
            ),
        )
        if not (
            np.isfinite(consumption)
            and np.isfinite(investment)
            and np.isfinite(marker)
            and illiquid_grid[0] <= target <= illiquid_grid[-1]
        ):
            continue
        if best is not None and marker <= float(best["marker"]):
            continue
        resources = wealth + toy.LABOUR_INCOME - investment
        next_wealth = (1.0 + toy.LIQUID_RATE) * (resources - consumption)
        continuation = cast(
            "float",
            _literal_bilinear(
                surface=terminal_v,
                wealth=next_wealth,
                illiquid=target,
                wealth_grid=wealth_grid,
                illiquid_grid=illiquid_grid,
            ),
        )
        best = {
            "index": index,
            "marker": marker,
            "consumption": consumption,
            "investment": investment,
            "target": target,
            "value": -1.0 / consumption + _PARAMS["discount_factor"] * continuation,
        }
    assert best is not None
    return best


def _dense_conditional_oracle(*, wealth: float, illiquid: float) -> dict[str, float]:
    """Dense feasible-consumption search conditional on each outer target."""
    _, _, _, terminal_v, wealth_grid, illiquid_grid = _public_bank_data()
    best: dict[str, float] | None = None
    targets = [illiquid, *np.asarray(toy.OUTER_GRID.to_jax(), dtype=float)]
    for target in targets:
        investment = target - illiquid
        resources = wealth + toy.LABOUR_INCOME - investment
        if resources <= 0.0:
            continue
        consumptions = np.linspace(1e-6, resources, 20_001)
        next_wealth = (1.0 + toy.LIQUID_RATE) * (resources - consumptions)
        inside = (next_wealth >= wealth_grid[0]) & (next_wealth <= wealth_grid[-1])
        if not np.any(inside):
            continue
        feasible_consumption = consumptions[inside]
        continuation = _literal_bilinear(
            surface=terminal_v,
            wealth=next_wealth[inside],
            illiquid=float(target),
            wealth_grid=wealth_grid,
            illiquid_grid=illiquid_grid,
        )
        q = -1.0 / feasible_consumption + _PARAMS["discount_factor"] * continuation
        position = int(np.argmax(q))
        candidate = {
            "target": float(target),
            "consumption": float(feasible_consumption[position]),
            "value": float(q[position]),
        }
        if best is None or candidate["value"] > best["value"]:
            best = candidate
    assert best is not None
    return best


def test_scalar_bank_oracle_matches_public_replay_on_off_grid_mutations() -> None:
    """Independent scalar reconstruction agrees on the winner, actions and its Q."""
    wealth = np.array([1.0467, 0.83, 1.37, 2.21, 3.42, 4.73])
    illiquid = np.array([2.04, 1.31, 2.63, 3.79, 5.27, 7.41])
    rows = _simulate_rows(wealth=wealth, illiquid=illiquid)

    for row, current_wealth, current_illiquid in zip(
        rows.to_dict(orient="records"), wealth, illiquid, strict=True
    ):
        oracle = _scalar_bank_oracle(
            wealth=float(current_wealth), illiquid=float(current_illiquid)
        )
        target = float(row["illiquid"] + row["illiquid_investment"])
        is_fp32 = jnp.asarray(0.0).dtype == jnp.float32
        atol = 5e-5 if is_fp32 else 5e-10
        np.testing.assert_allclose(target, oracle["target"], rtol=0.0, atol=atol)
        np.testing.assert_allclose(
            row["consumption"],
            oracle["consumption"],
            rtol=0.0,
            atol=2e-4 if is_fp32 else 2e-9,
        )
        np.testing.assert_allclose(
            row["value"],
            oracle["value"],
            rtol=0.0,
            atol=2e-3 if is_fp32 else 2e-8,
        )

    dense = _dense_conditional_oracle(wealth=1.0467, illiquid=2.04)
    np.testing.assert_allclose(dense["target"], 30.0 / 7.0, rtol=0.0, atol=3e-7)
    np.testing.assert_allclose(dense["consumption"], 0.7768, rtol=0.0, atol=2e-3)
    np.testing.assert_allclose(dense["value"], -18.0981, rtol=0.0, atol=2e-3)


def _recorded_bank_and_owners(
    runtime: _RecordingRuntime,
) -> tuple[tuple[np.ndarray, ...], tuple[tuple[int, ...], ...]]:
    """Read actual stage boundaries and every matching selected-bank position."""
    prepared = [
        cast("CandidateBank", call.result)
        for call in runtime.calls
        if call.program.name == "simulate_policy_prepare"
    ]
    ranked = [
        cast("RankedBank", call.result)
        for call in runtime.calls
        if call.program.name == "simulate_policy_rank"
    ]
    assert len(prepared) == len(ranked)
    bank = tuple(
        np.concatenate([np.asarray(value[i]) for value in prepared])[:7]
        for i in range(4)
    )
    consumption = np.concatenate(
        [np.asarray(value[0]["consumption"]) for value in ranked]
    )[:7]
    outer_action = np.concatenate(
        [np.asarray(value[0]["illiquid_investment"]) for value in ranked]
    )[:7]
    matching = (bank[0] == consumption[:, None]) & (bank[1] == outer_action[:, None])
    owners = tuple(tuple(np.flatnonzero(row).tolist()) for row in matching)
    assert all(owners)
    runtime.calls.clear()
    return bank, owners


def test_candidate_ranking_is_invariant_to_agent_batching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunk widths preserve bank identity and bound emitted floating-point levels."""
    wealth = np.array([1.0467, 0.83, 1.37, 2.21, 3.42, 4.73, 7.11])
    illiquid = np.array([2.04, 1.31, 2.63, 3.79, 5.27, 7.41, 10.13])
    monkeypatch.setattr(simulation_compile, "SimulationRuntime", _RecordingRuntime)
    monkeypatch.setattr(_RecordingRuntime, "instances", [])
    width_models = {
        width: toy.build_model(
            variant="n_nbegm",
            n_periods=2,
            # Unbudgeted: the recorder is read from the executor cached per agent
            # width, which a budget replaces with one keyed by the padded population.
            execution_config=ExecutionConfig(
                axis_widths={"agent": width}, device_memory_bytes=None
            ),
        )
        for width in (7, 3, 1)
    }
    # In-memory results belong to their model instance; each arm owns its solve.
    solutions = {
        width: width_model.solve(params=_PARAMS, log_level="off")
        for width, width_model in width_models.items()
    }
    for scale, shift in ((1.0, 0.0), (1.0, 0.25), (1.25, 0.0)):
        initial = {
            "wealth": wealth * scale + shift,
            "illiquid": illiquid * scale + shift,
            "age": np.full(7, 20.0),
            "regime_id": np.zeros(7, dtype=np.int32),
        }
        observations = {}
        for width, width_model in width_models.items():
            for instance in _RecordingRuntime.instances:
                instance.calls.clear()
            result = width_model.simulate(
                params=_PARAMS,
                solution=solutions[width],
                initial_conditions=initial,
                log_level="off",
                seed=17,
            )
            frame = (
                result.to_dataframe()
                .query("regime_name == 'alive' and period == 0")
                .sort_index()
            )
            (runtime,) = (
                instance for instance in _RecordingRuntime.instances if instance.calls
            )
            bank, owners = _recorded_bank_and_owners(runtime)
            observations[width] = (frame, bank, owners)
        whole, whole_bank, whole_owners = observations[7]
        whole_target = (
            whole["illiquid"].to_numpy() + whole["illiquid_investment"].to_numpy()
        )
        for width in (3, 1):
            chunked, chunked_bank, owners = observations[width]
            assert owners == whole_owners
            for index in (1, 3):
                np.testing.assert_array_equal(whole_bank[index], chunked_bank[index])
            for expected, got in zip(whole_bank, chunked_bank, strict=True):
                np.testing.assert_array_equal(np.isfinite(expected), np.isfinite(got))
            np.testing.assert_array_equal(
                whole_target,
                chunked["illiquid"].to_numpy()
                + chunked["illiquid_investment"].to_numpy(),
            )
            np.testing.assert_array_equal(
                whole["illiquid_investment"].to_numpy(),
                chunked["illiquid_investment"].to_numpy(),
            )
            # Transformed division rounds continuous coordinates differently. Even
            # eager replay has this width dependence; candidate identities and
            # masks above remain exact while only emitted levels receive ULP room.
            for column in ("consumption", "value"):
                expected, got = whole[column].to_numpy(), chunked[column].to_numpy()
                assert expected.dtype == got.dtype == np.dtype(jnp.asarray(0.0).dtype)
                np.testing.assert_array_equal(np.isfinite(expected), np.isfinite(got))
                assert_agrees_to_ulp(got=got, expected=expected, n_ulp=8)


def test_a_bank_with_every_candidate_dropped_emits_no_winner() -> None:
    """When the solve dropped every candidate, replay publishes no action.

    A dropped candidate carries `nan` in the published value surface. With the
    whole bank dropped, every objective is masked to `-inf` and `argmax` over
    them returns index 0 by convention -- so a reduction that trusted the argmax
    would emit candidate zero as the winner, an action the solve never
    represented. The fail-closed sentinels must survive instead.

    This is a different input path from an all-invalid objective: there the
    candidates are represented and score badly, here they were never
    represented at all.
    """

    def q_and_f(
        *,
        inner: jax.Array,
        outer: jax.Array,
        state: jax.Array,
        next_regime_to_V_arr: frozendict[RegimeName, jax.Array],
        period: int,
        age: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        del outer, state, next_regime_to_V_arr, period, age
        return jnp.ones_like(inner), jnp.ones_like(inner, dtype=bool)

    actions, value = _synthetic_replay(
        inner=[1.0, 2.0, 3.0],
        outer=[10.0, 20.0, 30.0],
        marker=[np.nan, np.nan, np.nan],
        q_and_f=q_and_f,
    )

    assert np.all(np.isnan(np.asarray(actions["inner"])))
    assert np.all(np.isnan(np.asarray(actions["outer"])))
    np.testing.assert_array_equal(np.asarray(value), [-np.inf])


def _batch_depth(value: jax.Array) -> int:
    """Count the `vmap` axes a traced value carries."""
    depth = 0
    while isinstance(value, BatchTracer):
        depth += 1
        value = value.val
    return depth


def _record_canonical_q_batching(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[int, int, int]]:
    """Spy canonical Q; record (action depth, state depth, period) per call."""
    original = simulation_module._evaluate_canonical_Q_at_actions
    calls: list[tuple[int, int, int]] = []

    def spy(
        **kwargs: Any,  # noqa: PAN002 - forwards any call
    ) -> tuple[FloatND, BoolND] | BoundedResult[tuple[FloatND, BoolND]]:
        calls.append(
            (
                max(map(_batch_depth, jax.tree.leaves(kwargs["candidate_actions"]))),
                max(map(_batch_depth, jax.tree.leaves(kwargs["canonical_states"]))),
                kwargs["period"],
            )
        )
        return original(**kwargs)

    monkeypatch.setattr(simulation_module, "_evaluate_canonical_Q_at_actions", spy)
    return calls


def test_finite_replay_scores_canonical_q_once_on_the_read_winner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canonical Q scores the winning candidate only, never the whole bank.

    The published candidate values choose the winner; canonical Q then reports
    the value of that one action tuple. An action argument batched over an axis
    the states do not carry would be the candidate bank.
    """
    calls = _record_canonical_q_batching(monkeypatch)
    _simulate_rows(wealth=np.array([1.0467, 9.3]), illiquid=np.array([2.04, 7.7]))
    assert calls
    assert all(actions == states for actions, states, _ in calls), calls


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_public_nnbegm_factory_publishes_immutable_forward_inputs(
    *,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real factory retains frozen maps and preserves the public scalar oracle.

    Observe only host metadata from actual factory-produced objects, avoiding
    retention of traced/device arrays. Every bind delegates to the original
    implementation. The existing public test supplies six distinct off-grid
    states and compares candidate target, consumption and value with a literal
    scalar reconstruction of the represented candidate bank.
    """
    forward_type = simulation_module._NNBEGMOuterForward
    original_bind = forward_type.bind
    observed: list[tuple[bool, bool, int, int]] = []

    # keyword-only-exempt: library-callback=monkeypatch.bind
    def observe_bind(
        self: simulation_module._NNBEGMOuterForward,
        *,
        outer_action: FloatND,
    ) -> frozendict[str, EconFunctionArg]:
        state_frozen = type(self.state_inputs) is frozendict
        discrete_frozen = type(self.discrete_inputs) is frozendict
        observed.append(
            (
                state_frozen,
                discrete_frozen,
                len(self.state_inputs),
                len(self.discrete_inputs),
            )
        )
        return original_bind(self, outer_action=outer_action)

    monkeypatch.setattr(forward_type, "bind", observe_bind)

    # This calls ordinary Model.simulate and its independent scalar bank oracle;
    # it neither injects a policy nor relaxes the existing numerical tolerances.
    test_scalar_bank_oracle_matches_public_replay_on_off_grid_mutations()

    assert observed, "The public replay must exercise the real forward factory."
    assert any(state_count >= 2 for _, _, state_count, _ in observed)
    assert all(state_frozen for state_frozen, _, _, _ in observed), (
        "The factory retained mutable per-agent state inputs."
    )
    assert all(discrete_frozen for _, discrete_frozen, _, _ in observed), (
        "The factory retained mutable candidate discrete-action inputs."
    )
