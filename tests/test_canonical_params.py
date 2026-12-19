"""Canonical params: the target level is a genuine tree level.

Per-target transition parameters live under nested template paths
`template[regime][target][transition_func][param]` — the target is a regime
name, not a mangled `to_<target>_…` prefix — mirroring the canonical
transition bundles, so param qnames parallel engine function qnames.
"""

from typing import Unpack, cast

import jax.numpy as jnp
import pytest

from _lcm.params.edges import edge_params
from lcm import (
    AgeGrid,
    AgeRange,
    ByAge,
    LinSpacedGrid,
    Model,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import InvalidParamsError
from lcm.regime import Regime as UserRegime
from lcm.regime import RegimeReplacement
from lcm.transition import TransitionLaw
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    FloatND,
    RegimeName,
    ScalarInt,
    UserFacingRegimeParamsTemplate,
)


@categorical(ordered=False)
class _RegimeId:
    work: ScalarInt
    retired: ScalarInt
    dead: ScalarInt


def _utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _next_wealth_taxed(
    *, wealth: ContinuousState, consumption: ContinuousAction, exit_tax: float
) -> ContinuousState:
    return (wealth - consumption) * (1.0 - exit_tax)


def _prob_dead(*, age: float, hazard: float) -> FloatND:
    return jnp.clip(hazard * age, 0.0, 1.0)


def _prob_retired(*, age: float, hazard: float) -> FloatND:
    return 1.0 - _prob_dead(age=age, hazard=hazard)


_WORK_LAW = ByAge(
    cases={
        AgeRange(exclusive_stop=2): {
            "retired": StochasticTransition(func=_prob_retired),
            "dead": StochasticTransition(func=_prob_dead),
        }
    }
)


def _edges(
    *, work_law: TransitionLaw = _WORK_LAW
) -> dict[RegimeName, Transition | dict[RegimeName, tuple[int, ...]]]:
    return {
        "work": Transition(targets={"retired": (0, 1), "dead": (0, 1)}, law=work_law),
        "retired": {"dead": (0, 1, 2)},
    }


def _work_regime(**overrides: Unpack[RegimeReplacement]) -> UserRegime:
    spec: RegimeReplacement = {
        "states": {"wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10)},
        "state_transitions": {
            "wealth": {
                "retired": _next_wealth_taxed,
            },
        },
        "actions": {"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        "functions": {"utility": _utility},
    }
    spec.update(overrides)
    return UserRegime(**spec)


def _retired_regime() -> UserRegime:
    return UserRegime(
        # Outlives `work` by one age, so the mass `work` sends it in its final
        # transition lands on an active regime.
        states={"wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10)},
        state_transitions={"wealth": _next_wealth},
        actions={"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        functions={"utility": _utility},
    )


def _build_model(*, work: UserRegime, work_law: TransitionLaw = _WORK_LAW) -> Model:
    return Model(
        regimes={
            "work": work,
            "retired": _retired_regime(),
            "dead": UserRegime(functions={"utility": lambda: 0.0}),
        },
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "work"},
        edges=_edges(work_law=work_law),
    )


def test_per_target_state_law_params_nest_under_the_target() -> None:
    """A per-target law's params live at `template[regime][target][func]`."""
    model = _build_model(work=_work_regime())
    template = cast(
        "dict[str, UserFacingRegimeParamsTemplate]", model.get_params_template()
    )
    assert "exit_tax" in template["work"]["retired"]["next_wealth"]


def test_per_target_regime_transition_params_nest_under_the_target() -> None:
    """A granular cell's params live at `template["edges"][regime][target]`."""
    model = _build_model(work=_work_regime())
    template = cast(
        "dict[str, UserFacingRegimeParamsTemplate]", model.get_params_template()
    )
    assert "hazard" in template["edges"]["work"]["retired"]
    assert "hazard" in template["edges"]["work"]["dead"]


def test_broadcast_law_params_stay_coarse_in_the_template() -> None:
    """The template mirrors the user's coarseness: a bare law keeps one
    unnested `next_<state>` key."""
    model = _build_model(work=_work_regime())
    template = cast(
        "dict[str, UserFacingRegimeParamsTemplate]", model.get_params_template()
    )
    assert "next_wealth" in template["retired"]


def test_per_target_params_solve_and_bind_per_target() -> None:
    """Per-target param values reach their target's law: solve succeeds with
    target-nested params and a coarse spelling for the same model errors
    nowhere else."""
    model = _build_model(work=_work_regime())
    params = {
        "work": {
            "discount_factor": 0.95,
            "retired": {"next_wealth": {"exit_tax": 0.1}},
        },
        "retired": {"discount_factor": 0.95},
        "edges": {"work": {"retired": {"hazard": 0.01}, "dead": {"hazard": 0.01}}},
    }
    regime_to_v = model.solve(params=params, log_level="debug").values
    assert set(regime_to_v[0]) == {"work"}
    assert "retired" in regime_to_v[1]


def test_old_mangled_spelling_is_gone() -> None:
    """The `to_<target>_…` template spelling does not exist."""
    model = _build_model(work=_work_regime())
    template = cast(
        "dict[str, UserFacingRegimeParamsTemplate]", model.get_params_template()
    )
    assert not any(key.startswith("to_") for key in template["work"])


def test_broadcast_state_law_params_bind_granular_in_canonical_params() -> None:
    """A coarse law's params are stored per reachable carrying target in the
    canonical flat params (`target__func__param`), all targets sharing one
    leaf; the coarse spelling does not appear there."""

    def _next_wealth_growth(
        *, wealth: ContinuousState, consumption: ContinuousAction, growth: float
    ) -> ContinuousState:
        return (wealth - consumption) * growth

    def _dead_utility(wealth: ContinuousState) -> FloatND:
        return 0.1 * wealth

    work = _work_regime(state_transitions={"wealth": _next_wealth_growth})
    dead = UserRegime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10)},
        functions={"utility": _dead_utility},
    )
    model = Model(
        regimes={"work": work, "retired": _retired_regime(), "dead": dead},
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "work"},
        edges=_edges(),
    )
    params = {
        "work": {
            "discount_factor": 0.95,
            "next_wealth": {"growth": 1.02},
        },
        "retired": {"discount_factor": 0.95},
        "edges": {"work": {"retired": {"hazard": 0.01}, "dead": {"hazard": 0.01}}},
    }
    initial_conditions = {
        "age": jnp.array([0, 0]),
        "wealth": jnp.array([10.0, 20.0]),
        "regime_id": jnp.array([_RegimeId.work, _RegimeId.work]),
    }
    result = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        log_level="debug",
    )
    flat_work = result.flat_params["work"]
    assert "retired__next_wealth__growth" in flat_work
    assert "dead__next_wealth__growth" in flat_work
    assert "next_wealth__growth" not in flat_work
    assert (
        flat_work["retired__next_wealth__growth"]
        is flat_work["dead__next_wealth__growth"]
    )


def test_coarse_value_for_granular_template_slots_shares_one_leaf() -> None:
    """A source-level edge value broadcast over per-target law slots lands in
    every target as the same leaf object."""
    model = _build_model(work=_work_regime())
    params = {
        "work": {
            "discount_factor": 0.95,
            "retired": {"next_wealth": {"exit_tax": 0.1}},
        },
        "retired": {"discount_factor": 0.95},
        "edges": {"work": {"hazard": 0.01}},
    }
    initial_conditions = {
        "age": jnp.array([0, 0]),
        "wealth": jnp.array([10.0, 20.0]),
        "regime_id": jnp.array([_RegimeId.work, _RegimeId.work]),
    }
    result = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        log_level="debug",
    )
    flat_work_edges = edge_params(flat_params=result.flat_params, source="work")
    assert flat_work_edges["retired__hazard"] is flat_work_edges["dead__hazard"]


def test_coarse_regime_transition_rejects_per_target_params() -> None:
    """A coarse regime transition is evaluated once and shared across targets,
    so target-nested params for it are rejected."""

    def _prob_vector(*, age: float, hazard: float) -> FloatND:
        dead = jnp.clip(hazard * age, 0.0, 1.0)
        return jnp.stack([1.0 - dead, dead])

    work = _work_regime(state_transitions={"wealth": _next_wealth})
    model = _build_model(
        work=work,
        work_law=ByAge(
            cases={AgeRange(exclusive_stop=2): StochasticTransition(func=_prob_vector)}
        ),
    )
    params = {
        "work": {"discount_factor": 0.95},
        "retired": {"discount_factor": 0.95},
        "edges": {"work": {"retired": {"hazard": 0.01}}},
    }
    with pytest.raises(InvalidParamsError, match="edges__work__retired__hazard"):
        model.solve(params=params, log_level="debug")
