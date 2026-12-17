"""Calling a declared entry a draw is rejected, not silently repriced.

A test battery is only evidence if some reachable change to the code breaks it.
The mutation here is the exact defect the interpolation-basis distinction exists
to prevent: re-label a declared entry law as a draw, so its node-basis
coefficients would flow into the joint lottery and reach the certainty
equivalent as probabilities.

A declared entry publishes a physical value that its own weights read, and a
draw publishes nothing until the expectation over it is complete. Relabelling
therefore leaves the weights without a producer, which the model rejects at
build rather than resolving into some other number.

The mutation is applied to the descriptor the engine reads, not by editing
source, so it stays valid as the surrounding code changes.
"""

import dataclasses
from typing import NotRequired, TypedDict, Unpack

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.regime_building import processing
from lcm import (
    AgeGrid,
    ExecutionConfig,
    Model,
    NormalIIDProcess,
    PowerMean,
    Regime,
    categorical,
)
from lcm.exceptions import ModelInitializationError
from lcm.typing import (
    ContinuousState,
    FloatND,
    ScalarFloat,
    ScalarInt,
)

_RISK_AVERSION = 2.0
# Nodes `(0, 1, 2)` under payoff `shock**2` give `V = (0, 1, 4)`; entering at
# `1.5` interpolates to `2.5`, while reading the coefficients as probabilities
# would give the weighted harmonic mean `1.6`.
_INTERPOLATED = 2.5


@categorical(ordered=False)
class RegimeId:
    source: ScalarInt
    target: ScalarInt


def _zero_utility() -> FloatND:
    return jnp.asarray(0.0)


def _squared_shock_utility(shock: ContinuousState) -> FloatND:
    return shock**2


def _enter_between_nodes() -> ScalarFloat:
    return jnp.asarray(1.5)


class _TransitionPlanKwargs(TypedDict):
    carried_order: frozendict[processing.RegimeName, tuple[processing.StateName, ...]]
    source_regime_name: processing.RegimeName
    transitions: processing.TransitionFunctionsMapping
    processed_functions: frozendict[str, processing.UserFunction]
    all_grids: frozendict[
        processing.RegimeName,
        frozendict[processing.StateOrActionName, processing.Grid],
    ]
    entered_processes: frozenset[tuple[processing.RegimeName, processing.ProcessName]]
    explicit_entry_processes: frozenset[
        tuple[processing.RegimeName, processing.ProcessName]
    ]
    support_index_processes: frozenset[
        tuple[processing.RegimeName, processing.ProcessName]
    ]
    joint_transitions: frozendict[
        processing.RegimeName, frozendict[str, processing.JointTransition]
    ]
    state_order_by_regime: frozendict[
        processing.RegimeName, tuple[processing.StateName, ...]
    ]
    phase_name: processing.PhaseName
    original_lottery_layouts: NotRequired[
        frozendict[str, processing.OriginalLotteryLayout]
    ]
    source_draws: NotRequired[
        frozenset[tuple[processing.RegimeName, processing.ProcessName]]
    ]


def _build_model() -> Model:
    return Model(
        regimes={
            "target": Regime(
                states={
                    "shock": NormalIIDProcess(
                        n_points=3, gauss_hermite=False, mu=1.0, sigma=0.5, n_std=2.0
                    )
                },
                functions={"utility": _squared_shock_utility},
            ),
            "source": Regime(
                state_transitions={"shock": {"target": _enter_between_nodes}},
                functions={"utility": _zero_utility},
                certainty_equivalent=PowerMean(),
            ),
        },
        ages=AgeGrid(start=20, inclusive_stop=22, step="Y"),
        regime_id_class=RegimeId,
        enable_jit=False,
        execution_config=ExecutionConfig(device_memory_bytes=None),
        initial_nodes={20: "source"},
        edges={"source": {"target": (20, 21)}},
    )


_PARAMS = {
    "source": {
        "utility": {},
        "koopmans_aggregator": {"discount_factor": 1.0},
        "certainty_equivalent": {"risk_aversion": _RISK_AVERSION},
        "target": {"next_shock": {}},
    },
    "target": {"utility": {}},
}


def _source_value(model: Model) -> float:
    solution = model.solve(params=_PARAMS, log_level="debug").values
    last_living = max(period for period in solution if "source" in solution[period])
    return float(np.asarray(solution[last_living]["source"]).ravel()[0])


def test_the_declared_entry_prices_at_its_interpolated_value() -> None:
    """A deterministic entry at `1.5` between nodes `(0, 1, 2)` prices at `2.5`.

    Under `PowerMean` the coefficients read as probabilities would give the
    weighted harmonic mean `1.6` instead, so this pins the value against exactly
    the reading the mutation below makes unbuildable.
    """
    got = _source_value(_build_model())

    np.testing.assert_allclose(got, _INTERPOLATED, rtol=1e-6)


def test_relabelling_the_declared_entry_as_a_draw_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling a declared entry stochastic fails the model build, naming the law.

    An entry's coefficients express one value in the target's node basis; a
    draw's weights are probabilities over those nodes. Nothing is both, and the
    model says so instead of pricing the coefficients as probabilities.

    What is excluded is a law realizing its OWN draw over those nodes, so the
    mutation names each law's own next state. A law reading a sibling edge's
    draw is a different thing and stays legal — that is how a correlated joint
    output lands on a process's grid.
    """
    original = processing._build_transition_plans

    def _as_all_stochastic(
        **kwargs: Unpack[_TransitionPlanKwargs],
    ) -> processing.TargetTransitionPlans:
        plans = original(**kwargs)
        return type(plans)(
            {
                target: dataclasses.replace(
                    plan,
                    outputs=frozendict(
                        {
                            state: dataclasses.replace(
                                output,
                                lottery_dependencies=frozenset(
                                    {output.next_state_name}
                                ),
                            )
                            for state, output in plan.outputs.items()
                        }
                    ),
                )
                for target, plan in plans.items()
            }
        )

    monkeypatch.setattr(processing, "_build_transition_plans", _as_all_stochastic)

    with pytest.raises(ModelInitializationError, match="carries the node basis"):
        _build_model()
