"""Current resources draws are selected before their values are integrated."""

import dataclasses
import math

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    ConsumptionSavingsRegime,
    InitialNodes,
    IrregSpacedGrid,
    LinearExpectation,
    LinSpacedGrid,
    LiquidMargin,
    Model,
    Periods,
    QuasiArithmeticMean,
    Regime,
    categorical,
    fixed_transition,
)
from lcm.shocks import Normal, ShockGroup, UserNodes
from lcm.solvers import DCEGM, ExactEnvelope
from lcm.typing import ContinuousAction, ContinuousState, FloatND, ScalarInt
from tests.conftest import DECIMAL_PRECISION


@categorical(ordered=False)
class ResourcesRegimeId:
    saving: ScalarInt
    done: ScalarInt


def _resources(*, wealth: ContinuousState, eps: FloatND) -> FloatND:
    return wealth + eps


def _utility(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


def _inverse_marginal_utility(*, marginal_continuation: FloatND) -> FloatND:
    return 1.0 / marginal_continuation


def _next_wealth(*, savings: FloatND) -> ContinuousState:
    return savings


def _terminal_utility(*, wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


_SAVINGS_GRID = IrregSpacedGrid(points=np.array([0.5, 1.0, 2.0, 3.0, 4.0]))


def _resources_only_regimes() -> dict[str, Regime]:
    """A declared pre-state domain and an exact-node log Euler problem."""
    saving = ConsumptionSavingsRegime(
        states={"wealth": IrregSpacedGrid(points=np.array([1.0, 3.0]))},
        # Native Euler candidates 1, 2, 3 are deliberately not this grid's nodes.
        actions={"consumption": LinSpacedGrid(start=0.25, stop=4.0, n_points=2)},
        functions={
            "utility": _utility,
            "resources": _resources,
            "savings": _savings,
            "inverse_marginal_utility": _inverse_marginal_utility,
        },
        state_transitions={"wealth": {"done": _next_wealth}},
        liquid=LiquidMargin(
            state="wealth",
            action="consumption",
            resources="resources",
            post_decision_state="savings",
        ),
        solver=DCEGM(savings_grid=_SAVINGS_GRID, envelope=ExactEnvelope()),
        shocks=("income",),
    )
    done = Regime(
        states={"wealth": _SAVINGS_GRID},
        functions={"utility": _terminal_utility},
    )
    return {"saving": saving, "done": done}


def _income() -> ShockGroup:
    return ShockGroup(
        shocks={"eps": Normal(mu=0.0, sigma=1.0)},
        nodes=UserNodes(
            nodes=np.array([[1.0], [3.0]]),
            weights=np.array([0.5, 0.5]),
        ),
    )


def _resources_only_model() -> Model:
    return Model(
        regimes=_resources_only_regimes(),
        n_periods=2,
        initial_nodes=InitialNodes(by_period={0: "saving"}),
        edges={"saving": {"done": Periods(values=(0,))}},
        regime_id_class=ResourcesRegimeId,
        fixed_params={"discount_factor": 1.0},
        shocks={"income": _income()},
    )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_resources_only_current_iid_dcegm_integrates_nodewise_log_optima() -> None:
    """Each positive resources draw uses its continuous log Euler optimum."""
    model = _resources_only_model()
    solution = model.solve(params={}, log_level="off")

    # beta=1 gives c=s=m/2, V=log(c)+log(s)=2log(m/2).
    # Every optimal saving lies exactly on the declared native savings grid.
    expected = np.array(
        [
            0.5 * (2.0 * math.log(1.0)) + 0.5 * (2.0 * math.log(2.0)),
            0.5 * (2.0 * math.log(2.0)) + 0.5 * (2.0 * math.log(3.0)),
        ]
    )
    np.testing.assert_array_almost_equal(
        solution.values[0]["saving"][..., 0], expected, decimal=DECIMAL_PRECISION
    )


@categorical(ordered=False)
class BeforeSavingRegimeId:
    before: ScalarInt
    saving: ScalarInt
    done: ScalarInt


def _no_utility(*, wealth: ContinuousState) -> FloatND:
    return 0.0 * wealth


def _exponential(*, value: FloatND) -> FloatND:
    return -jnp.exp(-value)


def _inverse_exponential(*, value: FloatND) -> FloatND:
    return -jnp.log(-value)


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_a_nonlinear_certainty_equivalent_reads_each_node_of_a_dcegm_regime() -> None:
    """The certainty equivalent acts on the value at each draw, not on their mean.

    The saving regime is worth 2 log((wealth + eps) / 2) at the draw eps, so the
    exponential certainty equivalent averages 4 / (wealth + eps)^2.
    """
    regimes = _resources_only_regimes()
    model = Model(
        regimes={
            "before": Regime(
                states={"wealth": IrregSpacedGrid(points=np.array([1.0, 3.0]))},
                functions={"utility": _no_utility},
                state_transitions={"wealth": fixed_transition("wealth")},
                certainty_equivalent=QuasiArithmeticMean(
                    transform=_exponential, inverse=_inverse_exponential
                ),
            ),
            "saving": dataclasses.replace(
                regimes["saving"], certainty_equivalent=LinearExpectation()
            ),
            "done": regimes["done"],
        },
        n_periods=3,
        initial_nodes=InitialNodes(by_period={0: "before"}),
        edges={
            "before": {"saving": Periods(values=(0,))},
            "saving": {"done": Periods(values=(1,))},
        },
        regime_id_class=BeforeSavingRegimeId,
        fixed_params={"discount_factor": 1.0},
        shocks={"income": _income()},
    )
    solution = model.solve(params={}, log_level="off")
    expected = [
        -math.log(0.5 * (4 / (wealth + 1) ** 2 + 4 / (wealth + 3) ** 2))
        for wealth in (1.0, 3.0)
    ]
    np.testing.assert_array_almost_equal(
        np.asarray(solution.values[0]["before"]).ravel(),
        expected,
        decimal=DECIMAL_PRECISION,
    )
