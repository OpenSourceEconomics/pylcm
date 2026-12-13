"""Composition action frames retain the parameter slots of their producing phase."""

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.dtypes import canonical_float_dtype
from lcm import (
    CollectiveUtility,
    CompositionAction,
    Consent,
    Counterparty,
    Destination,
    InitialNodes,
    Model,
    Phased,
    Regime,
    categorical,
)
from lcm.composition_actions import PCOnActions
from lcm.shocks import GaussHermite, Normal, PhysicalValues, Product, ShockGroup
from lcm.typing import FloatND, ScalarInt
from tests.conftest import DECIMAL_PRECISION


@categorical(ordered=False)
class _PhaseFrameRegimes:
    source: ScalarInt
    couple: ScalarInt


def _single_flow() -> float:
    return 1.0


def _female_flow(*, offer: FloatND) -> FloatND:
    return 4.0 + offer


def _male_flow(*, offer: FloatND) -> FloatND:
    return 6.0 + offer


def _solve_mean(*, baseline: FloatND, experience_cap: FloatND) -> FloatND:
    return baseline + 0.0 * experience_cap


def _simulate_mean(*, baseline: FloatND) -> FloatND:
    return baseline


def _offer_location(*, offer_mean: FloatND) -> FloatND:
    return offer_mean


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("seed", [None])
def test_phase_specific_shared_offer_frame_reaches_participating_final_actor(
    *, seed: int | None
) -> None:
    """Consent observes one shared offer and retains the couple's chosen frame."""
    model = Model(
        regimes={
            "source": Regime(
                functions={"utility": _single_flow},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(regime="couple", role="f", projection={})
                    },
                    rule=Consent(
                        counterparty=Counterparty(
                            regime="source", role="m", projection={}
                        )
                    ),
                    observes=("offer",),
                ),
            ),
            "couple": Regime(
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _male_flow, "f": _female_flow},
                        tie_order=("f", "m"),
                    ),
                    "offer_mean": Phased(solve=_solve_mean, simulate=_simulate_mean),
                },
                shocks=("offers",),
                composition_action=CompositionAction(
                    destinations={
                        "f": Destination(regime="source", projection={}),
                        "m": Destination(regime="source", projection={}),
                    },
                    rule=PCOnActions(),
                    observes=("offer",),
                ),
            ),
        },
        shocks={
            "offers": ShockGroup(
                shocks={"offer": Normal(mu=_offer_location, sigma=1.0)},
                nodes=Product(offer=GaussHermite(2)),
            )
        },
        n_periods=1,
        regime_id_class=_PhaseFrameRegimes,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={},
        enable_jit=True,
        fixed_params={"offers": {"baseline": 0.0, "experience_cap": 10.0}},
    )
    solution = model.solve(params={}, log_level="off")
    # Both spouses strictly prefer the couple at each original solve node.
    np.testing.assert_array_almost_equal(
        solution.values[0]["source"], 4.0, decimal=DECIMAL_PRECISION
    )
    result = model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros((2,), dtype=jnp.int32),
            "regime_id": jnp.full(
                (2,), model.regime_names_to_ids["source"], dtype=jnp.int32
            ),
            "offer": PhysicalValues(
                values=np.asarray([0.0, 1.0], dtype=canonical_float_dtype())
            ),
        },
        seed=seed,
        log_level="off",
    )
    frame = result.to_dataframe(use_categorical_codes=True)
    np.testing.assert_array_equal(frame["regime_name"], "couple")
    np.testing.assert_array_equal(frame["offer"], [0.0, 1.0])
    np.testing.assert_array_almost_equal(
        frame["value_f"], [4.0, 5.0], decimal=DECIMAL_PRECISION
    )
    np.testing.assert_array_almost_equal(
        frame["value_m"], [6.0, 7.0], decimal=DECIMAL_PRECISION
    )


_OFFER_MEAN = {"solve": 0.0, "simulate": 0.5}
_N_OFFER_NODES = 5
_N_AGENTS = 10_000


def _female_offer_flow(*, offer: FloatND) -> FloatND:
    return 2.0 * offer


def _offer_mean_solve() -> FloatND:
    return jnp.asarray(_OFFER_MEAN["solve"])


def _offer_mean_simulate() -> FloatND:
    return jnp.asarray(_OFFER_MEAN["simulate"])


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_composition_action_observes_the_simulate_law_of_a_phased_shock() -> None:
    """A phase-specific offer law is perceived in the solution, actual in simulation.

    The source agent's value integrates the solve law. In simulation, the offer the
    composition action observes follows the simulate law, and the agent joins the
    couple exactly when that observed offer is worth more than staying single.
    """
    model = Model(
        regimes={
            "source": Regime(
                functions={"utility": _single_flow},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(regime="couple", role="f", projection={})
                    },
                    rule=Consent(
                        counterparty=Counterparty(
                            regime="source", role="m", projection={}
                        )
                    ),
                    observes=("offer",),
                ),
            ),
            "couple": Regime(
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _male_flow, "f": _female_offer_flow},
                        tie_order=("f", "m"),
                    ),
                    "offer_mean": Phased(
                        solve=_offer_mean_solve, simulate=_offer_mean_simulate
                    ),
                },
                shocks=("offers",),
                composition_action=CompositionAction(
                    destinations={
                        "f": Destination(regime="source", projection={}),
                        "m": Destination(regime="source", projection={}),
                    },
                    rule=PCOnActions(),
                    observes=("offer",),
                ),
            ),
        },
        shocks={
            "offers": ShockGroup(
                shocks={"offer": Normal(mu=_offer_location, sigma=1.0)},
                nodes=Product(offer=GaussHermite(_N_OFFER_NODES)),
            )
        },
        n_periods=1,
        regime_id_class=_PhaseFrameRegimes,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={},
        enable_jit=True,
    )
    solution = model.solve(params={}, log_level="off")
    # Hand value under the solve law: E[max(single flow 1, couple flow 2 * offer)].
    nodes, weights = np.polynomial.hermite_e.hermegauss(_N_OFFER_NODES)
    offers = _OFFER_MEAN["solve"] + nodes
    expected_value = np.dot(weights, np.maximum(1.0, 2.0 * offers)) / weights.sum()
    np.testing.assert_array_almost_equal(
        solution.values[0]["source"], [expected_value], decimal=DECIMAL_PRECISION
    )

    result = model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros((_N_AGENTS,), dtype=jnp.int32),
            "regime_id": jnp.full(
                (_N_AGENTS,), model.regime_names_to_ids["source"], dtype=jnp.int32
            ),
        },
        seed=0,
        log_level="off",
    )
    frame = result.to_dataframe(use_categorical_codes=True)
    observed = frame["offer"].to_numpy(dtype=float)
    joined = (frame["regime_name"].astype(str) == "couple").to_numpy()
    np.testing.assert_array_equal(joined, observed > 0.5)
    # Five standard errors of the simulate law bound the sample mean.
    assert abs(observed.mean() - _OFFER_MEAN["simulate"]) < 5.0 / np.sqrt(_N_AGENTS)
