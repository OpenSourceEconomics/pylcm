"""Integration test for the terminal collective-regime solve.

A terminal `Regime(members=("f", "m"))` solved end-to-end through the real
processing + backward-induction path produces a value-function array carrying a
trailing member axis, with each member's value read off its OWN
utility at the shared household argmax.

The economics mirror `test_collective_readout.test_terminal_e1_end_to_end_with_
real_utilities`: a binary work choice and a two-point wage state where the
household's joint argmax differs from either member's own preferred action
(at the low wage the wife's leisure taste dominates the joint objective; at the
high wage her working wins jointly).
"""

import jax.numpy as jnp
import numpy as np

from _lcm.certainty_equivalent import LinearExpectation
from _lcm.regime_building.finalize import finalize_regimes
from _lcm.regime_building.processing import process_regimes
from _lcm.solution.backward_induction import solve
from _lcm.solution.contract import values_not_on_disk
from _lcm.utils.logging import get_logger
from lcm import CollectiveUtility, DiscreteGrid, LinSpacedGrid, categorical
from lcm.ages import AgeGrid
from lcm.koopmans_aggregation import LinearAggregator
from lcm.regime import Regime
from lcm.typing import (
    ContinuousState,
    DiscreteAction,
    FloatND,
    ScalarInt,
)
from tests.conftest import bind_laws, build_prepared_structure


@categorical(ordered=True)
class Work:
    leisure: ScalarInt  # code 0
    work: ScalarInt  # code 1


def _utility_f(*, wage: ContinuousState, work: DiscreteAction) -> FloatND:
    """Wife: values her own leisure highly, also sees household consumption."""
    consumption = wage * work
    return consumption + 30.0 * (1.0 - work)


def _utility_m(*, wage: ContinuousState, work: DiscreteAction) -> FloatND:
    """Husband: values household consumption, indifferent to leisure."""
    consumption = wage * work
    return 2.0 * consumption


def test_terminal_collective_regime_solves_with_member_axis() -> None:
    regime = Regime(
        states={"wage": LinSpacedGrid(start=10.0, stop=40.0, n_points=2)},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={
            "utility": CollectiveUtility(
                utilities={"m": _utility_m, "f": _utility_f}, tie_order=("f", "m")
            )
        },
    )
    laws = bind_laws({"couple": None})
    ages = AgeGrid(start=0, inclusive_stop=2, step="Y")
    regimes = process_regimes(
        prepared_structure=build_prepared_structure(
            regime_order=("couple",),
            user_regimes=finalize_regimes(
                user_regimes=frozendict({"couple": regime}),
                derived_categoricals=frozendict(),
                koopmans_aggregator=LinearAggregator(),
                certainty_equivalent=LinearExpectation(),
                laws=laws,
            ),
            ages=ages,
            laws=laws,
        ),
        user_regimes=finalize_regimes(
            user_regimes=frozendict({"couple": regime}),
            derived_categoricals=frozendict(),
            koopmans_aggregator=LinearAggregator(),
            certainty_equivalent=LinearExpectation(),
            laws=laws,
        ),
        ages=ages,
        regime_names_to_ids=frozendict({"couple": jnp.int32(0)}),
        enable_jit=False,
    )

    _bi_result = solve(
        program_fingerprint="test_terminal_collective_solve",
        flat_params=frozendict({"couple": frozendict()}),
        ages=ages,
        regimes=regimes,
        logger=get_logger(log_level="off"),
        enable_jit=False,
    )
    solution = _bi_result.value_functions
    assert values_not_on_disk(solution)
    _sim_policies = _bi_result.simulation_policies

    V = solution[0]["couple"]
    # V carries a trailing member axis: (wage grid = 2) x (members = 2).
    assert V.shape == (2, 2)

    # Each member's value is its OWN utility at the shared household argmax
    # of O = 1/2 (u_f + u_m):
    #   wage=10: a=0 -> u_f=30, u_m=0 (O=15);  a=1 -> u_f=10, u_m=20 (O=15) tie -> a=0.
    #   wage=40: a=0 -> u_f=30, u_m=0 (O=15);  a=1 -> u_f=40, u_m=80 (O=60)      -> a=1.
    np.testing.assert_allclose(np.asarray(V[:, 0]), [30.0, 40.0])  # wife (f)
    np.testing.assert_allclose(np.asarray(V[:, 1]), [0.0, 80.0])  # husband (m)
    # The two member value arrays genuinely differ (not the scalarization).
    assert not np.allclose(np.asarray(V[:, 0]), np.asarray(V[:, 1]))
