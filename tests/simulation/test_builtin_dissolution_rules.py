"""A unilateral dissolution ends the match when any member wants to leave."""

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    CollectiveUtility,
    CompositionAction,
    Destination,
    InitialNodes,
    LinSpacedGrid,
    Model,
    ParetoObjective,
    PCOnActions,
    Regime,
    categorical,
    fixed_transition,
)
from lcm.composition_actions import CompositionRule
from lcm.solver_api import ResultRetention
from lcm.typing import ContinuousState, FloatND, ScalarInt


@categorical(ordered=False)
class _Household:
    couple: ScalarInt
    single_f: ScalarInt
    single_m: ScalarInt


def _wife(wealth: ContinuousState) -> FloatND:
    return 3.0 * wealth


def _husband(wealth: ContinuousState) -> FloatND:
    return wealth


def _outside(wealth: ContinuousState) -> FloatND:
    return 2.0 * wealth


def _model(
    *,
    rule: CompositionRule,
    wife: Callable[..., FloatND] = _wife,
    husband: Callable[..., FloatND] = _husband,
    objective: ParetoObjective | None = None,
) -> Model:
    wealth = LinSpacedGrid(start=1.0, stop=2.0, n_points=2)
    return Model(
        regimes={
            "single_m": Regime(
                states={"wealth": wealth}, functions={"utility": _outside}
            ),
            "single_f": Regime(
                states={"wealth": wealth}, functions={"utility": _outside}
            ),
            "couple": Regime(
                states={"wealth": wealth},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": husband, "f": wife},
                        tie_order=("f", "m"),
                        objective=objective,
                    )
                },
                composition_action=CompositionAction(
                    rule=rule,
                    destinations={
                        member: Destination(
                            regime=f"single_{member}",
                            projection={"wealth": fixed_transition("wealth")},
                        )
                        for member in ("f", "m")
                    },
                ),
            ),
        },
        n_periods=1,
        edges={},
        regime_id_class=_Household,
        initial_nodes=InitialNodes(by_period={0: "couple"}),
    )


def _simulated_regimes(*, model: Model) -> list[str]:
    solution = model.solve(params={}, retention=ResultRetention.VALUES, log_level="off")
    frame = model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros(2, dtype=jnp.int32),
            "wealth": jnp.asarray([1.0, 2.0]),
            "regime_id": jnp.full(2, _Household.couple, dtype=jnp.int32),
            "own_member": jnp.full(2, model.member_names_to_ids["f"], dtype=jnp.int32),
        },
        seed=0,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)
    return list(frame.sort_values("agent_id")["regime_name"])


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        (PCOnActions(), ["couple", "couple"]),
        (PCOnActions(tie="leave"), ["single_f", "single_f"]),
    ],
)
def test_tie_setting_decides_a_member_indifferent_to_leaving(
    *, rule: CompositionRule, expected: list[str]
) -> None:
    """With every member exactly indifferent, `tie` alone decides whether they stay."""
    model = _model(rule=rule, wife=_outside, husband=_outside)
    assert _simulated_regimes(model=model) == expected


def test_a_member_with_zero_pareto_weight_keeps_the_veto() -> None:
    """The wife has no weight in the household choice, yet her leaving ends it."""
    model = _model(
        rule=PCOnActions(),
        wife=_husband,
        husband=_wife,
        objective=ParetoObjective(weights={"f": 0.0, "m": 1.0}),
    )
    assert _simulated_regimes(model=model) == ["single_f", "single_f"]


def test_builtin_dissolution_rule_prices_and_settles_original_members() -> None:
    """The husband can leave alone, and each member lands in its own single regime."""
    model = _model(rule=PCOnActions())
    solution = model.solve(params={}, retention=ResultRetention.VALUES, log_level="off")
    np.testing.assert_array_equal(
        solution.values[0]["couple"], [[2.0, 2.0], [4.0, 4.0]]
    )
    roles = [model.member_names_to_ids[member] for member in ("f", "m", "f", "m")]
    frame = (
        model.simulate(
            params={},
            solution=solution,
            initial_conditions={
                "period": jnp.zeros(4, dtype=jnp.int32),
                "wealth": jnp.asarray([1.0, 1.0, 2.0, 2.0]),
                "regime_id": jnp.full(4, _Household.couple, dtype=jnp.int32),
                "own_member": jnp.asarray(roles, dtype=jnp.int32),
            },
            seed=0,
            log_level="off",
        )
        .to_dataframe(use_categorical_codes=True)
        .sort_values("agent_id")
    )
    np.testing.assert_array_equal(frame["agent_id"], [0, 1, 2, 3])
    np.testing.assert_array_equal(frame["period"], [0, 0, 0, 0])
    np.testing.assert_array_equal(frame["wealth"], [1.0, 1.0, 2.0, 2.0])
    np.testing.assert_array_equal(
        frame["regime_name"], ["single_f", "single_m", "single_f", "single_m"]
    )
    np.testing.assert_array_equal(frame["value"], [2.0, 2.0, 4.0, 4.0])
