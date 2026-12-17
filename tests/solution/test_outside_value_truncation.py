"""The value of the outside option ignores the destination's composition action.

An agent changes its composition at most once per step, so the value of leaving for a
destination in the same stage is the value of the destination's action problem at the
projected state: the destination's own composition action does not constrain it. A
consent target is the exception: the formed couple applies its own rule for staying,
and the outside values that rule compares are again problem values.

A model-level state that only the couple reads is pruned from the singles, and so is
every projection onto it in their problems: the model solves and simulates as if the
couple alone declared it.
"""

from typing import Literal

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from _lcm.policy_queries import QueryKind
from _lcm.regime_building.collective import NO_ROLE
from lcm import (
    CollectiveUtility,
    CompositionAction,
    Consent,
    Counterparty,
    Destination,
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    LinSpacedGrid,
    Model,
    PCOnActions,
    Periods,
    Regime,
    categorical,
    fixed_transition,
)
from lcm.exceptions import RegimeInitializationError
from lcm.typing import (
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    ScalarInt,
)
from tests.conftest import DECIMAL_PRECISION


@categorical(ordered=False)
class _Chain:
    source: ScalarInt
    destination: ScalarInt
    onward: ScalarInt


@categorical(ordered=False)
class _Formation:
    single_f: ScalarInt
    single_m: ScalarInt
    couple: ScalarInt
    divorced_f: ScalarInt
    onward: ScalarInt


@categorical(ordered=False)
class _TwoEntries:
    single_f: ScalarInt
    widow: ScalarInt
    single_m: ScalarInt
    couple: ScalarInt


def _identity(wealth: ContinuousState) -> FloatND:
    return wealth


def _one(wealth: ContinuousState) -> FloatND:
    return 1.0 + 0 * wealth


def _three_per_choice(*, choice: DiscreteAction, wealth: ContinuousState) -> FloatND:
    return 3.0 * choice + 0 * wealth


def _two_plus_two_wealth(wealth: ContinuousState) -> FloatND:
    return 2.0 + 2.0 * wealth


def _chain_model() -> Model:
    """Source -> destination -> onward, every move unilateral, one period.

    Closed form at wealth 0 and 1:

    - onward is worth 2 + 2 * wealth;
    - the destination's problem is worth max(0, 3) = 3; its own composition action
      rejects every action at wealth 1, where onward is worth 4, and keeps choice 1
      at wealth 0;
    - the source stays at 1, so it leaves for the destination's problem, worth 3,
      at both cells. Were the destination's composition action applied, the destination
      would offer nothing at wealth 1 and the source would stay at 1 there.
    """
    wealth = LinSpacedGrid(start=0, stop=1, n_points=2)
    return Model(
        regimes={
            "source": Regime(
                states={"wealth": wealth},
                functions={"utility": _one},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="destination", projection={"wealth": _identity}
                        )
                    },
                    rule=PCOnActions(),
                ),
            ),
            "destination": Regime(
                states={"wealth": wealth},
                actions={"choice": DiscreteGrid(values=jnp.asarray([0, 1]))},
                functions={"utility": _three_per_choice},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="onward", projection={"wealth": _identity}
                        )
                    },
                    rule=PCOnActions(),
                ),
            ),
            "onward": Regime(
                states={"wealth": wealth},
                functions={"utility": _two_plus_two_wealth},
            ),
        },
        regime_id_class=_Chain,
        n_periods=1,
        edges={},
        initial_nodes=InitialNodes(by_period={0: ("source",)}),
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )


def test_the_destination_is_read_without_its_own_composition_action() -> None:
    """The source leaves for the destination's problem value 3 at both cells."""
    problem_read = np.asarray([3.0, 3.0])
    nested_read = np.asarray([3.0, 1.0])
    assert not np.allclose(problem_read, nested_read)
    solution = _chain_model().solve(params={}, log_level="off", runtime_checks=False)
    np.testing.assert_array_almost_equal(
        solution.values[0]["source"][..., 0], problem_read, decimal=DECIMAL_PRECISION
    )


def _five() -> float:
    return 5.0


def _eight() -> float:
    return 8.0


def _female(*, action: DiscreteAction) -> FloatND:
    return 20.0 - 14.0 * action


def _male(*, action: DiscreteAction) -> FloatND:
    return 4.0 + 2.0 * action


def _seven_per_choice(*, choice: DiscreteAction) -> FloatND:
    return 7.0 * choice


def _formation_model() -> Model:
    """A single forms a couple by consent; the couple dissolves unilaterally.

    Closed form, one period:

    - the couple's actions pay (f, m) = (20, 4) and (6, 6);
    - a dissolving husband becomes single, worth 5;
    - a dissolving wife becomes divorced: that problem is worth max(0, 7) = 7,
      while its own composition action to onward (worth 8) would reject both of its
      actions;
    - the couple keeps an action only if both members weakly prefer it to leaving,
      so with the outside values (7, 5) it keeps nothing and cannot form;
    - the single therefore stays at 5. Were the divorced regime's composition action
      applied, the value of the wife's outside option would be empty, the couple
      would keep (6, 6), and the single would marry at 6.
    """
    return Model(
        regimes={
            "single_f": Regime(
                functions={"utility": _five},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(regime="couple", role="f", projection={})
                    },
                    rule=Consent(
                        counterparty=Counterparty(
                            regime="single_m", role="m", projection={}
                        )
                    ),
                ),
            ),
            "single_m": Regime(functions={"utility": _five}),
            "couple": Regime(
                actions={"action": DiscreteGrid(values=jnp.asarray([0, 1]))},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _male, "f": _female}, tie_order=("f", "m")
                    )
                },
                composition_action=CompositionAction(
                    destinations={
                        "f": Destination(regime="divorced_f", projection={}),
                        "m": Destination(regime="single_m", projection={}),
                    },
                    rule=PCOnActions(),
                ),
            ),
            "divorced_f": Regime(
                actions={"choice": DiscreteGrid(values=jnp.asarray([0, 1]))},
                functions={"utility": _seven_per_choice},
                composition_action=CompositionAction(
                    destinations={"self": Destination(regime="onward", projection={})},
                    rule=PCOnActions(),
                ),
            ),
            "onward": Regime(functions={"utility": _eight}),
        },
        regime_id_class=_Formation,
        n_periods=1,
        edges={},
        initial_nodes=InitialNodes(by_period={0: ("single_f",)}),
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )


def test_a_formation_applies_the_couple_s_stay_rule_with_problem_outside_values() -> (
    None
):
    """The divorced problem's value 7 rejects (6, 6), so the single stays at 5."""
    solution = _formation_model().solve(
        params={}, log_level="off", runtime_checks=False
    )
    np.testing.assert_array_almost_equal(
        solution.values[0]["single_f"], 5.0, decimal=DECIMAL_PRECISION
    )


def test_a_mover_acts_in_the_destination_problem_it_was_priced_at() -> None:
    """Movers take the problem's best choice 1 and report the priced value 3."""
    model = _chain_model()
    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    frame = model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros(2, dtype=jnp.int32),
            "regime_id": jnp.zeros(2, dtype=jnp.int32),
            "wealth": jnp.asarray([0.0, 1.0]),
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe(use_categorical_codes=True)
    observed = {
        "regime": frame["regime_name"].astype(str).tolist(),
        "choice": frame["choice"].tolist(),
        "value": np.round(frame["value"].to_numpy(), DECIMAL_PRECISION).tolist(),
    }
    priced = np.round(
        np.asarray(solution.values[0]["source"])[..., 0], DECIMAL_PRECISION
    )
    assert observed == {
        "regime": ["destination", "destination"],
        "choice": [1, 1],
        "value": priced.tolist(),
    }


def _widow_utility() -> float:
    return 0.0


def _two_entries_model(*, couple_composition_action: bool) -> Model:
    """A couple entered by a single's consent and by a widow's unilateral move."""
    return Model(
        regimes={
            "single_f": Regime(
                functions={"utility": _five},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(regime="couple", role="f", projection={})
                    },
                    rule=Consent(
                        counterparty=Counterparty(
                            regime="single_m", role="m", projection={}
                        )
                    ),
                ),
            ),
            "widow": Regime(
                functions={"utility": _widow_utility},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(regime="couple", role="f", projection={})
                    },
                    rule=PCOnActions(),
                ),
            ),
            "single_m": Regime(functions={"utility": _five}),
            "couple": Regime(
                actions={"action": DiscreteGrid(values=jnp.asarray([0, 1]))},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _male, "f": _female}, tie_order=("f", "m")
                    )
                },
                composition_action=CompositionAction(
                    destinations={
                        "f": Destination(regime="single_f", projection={}),
                        "m": Destination(regime="single_m", projection={}),
                    },
                    rule=PCOnActions(),
                )
                if couple_composition_action
                else None,
            ),
        },
        regime_id_class=_TwoEntries,
        n_periods=1,
        edges={},
        initial_nodes=InitialNodes(by_period={0: ("single_f", "widow")}),
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )


def test_a_regime_entered_by_consent_and_by_dissolution_is_refused() -> None:
    """Consent entrants act with the couple's composition action, others without it."""
    with pytest.raises(
        RegimeInitializationError, match=r"'couple'.*'single_f'.*'widow'"
    ):
        _two_entries_model(couple_composition_action=True)


def test_a_regime_without_composition_action_is_entered_by_consent_and_divorce() -> (
    None
):
    """With no composition action the couple is one problem for both entrants."""
    model = _two_entries_model(couple_composition_action=False)
    acting = (
        model._regimes["couple"]
        .simulation.composition_queries[0]
        .participating["couple"]
    )
    assert acting.definitions[acting.root].read.kind is QueryKind.PARTICIPATING


@categorical(ordered=False)
class _Marriage:
    single_f: ScalarInt
    single_m: ScalarInt
    couple: ScalarInt
    single_f_terminal: ScalarInt
    single_m_terminal: ScalarInt
    couple_terminal: ScalarInt


@categorical(ordered=False)
class _Match:
    poor: ScalarInt
    good: ScalarInt


def _wife(*, action: DiscreteAction, match: DiscreteState) -> FloatND:
    return 1.0 + 6.0 * match + 2.0 * action


def _husband(*, action: DiscreteAction, match: DiscreteState) -> FloatND:
    return 6.0 + match - 2.0 * action


def _good_match() -> DiscreteState:
    return jnp.asarray(_Match.good)


def _match(match: DiscreteState) -> DiscreteState:
    return match


def _flip_match(match: DiscreteState) -> DiscreteState:
    return 1 - match


def _five_plus_wealth(wealth: ContinuousState) -> FloatND:
    return 5.0 + wealth


def _own_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _no_wealth() -> ContinuousState:
    return jnp.asarray(0.0)


def marriage_model(
    *,
    model_level: bool,
    execution_config: ExecutionConfig | None = None,
    single_states: bool = False,
    match_law: Literal["flip", "fixed"] = "flip",
) -> Model:
    """Two singles marry by consent; the couple dissolves unilaterally into them.

    Only the couple reads its `match`, which flips toward the couple's terminal
    period, or keeps its value with `match_law="fixed"`; a formed couple starts with
    a good match. With `model_level` the match is declared on the model, so every
    regime declares it and every projection names it, the counterparty's and the
    dissolution's onto the singles included; the singles prune it. Otherwise only the
    couple declares it, and the projections onto the singles omit it.

    With `single_states` each single carries its own `wealth`, kept by an identity
    law and read by its utility; the couple does not carry it. The counterparty
    lands at the proposing single's wealth, and a dissolving member at zero wealth.

    Args:
        model_level: Whether the match is declared on the model.
        execution_config: Placement of the solve; one device without a budget
            when None.
        single_states: Whether each single carries its own wealth.
        match_law: The match's law toward the couple's terminal period.

    Returns:
        The model.

    """
    match = DiscreteGrid(category_class=_Match)
    onto_single = ({"match": _match} if model_level else {}) | (
        {"wealth": _no_wealth} if single_states else {}
    )
    couple_states = {} if model_level else {"match": match}
    single_grids = (
        {"wealth": LinSpacedGrid(start=0, stop=1, n_points=3)} if single_states else {}
    )
    single_laws = {"wealth": fixed_transition("wealth")} if single_states else {}
    single_utility = _five_plus_wealth if single_states else _five
    regimes = {
        "single_f": Regime(
            states=single_grids,
            functions={"utility": single_utility},
            state_transitions=single_laws,
            composition_action=CompositionAction(
                destinations={
                    "self": Destination(
                        regime="couple", role="f", projection={"match": _good_match}
                    )
                },
                rule=Consent(
                    counterparty=Counterparty(
                        regime="single_m",
                        role="m",
                        projection=({"match": _good_match} if model_level else {})
                        | ({"wealth": _own_wealth} if single_states else {}),
                    )
                ),
            ),
        ),
        "single_m": Regime(
            states=single_grids,
            functions={"utility": single_utility},
            state_transitions=single_laws,
        ),
        "couple": Regime(
            states=couple_states,
            actions={"action": DiscreteGrid(values=jnp.asarray([0, 1]))},
            functions={
                "utility": CollectiveUtility(
                    utilities={"m": _husband, "f": _wife}, tie_order=("f", "m")
                )
            },
            state_transitions={
                "match": {
                    "couple_terminal": _flip_match
                    if match_law == "flip"
                    else fixed_transition("match")
                }
            },
            composition_action=CompositionAction(
                destinations={
                    "f": Destination(regime="single_f", projection=onto_single),
                    "m": Destination(regime="single_m", projection=onto_single),
                },
                rule=PCOnActions(),
            ),
        ),
    }
    for name, regime in tuple(regimes.items()):
        regimes[f"{name}_terminal"] = regime.replace(
            composition_action=None, state_transitions={}
        )
    return Model(
        regimes=regimes,
        states={"match": match} if model_level else {},
        regime_id_class=_Marriage,
        n_periods=2,
        edges={
            name: {f"{name}_terminal": Periods(values=(0,))}
            for name in ("single_f", "single_m", "couple")
        },
        initial_nodes=InitialNodes(by_period={0: ("single_f", "single_m", "couple")}),
        execution_config=execution_config or ExecutionConfig(device_memory_bytes=None),
    )


_MARRIAGE_PARAMS = {"discount_factor": 0.9}


def _marriage_values(*, model_level: bool) -> dict[str, np.ndarray]:
    solution = marriage_model(model_level=model_level).solve(
        params=_MARRIAGE_PARAMS, log_level="off", runtime_checks=False
    )
    return {
        f"{period}/{regime}": np.asarray(value)
        for period, by_regime in solution.values.items()
        for regime, value in by_regime.items()
    }


def test_a_model_level_state_only_a_couple_reads_solves_as_a_couple_state() -> None:
    """Declared on the model and pruned by the singles, the match gives the values,
    bit for bit, that it gives declared on the couple alone.
    """
    np.testing.assert_equal(
        _marriage_values(model_level=True), _marriage_values(model_level=False)
    )


def _marriage_frame(*, model_level: bool) -> pd.DataFrame:
    model = marriage_model(model_level=model_level)
    solution = model.solve(
        params=_MARRIAGE_PARAMS, log_level="off", runtime_checks=False
    )
    return model.simulate(
        params=_MARRIAGE_PARAMS,
        solution=solution,
        initial_conditions={
            "period": jnp.zeros(4, dtype=jnp.int32),
            "regime_id": jnp.asarray(
                [
                    _Marriage.single_f,
                    _Marriage.single_m,
                    _Marriage.couple,
                    _Marriage.couple,
                ],
                dtype=jnp.int32,
            ),
            "match": jnp.asarray([0, 0, 0, 1], dtype=jnp.int32),
            "own_member": jnp.asarray(
                [
                    NO_ROLE,
                    NO_ROLE,
                    model.member_names_to_ids["f"],
                    model.member_names_to_ids["m"],
                ],
                dtype=jnp.int32,
            ),
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe(use_categorical_codes=True)


def test_a_model_level_state_only_a_couple_reads_simulates_as_a_couple_state() -> None:
    """Declared on the model and pruned by the singles, the match gives the simulated
    panel, bit for bit, that it gives declared on the couple alone.
    """
    pd.testing.assert_frame_equal(
        _marriage_frame(model_level=True),
        _marriage_frame(model_level=False),
        check_exact=True,
    )


def test_a_single_marries_and_a_poor_match_dissolves_under_a_model_level_state() -> (
    None
):
    """The single woman marries, the single man stays, the wife of a poor match
    leaves for the single woman's problem and the husband of a good match stays.

    The wife's utility is `1 + 6 * match + 2 * action` and the husband's
    `6 + match - 2 * action`, the match flips into the terminal period and a single
    is worth 5 in each. A poor match leaves the wife at most 3 + 0.9 * 7 = 9.3,
    below the 9.5 of staying single; a good match pays both more than 9.5.
    """
    frame = _marriage_frame(model_level=True)
    first = frame.loc[frame["period"] == 0].sort_values("agent_id")
    assert first["regime_name"].astype(str).tolist() == [
        "couple",
        "single_m",
        "single_f",
        "couple",
    ]
