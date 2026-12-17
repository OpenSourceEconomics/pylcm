"""Model-level regime slots: broadcast, masking, and DAG pruning.

`Model(functions=..., constraints=..., states=..., state_transitions=...,
actions=...)` merges each entry into every regime under the exactly-one-level
rule (a name is defined at model level or regime level, never both). A
regime-level `None` masks the model entry for that regime. Broadcast states
and actions are pruned per regime by DAG reachability; regime-level
declarations are never pruned.
"""

from collections.abc import Callable, Mapping
from typing import TypedDict, Unpack

import jax.numpy as jnp
import pytest

from _lcm.grids import ContinuousGrid
from _lcm.model_graph import bind_edge_laws
from _lcm.regime_building.broadcast import ModelSlotOrder, ModelSlots, merge_model_slots
from lcm import (
    AgeGrid,
    ByAge,
    DiscreteGrid,
    ExecutionConfig,
    IrregSpacedGrid,
    LinSpacedGrid,
    Model,
    Phased,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import ExecutionPlanningError, ModelInitializationError
from lcm.regime import (
    ActionEntry,
    ConstraintEntry,
    FunctionEntry,
    RegimeReplacement,
    StateEntry,
    StateTransitionEntry,
)
from lcm.regime import Regime as UserRegime
from lcm.transition import AgeSpecializedFunction
from lcm.typing import (
    ActionName,
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    FunctionName,
    RegimeName,
    ScalarInt,
    StateName,
)


@categorical(ordered=False)
class _RegimeId:
    work: ScalarInt
    retired: ScalarInt
    dead: ScalarInt


@categorical(ordered=True)
class _Skill:
    low: ScalarInt
    high: ScalarInt


def _utility_with_skill(
    *, consumption: ContinuousAction, skill: DiscreteState
) -> FloatND:
    return jnp.log(consumption) * (1.0 + 0.1 * skill)


def _utility_with_continuous_skill(
    *, consumption: ContinuousAction, skill: ContinuousState
) -> FloatND:
    return jnp.log(consumption) * (1.0 + 0.1 * skill)


def _utility_plain(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _work_transition() -> ByAge:
    dead = StochasticTransition(func=lambda age: jnp.where(age >= 1, 1.0, 0.0))
    return ByAge(
        cases={
            0: {
                "retired": StochasticTransition(
                    func=lambda age: jnp.where(age >= 1, 0.0, 1.0)
                ),
                "dead": dead,
            },
            1: {"dead": dead},
        }
    )


def _retired_transition() -> ByAge:
    dead = StochasticTransition(func=lambda age: jnp.where(age >= 1, 1.0, 0.0))
    return ByAge(
        cases={
            0: {
                "retired": StochasticTransition(
                    func=lambda age: jnp.where(age >= 1, 0.0, 1.0)
                ),
                "dead": dead,
            },
            1: {"dead": dead},
        }
    )


def _work_regime(**overrides: Unpack[RegimeReplacement]) -> UserRegime:
    spec: RegimeReplacement = {
        "states": {"wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10)},
        "state_transitions": {"wealth": _next_wealth},
        "actions": {"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        "functions": {"utility": _utility_with_skill},
    }
    spec.update(overrides)
    return UserRegime(**spec)


def _retired_regime(**overrides: Unpack[RegimeReplacement]) -> UserRegime:
    spec: RegimeReplacement = {
        "states": {"wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10)},
        "state_transitions": {"wealth": _next_wealth},
        "actions": {"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        "functions": {"utility": _utility_plain},
    }
    spec.update(overrides)
    return UserRegime(**spec)


def _build_model(**model_slots: Unpack[_BroadcastModelKwargs]) -> Model:
    regimes = model_slots.pop(
        "regimes",
        {
            "work": _work_regime(),
            "retired": _retired_regime(),
            "dead": UserRegime(functions={"utility": lambda: 0.0}),
        },
    )
    return Model(
        regimes=regimes,
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "work"},
        edges={
            "work": Transition(
                targets={"retired": 0, "dead": (0, 1)}, law=_work_transition()
            ),
            "retired": Transition(
                targets={"retired": 0, "dead": (0, 1)}, law=_retired_transition()
            ),
        },
        # The regimes entry was popped above.
        **model_slots,  # ty: ignore[parameter-already-assigned]
    )


def _bonus(consumption: float) -> float:
    return 0.1 * consumption


def _income(wealth: float) -> float:
    return 0.05 * wealth


def _within_wealth(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def _below_cap(consumption: float) -> bool:
    return consumption <= 50.0


def test_merging_preserves_declared_axes_when_regime_storage_is_reversed() -> None:
    grid = DiscreteGrid(category_class=_Skill)
    regime = UserRegime(
        states={"z": grid, "a": grid},
        actions={"effort": grid, "choice": grid},
        constraints={"within_wealth": _within_wealth, "below_cap": _below_cap},
        functions={"utility": _utility_plain},
    )
    for slot in ("states", "actions", "constraints"):
        entries = getattr(regime, slot)
        object.__setattr__(regime, slot, frozendict(reversed(tuple(entries.items()))))
    regimes = frozendict({"dead": regime})
    laws, _ = bind_edge_laws(
        edges={},
        regimes=regimes,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
    )
    merged, _ = merge_model_slots(
        user_regimes=regimes,
        laws=laws,
        model_slots=ModelSlots(),
        model_order=ModelSlotOrder(),
    )
    assert merged["dead"].state_order == ("z", "a")
    assert merged["dead"].action_order == ("effort", "choice")
    assert merged["dead"].constraint_order == ("within_wealth", "below_cap")


def test_merge_model_slots_composes_each_slot_from_both_levels() -> None:
    """Model entries precede regime entries, masks drop out, and so do laws.

    A regime-level `None` masks the model entry of that name; a masked state
    takes its model-level law with it; a terminal regime takes no model-level
    law at all. The broadcast variables are the model-level states and actions
    each merged regime still carries.
    """
    work = UserRegime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10),
            "skill": None,
        },
        state_transitions={"wealth": _next_wealth},
        actions={"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        functions={"utility": _utility_plain, "bonus": None},
        constraints={"within_wealth": _within_wealth},
    )
    dead = UserRegime(functions={"utility": lambda: 0.0})
    regimes = {"work": work, "dead": dead}
    laws, _ = bind_edge_laws(
        edges={"work": {"dead": 0}},
        regimes=frozendict(regimes),
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
    )
    model_slots = ModelSlots(
        functions=frozendict({"bonus": _bonus, "income": _income}),
        constraints=frozendict({"below_cap": _below_cap}),
        states=frozendict(
            {
                "skill": DiscreteGrid(category_class=_Skill),
                "health": DiscreteGrid(category_class=_Skill),
            }
        ),
        state_transitions=frozendict(
            {
                "skill": fixed_transition("skill"),
                "health": fixed_transition("health"),
            }
        ),
        actions=frozendict({"effort": DiscreteGrid(category_class=_Skill)}),
    )

    merged, broadcast = merge_model_slots(
        user_regimes=frozendict(regimes),
        laws=laws,
        model_slots=model_slots,
        model_order=ModelSlotOrder(
            states=("skill", "health"), actions=("effort",), constraints=("below_cap",)
        ),
    )

    observed = {
        name: {
            "functions": frozenset(regime.functions),
            "constraints": regime.constraint_order,
            "states": regime.state_order,
            "state_transitions": frozenset(regime.state_transitions),
            "actions": regime.action_order,
        }
        for name, regime in merged.items()
    }
    assert (observed, dict(broadcast)) == (
        {
            "work": {
                "functions": frozenset({"income", "utility"}),
                "constraints": ("below_cap", "within_wealth"),
                "states": ("health", "wealth"),
                "state_transitions": frozenset({"health", "wealth"}),
                "actions": ("effort", "consumption"),
            },
            "dead": {
                "functions": frozenset({"bonus", "income", "utility"}),
                "constraints": ("below_cap",),
                "states": ("skill", "health"),
                "state_transitions": frozenset(),
                "actions": ("effort",),
            },
        },
        {
            "work": frozenset({"health", "effort"}),
            "dead": frozenset({"skill", "health", "effort"}),
        },
    )


def _age_bonus(age: float) -> FloatND:
    """A bonus every regime can compute, `dead` included, since all have an age."""
    return jnp.asarray(age * 0.01)


def test_model_functions_broadcast_to_every_regime() -> None:
    """A model-level function is part of every finalized regime."""
    model = _build_model(
        functions=frozendict({"bonus": _age_bonus}), output_only_functions=("bonus",)
    )
    assert all("bonus" in regime.functions for regime in model.user_regimes.values())


def test_model_level_utility_satisfies_completeness() -> None:
    """`utility` may arrive via the model-level broadcast.

    Under the exactly-one-level rule this requires every regime — including
    the terminal one — to share the broadcast utility.
    """

    def _bequest_compatible_utility(wealth: ContinuousState) -> FloatND:
        return jnp.log(wealth)

    model = _build_model(
        regimes={
            "work": _work_regime(functions={}),
            "retired": _retired_regime(functions={}),
            "dead": UserRegime(
                states={"wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10)},
                functions={},
            ),
        },
        functions=frozendict({"utility": _bequest_compatible_utility}),
    )
    assert all("utility" in regime.functions for regime in model.user_regimes.values())


def test_same_key_at_both_levels_raises() -> None:
    """A name defined at the model AND regime level is ambiguous."""
    with pytest.raises(ModelInitializationError, match=r"[Aa]mbiguous.*utility"):
        _build_model(functions=frozendict({"utility": _utility_plain}))


def test_none_masks_the_model_entry() -> None:
    """A regime-level `None` removes the broadcast entry for that regime."""
    model = _build_model(
        regimes={
            "work": _work_regime(),
            "retired": _retired_regime(
                functions={"utility": _utility_plain, "bonus": None}
            ),
            "dead": UserRegime(functions={"utility": lambda: 0.0}),
        },
        functions=frozendict({"bonus": _age_bonus}),
        output_only_functions=("bonus",),
    )
    assert "bonus" in model.user_regimes["work"].functions
    assert "bonus" not in model.user_regimes["retired"].functions


def test_dead_regime_can_mask_a_model_level_constraint() -> None:
    """A terminal regime can opt out of a constraint shared by living regimes."""

    def _borrowing_constraint(
        *, wealth: ContinuousState, consumption: ContinuousAction
    ) -> BoolND:
        return consumption <= wealth

    model = _build_model(
        regimes={
            "work": _work_regime(),
            "retired": _retired_regime(),
            "dead": UserRegime(
                functions={"utility": lambda: 0.0},
                constraints={"borrowing_constraint": None},
            ),
        },
        constraints=frozendict({"borrowing_constraint": _borrowing_constraint}),
    )

    assert "borrowing_constraint" in model.user_regimes["work"].constraints
    assert "borrowing_constraint" in model.user_regimes["retired"].constraints
    assert "borrowing_constraint" not in model.user_regimes["dead"].constraints


def test_mask_without_model_entry_raises() -> None:
    """Masking a name no model-level slot provides is an error."""
    with pytest.raises(ModelInitializationError, match=r"nothing to mask|no model"):
        _build_model(
            regimes={
                "work": _work_regime(functions={"bonus": None}),
                "retired": _retired_regime(),
                "dead": UserRegime(functions={"utility": lambda: 0.0}),
            },
        )


def test_broadcast_state_prunes_where_unused() -> None:
    """A broadcast state survives only in regimes whose DAG reads it."""
    model = _build_model(
        states=frozendict({"skill": DiscreteGrid(category_class=_Skill)}),
        state_transitions=frozendict({"skill": fixed_transition("skill")}),
    )
    assert "skill" in model.user_regimes["work"].states
    assert "skill" not in model.user_regimes["retired"].states
    assert model.pruned_variables["retired"] == frozenset({"skill"})
    assert model.pruned_variables["dead"] == frozenset({"skill"})


def test_cross_regime_rescue_keeps_handover_state() -> None:
    """A state unused in a regime's own DAG survives when a reachable target
    keeps it and the law toward that target reads it."""
    model = _build_model(
        regimes={
            "work": _work_regime(functions={"utility": _utility_plain}),
            "retired": _retired_regime(functions={"utility": _utility_with_skill}),
            "dead": UserRegime(functions={"utility": lambda: 0.0}),
        },
        states=frozendict({"skill": DiscreteGrid(category_class=_Skill)}),
        state_transitions=frozendict({"skill": fixed_transition("skill")}),
    )
    assert "skill" in model.user_regimes["retired"].states
    assert "skill" in model.user_regimes["work"].states
    assert "skill" not in model.user_regimes["dead"].states


def test_broadcast_action_prunes_where_unused() -> None:
    """A broadcast action survives only in regimes whose DAG reads it."""

    def _utility_with_effort(
        *, consumption: ContinuousAction, effort: DiscreteAction
    ) -> FloatND:
        return jnp.log(consumption) - 0.1 * effort

    model = _build_model(
        regimes={
            "work": _work_regime(functions={"utility": _utility_with_effort}),
            "retired": _retired_regime(),
            "dead": UserRegime(functions={"utility": lambda: 0.0}),
        },
        actions=frozendict({"effort": DiscreteGrid(category_class=_Skill)}),
    )
    assert "effort" in model.user_regimes["work"].actions
    assert "effort" not in model.user_regimes["retired"].actions
    assert "effort" in model.pruned_variables["retired"]


def test_broadcast_state_read_only_through_age_specialized_function_survives() -> None:
    """A broadcast state read only inside an `AgeSpecializedFunction` is not pruned.

    DAG-reachability pruning must resolve `AgeSpecializedFunction` markers before
    walking the DAG, the same way model-level variable-usage validation already
    does -- otherwise `get_ancestors` sees only the marker's generic
    `(*args, **kwargs)` signature and cannot tell the broadcast state is used.
    """

    def build_policy_bonus(age: float) -> Callable[[FloatND], FloatND]:
        def policy_bonus(bonus_base: ContinuousState) -> FloatND:
            return bonus_base + age

        return policy_bonus

    def policy_bonus_signature(age: float) -> float:
        return age

    def utility(*, consumption: ContinuousAction, policy_bonus: FloatND) -> FloatND:
        return jnp.log(consumption) + policy_bonus

    def zero_utility() -> float:
        return 0.0

    model = _build_model(
        regimes={
            "work": _work_regime(
                functions={
                    "utility": utility,
                    "policy_bonus": AgeSpecializedFunction(
                        build=build_policy_bonus, signature=policy_bonus_signature
                    ),
                }
            ),
            "retired": _retired_regime(),
            "dead": UserRegime(functions={"utility": zero_utility}),
        },
        states=frozendict(
            {"bonus_base": LinSpacedGrid(start=0.0, stop=1.0, n_points=3)}
        ),
        state_transitions=frozendict({"bonus_base": fixed_transition("bonus_base")}),
    )
    assert "bonus_base" in model.user_regimes["work"].states
    assert "bonus_base" not in model.pruned_variables["work"]


def test_sharded_state_may_be_pruned_from_a_regime_that_does_not_read_it() -> None:
    """Sharding follows pruning: only the regimes carrying the state get its axis."""
    model = _build_model(
        states=frozendict({"skill": DiscreteGrid(category_class=_Skill)}),
        state_transitions=frozendict({"skill": fixed_transition("skill")}),
        regimes={
            "work": _work_regime(),
            "retired": _retired_regime(),  # does not read skill
            "dead": UserRegime(functions={"utility": lambda: 0.0}),
        },
        execution_config=ExecutionConfig(sharded_states=("skill",)),
    )

    assert "skill" in model.pruned_variables["retired"]


def test_sharded_state_must_be_declared_at_model_level() -> None:
    """Execution configuration cannot create a device axis on a regime-only state."""
    with pytest.raises(ExecutionPlanningError, match="must name model-level states"):
        _build_model(execution_config=ExecutionConfig(sharded_states=("wealth",)))


@pytest.mark.parametrize(
    "grid",
    [
        LinSpacedGrid(start=0.0, stop=1.0, n_points=3),
        IrregSpacedGrid(n_points=3),
        Phased(
            solve=lambda: jnp.int32(0), simulate=DiscreteGrid(category_class=_Skill)
        ),
    ],
    ids=["concrete-continuous", "runtime-continuous", "carried-discrete"],
)
def test_unsupported_sharded_state_combinations_are_refused(
    *, grid: StateEntry
) -> None:
    """Unsupported and runtime grids are refused with the offending state name."""
    utility = (
        _utility_with_continuous_skill
        if isinstance(grid, ContinuousGrid)
        else _utility_with_skill
    )
    with pytest.raises(
        ExecutionPlanningError,
        match=(
            r"sharded_states \['skill'\].*sole sharded state, retained in every regime"
        ),
    ):
        _build_model(
            states=frozendict({"skill": grid}),
            state_transitions=frozendict({"skill": fixed_transition("skill")}),
            regimes={
                "work": _work_regime(functions={"utility": utility}),
                "retired": _retired_regime(functions={"utility": utility}),
                "dead": UserRegime(
                    states={"skill": None},
                    functions={"utility": lambda: 0.0},
                ),
            },
            execution_config=ExecutionConfig(sharded_states=("skill",)),
        )


def test_sharding_preserves_the_outcome_grid_object() -> None:
    """Execution placement travels beside the grid without replacing its definition."""
    grid = DiscreteGrid(category_class=_Skill)
    model = _build_model(
        states=frozendict({"skill": grid}),
        state_transitions=frozendict({"skill": fixed_transition("skill")}),
        regimes={
            "work": _work_regime(),
            "retired": _retired_regime(functions={"utility": _utility_with_skill}),
            "dead": UserRegime(functions={"utility": lambda: 0.0}),
        },
        execution_config=ExecutionConfig(sharded_states=("skill",)),
    )
    assert all(
        regime.solution.grids["skill"] is grid
        for regime in model._regimes.values()
        if "skill" in regime.solution.grids
    )


def test_model_broadcast_solves_and_simulates() -> None:
    """A model assembled from broadcast slots solves and simulates."""
    model = _build_model(
        states=frozendict({"skill": DiscreteGrid(category_class=_Skill)}),
        state_transitions=frozendict({"skill": fixed_transition("skill")}),
    )
    result = model.simulate(
        params={
            "work": {"discount_factor": 0.95},
            "retired": {"discount_factor": 0.95},
        },
        initial_conditions={
            "age": jnp.zeros(4),
            "wealth": jnp.full(4, 50.0),
            "skill": jnp.asarray([0, 1, 0, 1]),
            "regime_id": jnp.full(4, _RegimeId.work),
        },
        log_level="debug",
        seed=3,
    )
    df = result.to_dataframe(use_categorical_codes=True)
    work_rows = df.loc[df["regime_name"] == "work"].sort_values(["agent_id", "period"])
    values = work_rows.loc[work_rows["period"] == 0, "skill"]
    assert values.tolist() == [0, 1, 0, 1]


class _BroadcastModelKwargs(TypedDict, total=False):
    functions: Mapping[FunctionName, FunctionEntry]
    constraints: Mapping[FunctionName, ConstraintEntry]
    states: Mapping[StateName, StateEntry]
    state_transitions: Mapping[StateName, StateTransitionEntry]
    actions: Mapping[ActionName, ActionEntry]
    regimes: Mapping[RegimeName, UserRegime]
    execution_config: ExecutionConfig
    output_only_functions: tuple[FunctionName, ...]
