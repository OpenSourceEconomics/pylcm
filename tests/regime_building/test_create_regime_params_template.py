import inspect

from _lcm.params.regime_template import (
    create_regime_params_template,
)
from _lcm.regime_law import bind_regime_law
from _lcm.typing import DataclassInstance
from _lcm.utils.containers import ensure_containers_are_immutable
from lcm import Phased, fixed_transition
from lcm.grids import DiscreteGrid, IrregSpacedGrid
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
)
from tests.mock_regime import MockRegime


def test_create_params_without_processes(
    binary_category_class: type[DataclassInstance],
) -> None:
    regime = MockRegime(
        actions={
            "a": DiscreteGrid(category_class=binary_category_class),
        },
        states={
            "b": DiscreteGrid(category_class=binary_category_class),
        },
        state_transitions={"b": lambda b: b},
        functions={"utility": lambda a, b, c: None},  # noqa: ARG005
    )
    got = create_regime_params_template(
        user_regime=regime, law=bind_regime_law(transition=lambda: 0)
    )
    assert got == ensure_containers_are_immutable(
        {
            "koopmans_aggregator": {"discount_factor": "FloatND"},
            "utility": {"c": "no_annotation_found"},
            "next_b": {},
        }
    )


def test_create_regime_params_template_has_no_representative_age_argument() -> None:
    """Age specialization is resolved upstream, so the template is age-unaware.

    `normalize_age_specialization` replaces every `AgeSpecializedFunction` by its
    first-active concrete function before this runs, so the template reads concrete
    signatures directly and needs no `representative_age` argument.
    """
    params = inspect.signature(create_regime_params_template).parameters
    assert "representative_age" not in params


def test_create_params_reads_concrete_function_params(
    binary_category_class: type[DataclassInstance],
) -> None:
    """A concrete (normalized) function contributes its params under its name.

    After normalization the regime carries the concrete first-active function in
    place of any marker, so a real estimated parameter surfaces under its name with
    no marker handling in the template.
    """

    # The rate stays unannotated: the template records it as `no_annotation_found`.
    def net_income(*, a: DiscreteAction, b: DiscreteState, tax_rate) -> float:  # noqa: ARG001, ANN001
        return tax_rate

    regime = MockRegime(
        actions={"a": DiscreteGrid(category_class=binary_category_class)},
        states={"b": DiscreteGrid(category_class=binary_category_class)},
        state_transitions={"b": lambda b: b},
        functions={
            "utility": lambda a, b: None,  # noqa: ARG005
            "net_income": net_income,
        },
    )
    got = create_regime_params_template(
        user_regime=regime, law=bind_regime_law(transition=lambda: 0)
    )
    assert got["net_income"] == {"tax_rate": "no_annotation_found"}


def test_create_params_unions_phased_variant_params(
    binary_category_class: type[DataclassInstance],
) -> None:
    """`Phased` entries contribute the union of both variants' parameters."""

    # The rate stays unannotated: the template records it as `no_annotation_found`.
    def solve_income(*, a: DiscreteAction, b: DiscreteState, solve_rate) -> float:  # noqa: ARG001, ANN001
        return solve_rate

    def simulate_income(*, a: DiscreteAction, b: DiscreteState, simulate_rate) -> float:  # noqa: ARG001, ANN001
        return simulate_rate

    regime = MockRegime(
        actions={"a": DiscreteGrid(category_class=binary_category_class)},
        states={"b": DiscreteGrid(category_class=binary_category_class)},
        state_transitions={"b": lambda b: b},
        functions={
            "utility": lambda a, b: None,  # noqa: ARG005
            "net_income": Phased(solve=solve_income, simulate=simulate_income),
        },
    )
    got = create_regime_params_template(
        user_regime=regime, law=bind_regime_law(transition=lambda: 0)
    )
    assert got["net_income"] == {
        "solve_rate": "no_annotation_found",
        "simulate_rate": "no_annotation_found",
    }


def test_create_params_walks_a_phased_function_a_transition_reads(
    binary_category_class: type[DataclassInstance],
) -> None:
    """A transition may read a `Phased` function, and both variants are walked.

    `functions` and `state_transitions` both accept `Phased`, so a walk that
    follows a law through the functions it reads meets one either way. Both
    variants contribute their parameters.
    """

    # The rate stays unannotated: the template records it as `no_annotation_found`.
    def solve_adjustment(*, b: DiscreteState, solve_rate) -> float:  # noqa: ARG001, ANN001
        return solve_rate

    def simulate_adjustment(*, b: DiscreteState, simulate_rate) -> float:  # noqa: ARG001, ANN001
        return simulate_rate

    def next_b(adjustment: DiscreteState) -> DiscreteState:
        return adjustment

    regime = MockRegime(
        actions={"a": DiscreteGrid(category_class=binary_category_class)},
        states={"b": DiscreteGrid(category_class=binary_category_class)},
        state_transitions={"b": next_b},
        functions={
            "utility": lambda a, b: None,  # noqa: ARG005
            "adjustment": Phased(solve=solve_adjustment, simulate=simulate_adjustment),
        },
    )

    got = create_regime_params_template(
        user_regime=regime, law=bind_regime_law(transition=lambda: 0)
    )

    assert got["adjustment"] == {
        "solve_rate": "no_annotation_found",
        "simulate_rate": "no_annotation_found",
    }


def test_create_params_with_custom_W_no_extra_params() -> None:
    """A custom H with no extra params beyond utility and CE."""

    def custom_W(*, utility: float, CE: float) -> float:
        return utility + CE

    regime = MockRegime(
        actions={
            "a": None,
        },
        states={
            "b": None,
        },
        functions={"utility": lambda a, b, c: None},  # noqa: ARG005
        koopmans_aggregator=custom_W,
    )
    got = create_regime_params_template(
        user_regime=regime, law=bind_regime_law(transition=None)
    )
    assert got == ensure_containers_are_immutable(
        {"koopmans_aggregator": {}, "utility": {"c": "no_annotation_found"}}
    )


def test_default_H_with_state_named_discount_factor_is_allowed() -> None:
    """H params matching a state name are excluded from the template.

    pylcm wires state/action values through `states_actions_params` and
    filters into `W_kwargs` via the signature-derived `_H_accepted_params`.
    Names that match a state are therefore sourced from state values at
    runtime, not from the user-facing params dict, so they do not appear
    in the template.
    """
    regime = MockRegime(
        actions={"a": None},
        states={"discount_factor": None},
        state_transitions={"discount_factor": fixed_transition("discount_factor")},
        functions={"utility": lambda a, discount_factor: None},  # noqa: ARG005
    )
    got = create_regime_params_template(
        user_regime=regime,
        law=bind_regime_law(transition=lambda discount_factor: discount_factor),
    )
    assert got == ensure_containers_are_immutable(
        {
            "koopmans_aggregator": {},
            "utility": {},
            "next_discount_factor": {},
        }
    )


def test_custom_W_shadowing_state_is_allowed() -> None:
    """Custom H may declare a state in its signature to subscript it.

    This is how a model with a `pref_type` state can have a custom H that
    indexes a Series-valued param like `discount_factor_by_type[pref_type]`.
    The shadowed state name is excluded from the template and injected at
    call time from the state space.
    """

    def custom_W(*, utility: float, CE: float, wealth: float) -> float:
        return utility + wealth * CE

    regime = MockRegime(
        actions={"a": None},
        states={"wealth": None},
        functions={"utility": lambda a, wealth: None},  # noqa: ARG005
        koopmans_aggregator=custom_W,
    )
    got = create_regime_params_template(
        user_regime=regime, law=bind_regime_law(transition=None)
    )
    assert got == ensure_containers_are_immutable(
        {"koopmans_aggregator": {}, "utility": {}}
    )


def test_solve_simulate_pair_template_contains_union_of_params() -> None:
    """Template for a phase-variant (`Phased`) H contains params from both variants.

    The solve variant (`exponential_H`) takes `discount_factor`; the simulate
    variant (`beta_delta_H`) takes `beta` and `delta`. The template must contain
    all three so the user can provide a single flat params dict that satisfies
    both phases.
    """

    def exponential_h(*, utility: float, CE: float, discount_factor: float) -> float:
        return utility + discount_factor * CE

    def beta_delta_h(*, utility: float, CE: float, beta: float, delta: float) -> float:
        return utility + beta * delta * CE

    regime = MockRegime(
        actions={"a": None},
        states={"b": None},
        functions={"utility": lambda a, b: None},  # noqa: ARG005
        koopmans_aggregator=Phased(solve=exponential_h, simulate=beta_delta_h),
    )
    got = create_regime_params_template(
        user_regime=regime, law=bind_regime_law(transition=None)
    )
    assert set(got["koopmans_aggregator"]) == {"discount_factor", "beta", "delta"}


def test_regular_function_taking_state_as_argument_no_error(
    binary_category_class: type[DataclassInstance],
) -> None:
    """Regular functions that use states as arguments should not trigger the error."""
    regime = MockRegime(
        actions={
            "a": DiscreteGrid(category_class=binary_category_class),
        },
        states={
            "wealth": DiscreteGrid(category_class=binary_category_class),
        },
        state_transitions={"wealth": lambda wealth: wealth},
        functions={"utility": lambda a, wealth, risk_aversion: None},  # noqa: ARG005
    )
    got = create_regime_params_template(
        user_regime=regime, law=bind_regime_law(transition=lambda: 0)
    )
    assert got == ensure_containers_are_immutable(
        {
            "koopmans_aggregator": {"discount_factor": "FloatND"},
            "utility": {"risk_aversion": "no_annotation_found"},
            "next_wealth": {},
        }
    )


def test_state_transition_consuming_other_next_state_is_not_a_param(
    binary_category_class: type[DataclassInstance],
) -> None:
    """`next_<state>` names are exempt from param-template extraction.

    A state transition (here, `next_wealth`) that consumes another transition's
    output (here, `next_aime`) must not have `next_aime` classified as a
    regime-level fixed_param. dags resolves the chain at evaluation time
    (`get_next_state_function_for_solution` merges all transitions into a
    single dict before calling `concatenate_functions`).
    """

    def next_wealth(*, wealth: DiscreteState, next_aime: float) -> ContinuousState:
        return wealth + next_aime

    regime = MockRegime(
        actions={"a": DiscreteGrid(category_class=binary_category_class)},
        states={
            "wealth": DiscreteGrid(category_class=binary_category_class),
            "aime": DiscreteGrid(category_class=binary_category_class),
        },
        state_transitions={
            "wealth": next_wealth,
            "aime": lambda aime: aime,
        },
        functions={"utility": lambda a, wealth, aime: None},  # noqa: ARG005
    )
    got = create_regime_params_template(
        user_regime=regime, law=bind_regime_law(transition=lambda: 0)
    )
    assert got == ensure_containers_are_immutable(
        {
            "koopmans_aggregator": {"discount_factor": "FloatND"},
            "utility": {},
            "next_wealth": {},
            "next_aime": {},
        }
    )


def test_every_runtime_points_action_gets_a_points_slot_whatever_its_position(
    binary_category_class: type[DataclassInstance],
) -> None:
    """The first declared action is read like every other one."""

    def next_b(b: DiscreteState) -> DiscreteState:
        return b

    def utility(*, x: ContinuousAction, a: DiscreteAction, b: DiscreteState) -> FloatND:
        return x + a + b

    def stay() -> int:
        return 0

    regime = MockRegime(
        actions={
            "x": IrregSpacedGrid(n_points=3),
            "a": DiscreteGrid(category_class=binary_category_class),
        },
        states={"b": DiscreteGrid(category_class=binary_category_class)},
        state_transitions={"b": next_b},
        functions={"utility": utility},
    )
    got = create_regime_params_template(
        user_regime=regime, law=bind_regime_law(transition=stay)
    )
    assert tuple(got["x"]) == ("points",)
    assert str(got["x"]["points"]) == "Float1D"
