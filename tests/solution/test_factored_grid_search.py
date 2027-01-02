"""`FactoredGridSearch` agrees with `GridSearch` and refuses what it cannot solve.

Every model is built twice: once as declared, with `GridSearch`, and once with every
regime that declares `GridSearch` switched to `FactoredGridSearch`. Both are solved by
`model.solve()`, and every period's values must agree.
"""

import contextlib
import dataclasses
import functools
import itertools
import math
import os
import pickle
import subprocess
import sys
import textwrap
from collections.abc import Callable, Generator, Hashable, Mapping
from pathlib import Path
from typing import Concatenate, Literal, cast

import cloudpickle
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from beartype.roar import BeartypeCallHintParamViolation
from numpy.testing import assert_array_almost_equal as aaae

import lcm
from _lcm.bellman_compiler import rules
from _lcm.bellman_compiler.backend import codegen
from _lcm.bellman_compiler.backend.planner import BellmanPlan, Schedule, StepId
from _lcm.bellman_compiler.frontend.aggregators import is_discounted_sum
from _lcm.bellman_compiler.frontend.binding import Bound, bind, regime_probabilities
from _lcm.bellman_compiler.frontend.context import ModelContext, NotRepresentable
from _lcm.bellman_compiler.frontend.support import aggregation, unsupported
from _lcm.bellman_compiler.ir import facts
from _lcm.bellman_compiler.ir.graph import (
    Aggregator,
    BellmanIR,
    Factor,
    LoweringHooks,
    Period,
    Var,
    VarName,
    VarValues,
    read_only_grid,
)
from _lcm.bellman_compiler.ir.params import FlatParamsView, ParamAddress, Params
from _lcm.bellman_compiler.ir.steps import EVAL_CHUNK, Koopmans, Step
from _lcm.bellman_compiler.primitives import build, env, koopmans, tables
from _lcm.bellman_compiler.primitives.env import Grids, block_coordinates, evaluate
from _lcm.bellman_compiler.primitives.registry import EvalContext
from _lcm.bellman_compiler.rules.graph import split_reads
from _lcm.bellman_compiler.rules.plan import elimination_order, stay_switch
from _lcm.bellman_compiler.solver import (
    adapter,
    admission,
    composition,
    model_context,
    program,
)
from _lcm.bellman_compiler.solver.admission import (
    CompiledGroup,
    PlanOptions,
)
from _lcm.certainty_equivalent import aggregates_nonlinearly
from _lcm.grids import Grid
from _lcm.regime_building.age_normalization import PeriodizedEconFunction
from _lcm.regime_building.decoupled import household_argmax_and_readout
from _lcm.solution.contract import SolverBuildContext
from _lcm.time import ModelTime
from _lcm.typing import ArgumentTree, EconFunctionArg
from _lcm.zero_safe import scaled_lottery_mean
from lcm import (
    AgeGrid,
    AgeSpecializedFunction,
    Decoupled,
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    JointTransition,
    LinearExpectation,
    LinSpacedGrid,
    Model,
    NormalIIDProcess,
    Periods,
    Phased,
    PowerMean,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm import shocks as lcm_shocks
from lcm.composition_actions import (
    CompositionAction,
    Consent,
    Destination,
    MutualConsent,
    PCOnActions,
    PCOnWeight,
    Transfer,
)
from lcm.exceptions import (
    ExecutionPlanningError,
    InvalidRegimeTransitionProbabilitiesError,
    InvalidValueFunctionError,
    ModelInitializationError,
    RegimeInitializationError,
    ShockDeclarationError,
    UnsupportedModelError,
)
from lcm.koopmans_aggregation import CESAggregator
from lcm.persistence import load_solution, save_solution
from lcm.shocks import MonteCarlo
from lcm.solver_api import ResultRetention, SolutionResult
from lcm.solvers import FactoredGridSearch, GridSearch, Solver
from lcm.taste_shocks import ExtremeValueTasteShocks
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    IntND,
    ReferenceName,
    RegimeName,
    ScalarInt,
    UserParams,
    UserParamsNode,
    ValueND,
)
from tests.conftest import DECIMAL_PRECISION, X64_ENABLED, assert_agrees_to_ulp
from tests.solution import test_renegotiation
from tests.test_models import factored_grid_search_models as fm
from tests.test_models import processes

type ModelAndParams = tuple[Model, UserParams]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("transition", [False, True])
def test_foreign_parameter_requires_a_unique_owner(
    *, reverse: bool, transition: bool
) -> None:
    def probability(*, weight: FloatND) -> frozendict[str, FloatND]:
        return frozendict({"destination": weight})

    owners = (("z", 0.3), ("a", 0.7))
    flat: FlatParamsView = frozendict(
        {
            name: frozendict({"weight": jnp.asarray(value)})
            for name, value in (owners[::-1] if reverse else owners)
        }
    )
    ctx = ModelContext(
        regime="source",
        user=Regime(),
        functions=frozendict(),
        constraints=frozendict(),
        lottery_order=frozendict(),
        transitions=frozendict(),
        regime_transition_probs=probability,
        current_plan=None,
        state_names=(),
        action_names=(),
        grids=frozendict(),
        fixed=frozendict(),
        terminal=False,
        targets=frozendict(),
        flat=flat,
        ages=jnp.arange(2),
        aggregator=None,
        certainty_equivalent=None,
    )

    def resolve(context: ModelContext) -> tuple[str, str]:
        selected = (
            regime_probabilities(context)["destination"].probabilities
            if transition
            else bind(
                fn=probability,
                name="probability",
                ctx=context,
                dag_names=frozenset(),
            )
        )
        return selected.runtime["weight"]

    with pytest.raises(NotRepresentable, match="weight"):
        resolve(ctx)
    assert resolve(dataclasses.replace(ctx, regime="z")) == ("z", "weight")
    unique = dataclasses.replace(ctx, flat=frozendict({"a": flat["a"]}))
    assert resolve(unique) == ("a", "weight")


def _lcm_examples() -> dict[str, Callable[[], ModelAndParams]]:
    from lcm import PowerMean  # noqa: PLC0415
    from lcm_examples import (  # noqa: PLC0415
        collective_household,
        epstein_zin,
        iskhakov_et_al_2017,
        mortality,
        stochastic_volatility,
        tiny,
    )

    return {
        # composition actions under `Consent` (the singles' formation, with a
        # counterparty) and `PCOnActions` (the couple's divorce)
        "collective_household": lambda: (
            collective_household.get_model(
                n_periods=4,
                wealth_n_points=8,
                consumption_n_points=6,
                solver=GridSearch(),
            ),
            collective_household.get_params(divorce_cost=0.5),
        ),
        "tiny": lambda: (tiny.get_model(solver=GridSearch()), tiny.get_params()),
        "mortality": lambda: (
            mortality.get_model(n_periods=4, solver=GridSearch()),
            mortality.get_params(n_periods=4),
        ),
        "iskhakov_et_al_2017": lambda: (
            iskhakov_et_al_2017.get_model.__wrapped__(n_periods=6),
            iskhakov_et_al_2017.get_params(n_periods=6),
        ),
        "stochastic_volatility": lambda: (
            stochastic_volatility.get_model.__wrapped__(solver=GridSearch()),
            stochastic_volatility.get_params(),
        ),
        "epstein_zin_power_mean": lambda: (
            epstein_zin.get_model(
                certainty_equivalent=PowerMean(), solver=GridSearch()
            ),
            epstein_zin.get_params(risk_aversion=2.0),
        ),
        "epstein_zin_expected_utility": lambda: (
            epstein_zin.get_model(certainty_equivalent=None, solver=GridSearch()),
            epstein_zin.get_params(risk_aversion=None),
        ),
    }


def _test_models() -> dict[str, Callable[[], ModelAndParams]]:
    from tests.test_models import (  # noqa: PLC0415
        independent_types,
        many_actions,
        stochastic,
        taste_shocks_toy,
    )

    cases: dict[str, Callable[[], ModelAndParams]] = {
        "stochastic": lambda: (
            stochastic.get_model.__wrapped__(n_periods=4),
            stochastic.get_params(n_periods=4),
        ),
        "independent_types": lambda: (
            independent_types.get_model(),
            independent_types.get_params(),
        ),
        "many_actions": lambda: (many_actions.get_model(), many_actions.get_params()),
        "taste_shocks_toy": lambda: (
            taste_shocks_toy.get_model(),
            taste_shocks_toy.get_params(scale=0.5),
        ),
    }
    return cases


def _building_block_models() -> dict[str, Callable[[], ModelAndParams]]:
    cases: dict[str, Callable[[], ModelAndParams]] = {
        "phased_law": fm.phased_model,
        "grid_points_from_params": fm.runtime_points_model,
        "switching_cost": fm.switching_cost_model,
        "switching_cost_changed": functools.partial(fm.switching_cost_model, "changed"),
        "switching_cost_function": functools.partial(
            fm.switching_cost_model, "cost_function"
        ),
        "two_targets": fm.two_target_model,
        "couple_equal_weights": fm.couple_model,
        "couple_wealth_weight": lambda: fm.couple_model(
            weights={"her": fm.wealth_weight, "him": 0.5}
        ),
        "couple_weight_parameter": fm.couple_weight_parameter_model,
        "couple_weight_time": lambda: fm.couple_model(
            weights={"her": fm.weight_by_age, "him": fm.weight_by_period}
        ),
        "couple_pareto_weights": lambda: fm.couple_model(
            weights={"her": 0.6, "him": 0.4}
        ),
        "couple_her_decides": lambda: fm.couple_model(weights={"her": 1.0, "him": 0.0}),
    }
    for rule in ("actions_stay", "actions_leave", "weight_stay", "weight_leave"):
        cases[f"divorce_{rule}"] = lambda rule=rule: fm.divorce_model(rule)
    for kind in ("lin", "log"):
        cases[f"piecewise_{kind}_grid"] = lambda kind=kind: fm.piecewise_grid_model(
            kind
        )
    for kind in ("iid", "ar1"):
        cases[f"normal_mixture_{kind}"] = lambda kind=kind: fm.mixture_process_model(
            kind
        )
    for edges in ("periods", "period_range", "age_range", "by_period"):
        cases[f"time_varying_wage_{edges}"] = lambda edges=edges: fm.temporal_model(
            edges
        )
    for law in ("resources", "savings"):
        cases[f"decorated_functions_{law}"] = lambda law=law: fm.function_model(law)
    for mode in ("clip_lookup", "clip_state"):
        cases[f"off_grid_{mode}"] = lambda mode=mode: fm.off_grid_model(mode)
    for kind in ("age", "period"):
        cases[f"{kind}_specialized"] = lambda kind=kind: fm.specialized_model(kind)
    for variant in (
        "lognormal",
        "uniform",
        "mixture",
        "qmc",
        "two",
        "user",
        "discrete",
    ):
        cases[f"current_shocks_{variant}"] = lambda variant=variant: fm.shock_model(
            variant
        )
    for kind in ("cara", "entropic"):
        cases[f"certainty_equivalent_{kind}"] = lambda kind=kind: (
            fm.certainty_equivalent_model(kind)
        )
    return (
        cases
        | _joint_transition_models()
        | _divorce_variant_models()
        | _observed_shock_models()
        | _review_models()
        | _staged_models()
        | _aggregator_models()
        | _conditional_action_models()
        | _weight_state_models()
        | {"term_indexed": fm.indexed_term_model}
    )


def _weight_state_models() -> dict[str, Callable[[], ModelAndParams]]:
    """Couples whose Pareto weight is a state, which may move before they separate."""
    couples = (
        "stay",
        "leave",
        "his_share",
        "no_rule",
        "on_actions",
        "available",
        "weight_params",
        "own_shock",
        "observed",
    )
    return {
        f"weight_state_{variant}": functools.partial(
            fm.weight_state_model, variant=variant
        )
        for variant in couples
    } | {
        f"weight_state_formation_{variant}": functools.partial(
            fm.weight_state_formation_model, variant=variant
        )
        for variant in ("shared", "all_draw")
    }


def _conditional_action_models() -> dict[str, Callable[[], ModelAndParams]]:
    """Models with an action that is active under some discrete actions only."""
    variants = (
        "plain",
        "interior",
        "two_conditions",
        "two_actions",
        "unread",
        "taste_shocks",
        "current_shocks",
        "decoupled",
    )
    return {
        f"conditional_action_{variant}": lambda variant=variant: (
            fm.conditional_action_model(variant)
        )
        for variant in variants
    } | {"conditional_action_divorce": fm.conditional_action_divorce_model}


def _staged_models() -> dict[str, Callable[[], ModelAndParams]]:
    """Models with two stages, whose edges stay in the period at every age or some."""
    return {
        f"stages_{variant}": lambda variant=variant: fm.staged_model(variant)
        for variant in (
            "linked",
            "sometimes_linked",
            "linked_entropic",
            "sometimes_linked_entropic",
        )
    }


def _aggregator_models() -> dict[str, Callable[[], ModelAndParams]]:
    """Koopmans aggregators of the user's own, alone and with other constructs."""
    combined = {
        "shocks": (fm.aggregator_shock_model, ("param", "age")),
        "taste_shocks": (
            fm.aggregator_taste_shock_model,
            ("param", "decoupled", "decoupled_myopic"),
        ),
        "couple": (fm.aggregator_couple_model, ("param", "undiscounted", "age")),
        "entropic": (
            fm.aggregator_certainty_equivalent_model,
            ("param", "curved", "decoupled", "decoupled_curved"),
        ),
    }
    return {
        f"aggregator_{variant}": functools.partial(fm.aggregator_model, variant)
        for variant in fm.AGGREGATORS
    } | {
        f"aggregator_{kind}_{variant}": functools.partial(build, variant)
        for kind, (build, variants) in combined.items()
        for variant in variants
    }


def _review_models() -> dict[str, Callable[[], ModelAndParams]]:
    """Models whose values once differed from `GridSearch`, or that failed to solve."""
    cases: dict[str, Callable[[], ModelAndParams]] = {
        "shock_in_a_split_term": fm.shock_term_model,
        "regime_law_reads_a_function": fm.law_reads_function_model,
        "eight_actions": fm.eight_actions_model,
        "taste_shocks_six_actions": fm.taste_shocks_six_actions_model,
        "couple_action_only_a_constraint_reads": lambda: fm.couple_model(effort=True),
        "regime_law_checks_its_age": fm.checked_regime_law_model,
        "utility_reads_a_float_and_a_code_shock": fm.float_and_code_shock_model,
    }
    for coordinate in ("age", "period"):
        cases[f"joint_support_reads_{coordinate}"] = lambda coordinate=coordinate: (
            fm.timed_support_model(coordinate)
        )
    for readers in ("two_regimes", "one_regime", "utility"):
        cases[f"shock_groups_share_a_parameter_{readers}"] = lambda readers=readers: (
            fm.shared_shock_parameter_model(readers)
        )
    for variant in (
        "constant_summand",
        "leisure_product",
        "negated",
        "integer_cast",
        "loop",
        "mapping_leaf",
        "age",
        "array_function",
        "tuple_function",
        "one_entry_tuple",
        "mapping_function",
        "one_entry_mapping",
        "weight_named",
    ):
        cases[f"utility_{variant}"] = lambda variant=variant: fm.utility_variant_model(
            variant
        )
    for variant in (
        "discount_factor",
        "interest_rate",
        "grid_points",
        "taste_shock_scale",
    ):
        cases[f"fixed_{variant}"] = lambda variant=variant: fm.fixed_params_model(
            variant
        )
    return cases


def _divorce_variant_models() -> dict[str, Callable[[], ModelAndParams]]:
    return {
        f"divorce_into_{variant}": lambda variant=variant: fm.divorce_variant_model(
            variant
        )
        for variant in (
            "fixed_rate",
            "age_bonus",
            "decoupled",
            "runtime_points",
            "discrete_state",
        )
    }


def _observed_shock_models() -> dict[str, Callable[[], ModelAndParams]]:
    """Composition actions whose destinations draw shocks that the decision sees."""
    divorces = ("one", "both", "two", "weight", "hidden", "own", "shared")
    formations = (
        "plain",
        "divorce",
        "shared",
        "utility_reads",
        "helper_reads",
        "all_draw",
        "couple_lacks",
    )
    return {
        f"observed_divorce_{variant}": functools.partial(
            fm.observed_divorce_model, variant
        )
        for variant in divorces
    } | {
        f"observed_formation_{variant}": functools.partial(
            fm.observed_formation_model, variant
        )
        for variant in formations
    }


def _joint_transition_models() -> dict[str, Callable[[], ModelAndParams]]:
    cases: dict[str, Callable[[], ModelAndParams]] = {
        "joint_transition_couple": fm.joint_transition_couple_model
    }
    for support in ("literal", "callable", "phased"):
        cases[f"joint_transition_{support}"] = lambda support=support: (
            fm.joint_transition_model(support)
        )
    return cases


CASES: dict[str, Callable[[], ModelAndParams]] = {
    **_building_block_models(),
    **_test_models(),
    **_lcm_examples(),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_values_agree_with_grid_search(case: str) -> None:
    """Every period's values agree with `GridSearch`'s to a few units in the last place.

    Both solvers evaluate the same Bellman equation on the same grids; the factored
    plan sums and maximizes in a different order, so values agree to rounding at the
    scale of the value function, and the infeasible (-inf) cells are the same.
    """
    model, params = CASES[case]()
    with _factored_regimes():
        factored_model, _ = CASES[case]()
    _assert_switched(factored_model)
    _assert_agree(
        got=_values(model=factored_model, params=params),
        expected=_values(model=model, params=params),
    )


# Cases covering every decision path: max, stay/switch, smoothed max, current shocks,
# lotteries, processes, off-grid reads, simulation-phase transitions, the members'
# common choice and the composition rules (divorce, formation by consent).
SIMULATED = (
    "aggregator_curved_age_state",
    "aggregator_curved_phased",
    "aggregator_decoupled",
    "aggregator_decoupled_curved",
    "aggregator_decoupled_phased",
    "aggregator_phased",
    "aggregator_taste_shocks_decoupled",
    "collective_household",
    "conditional_action_interior",
    "conditional_action_two_conditions",
    "joint_transition_callable",
    "joint_transition_couple",
    "joint_transition_literal",
    "joint_transition_phased",
    "couple_her_decides",
    "couple_pareto_weights",
    "divorce_actions_leave",
    "divorce_weight_stay",
    "current_shocks_two",
    "epstein_zin_power_mean",
    "iskhakov_et_al_2017",
    "many_actions",
    "mortality",
    "normal_mixture_ar1",
    "observed_divorce_one",
    "off_grid_clip_state",
    "phased_law",
    "stages_linked",
    "stages_sometimes_linked",
    "stochastic",
    "switching_cost",
    "taste_shocks_toy",
    "tiny",
    "weight_state_stay",
)


@pytest.mark.parametrize("case", SIMULATED)
def test_simulation_agrees_with_grid_search(case: str) -> None:
    """Agents simulated from the same draws make the same choices under both solvers.

    Simulation recomputes each agent's choice from the stored values, as for
    `GridSearch`: states and actions agree exactly and values to rounding.
    """
    model, params = CASES[case]()
    with _factored_regimes():
        factored_model, _ = CASES[case]()
    _assert_switched(factored_model)
    initial_conditions = _initial_conditions(model)
    expected = _simulate(
        model=model, params=params, initial_conditions=initial_conditions
    )
    got = _simulate(
        model=factored_model, params=params, initial_conditions=initial_conditions
    )
    _assert_simulations_agree(got=got, expected=expected)


# Cases whose regimes have states to loop over, covering every step kind a loop can
# enclose: max, stay/switch, smoothed max, current shocks, lotteries, shared tables.
LOOPED = (
    "aggregator_curved_age_state",
    "aggregator_decoupled",
    "aggregator_decoupled_curved",
    "aggregator_taste_shocks_decoupled",
    "couple_pareto_weights",
    "divorce_actions_stay",
    "joint_transition_callable",
    "current_shocks_two",
    "epstein_zin_power_mean",
    "iskhakov_et_al_2017",
    "mortality",
    "normal_mixture_ar1",
    "stochastic",
    "switching_cost",
    "taste_shocks_toy",
    "two_targets",
    "weight_state_no_rule",
    "weight_state_stay",
)


# Which of admission's loop nests a looped test forces.
type LoopDepth = Literal["widest", "deepest"]


@pytest.mark.parametrize("depth", ["widest", "deepest"])
@pytest.mark.parametrize("case", LOOPED)
def test_looped_schedules_agree_with_grid_search(
    *, case: str, depth: LoopDepth, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plans run in loops over the states solve and simulate as `GridSearch` does.

    A budget too small for the whole tables makes admission loop over state axes;
    these models fit any device, so loops are forced instead: the widest single loop
    admission would try first, or its deepest nest (up to three loops, the narrowest
    widths). Simulation recomputes the choices from the looped plan's values.
    """
    model, params = CASES[case]()
    initial_conditions = _initial_conditions(model)
    expected_values = _values(model=model, params=params)
    expected = _simulate(
        model=model, params=params, initial_conditions=initial_conditions
    )
    monkeypatch.setattr(admission, "auto_schedules", _looped(depth=depth))
    admitted = _record_admitted(monkeypatch)
    with _factored_regimes():
        factored_model, _ = CASES[case]()
    _assert_agree(
        got=_values(model=factored_model, params=params), expected=expected_values
    )
    assert any(group.plan.schedule.loops for group in admitted), "no plan was looped"
    got = _simulate(
        model=factored_model, params=params, initial_conditions=initial_conditions
    )
    _assert_simulations_agree(got=got, expected=expected, values=False)


# Every candidate plan of these regimes is solved; with the rules named, disabled.
CANDIDATES: dict[str, tuple[str, tuple[rules.RuleName, ...]]] = {
    "aggregator_action": ("aggregator_action", ()),
    "aggregator_curved_action": ("aggregator_curved_action", ()),
    "aggregator_decoupled": ("aggregator_decoupled", ()),
    "aggregator_decoupled_brute_force": ("aggregator_decoupled", rules.ALL_RULES),
    "aggregator_decoupled_curved": ("aggregator_decoupled_curved", ()),
    "aggregator_taste_shocks_decoupled": ("aggregator_taste_shocks_decoupled", ()),
    "conditional_action_two_actions": ("conditional_action_two_actions", ()),
    "couple_pareto_weights": ("couple_pareto_weights", ()),
    "current_shocks_two": ("current_shocks_two", ()),
    # every factor over the full product: the current shocks' weight still spans
    # no action, since its sum runs outside the max
    "current_shocks_brute_force": ("current_shocks_two", rules.ALL_RULES),
    "iskhakov_et_al_2017": ("iskhakov_et_al_2017", ()),
    "iskhakov_et_al_2017_declared_scopes": ("iskhakov_et_al_2017", ("scopes",)),
    "joint_transition_callable": ("joint_transition_callable", ()),
    "many_actions": ("many_actions", ()),
    "mortality_brute_force": ("mortality", rules.ALL_RULES),
    "stochastic": ("stochastic", ()),
    "switching_cost": ("switching_cost", ()),
    "taste_shocks_six_actions": ("taste_shocks_six_actions", ()),
    "taste_shocks_toy": ("taste_shocks_toy", ()),
    "two_targets": ("two_targets", ()),
    "weight_state_no_rule": ("weight_state_no_rule", ()),
    "weight_state_no_rule_brute_force": ("weight_state_no_rule", rules.ALL_RULES),
}

# The candidate case in which each rule must apply to at least one admitted plan.
RULE_WITNESSES: dict[rules.RuleName, str] = {
    "scopes": "many_actions",
    "declared_scopes": "iskhakov_et_al_2017_declared_scopes",
    "additive_split": "many_actions",
    "split_reads": "two_targets",
    "early_expectation": "many_actions",
    "elimination_order": "many_actions",
    "stay_switch_split": "switching_cost",
    "shared_draws": "two_targets",
    "target_mixing": "two_targets",
}


def test_every_rule_has_a_witness() -> None:
    """Each rule applies, checked against `GridSearch`, in some candidate case."""
    assert set(RULE_WITNESSES) == set(rules.ALL_RULES)
    assert set(RULE_WITNESSES.values()) <= set(CANDIDATES)


@pytest.mark.parametrize("candidate_case", sorted(CANDIDATES))
def test_every_candidate_plan_agrees_with_grid_search(
    *, candidate_case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every plan the planner offers computes `GridSearch`'s values, not one only.

    Admission takes the cheapest candidate that fits; the others (other action orders,
    targets mixed or kept separate, reads split or not) are exact too, and a budget
    may pick any of them. Each is forced to the front in turn and solved; the rules
    this case witnesses must apply to one of them.
    """
    case, disabled = CANDIDATES[candidate_case]
    model, params = CASES[case]()
    expected = _values(model=model, params=params)
    monkeypatch.setattr(
        program,
        "PlanOptions",
        functools.partial(PlanOptions, disable_rules=disabled),
    )
    admitted = _record_admitted(monkeypatch)
    sizes: list[int] = []
    applied: set[str] = set()
    rotation = 0
    while rotation == 0 or rotation < max(sizes):
        monkeypatch.setattr(
            admission, "_candidates", _rotated(rotation=rotation, sizes=sizes)
        )
        admitted.clear()
        with _factored_regimes():
            factored_model, _ = CASES[case]()
        _assert_agree(
            got=_values(model=factored_model, params=params), expected=expected
        )
        assert admitted, "no plan was admitted"
        for group in admitted:
            assert group.candidate == 0, "the forced candidate was not admitted"
            assert group.brute_force == (not set(rules.ALL_RULES) - set(disabled))
            applied |= {d.rule for d in group.plan.decisions if d.status == "applied"}
        rotation += 1
    witnessed = {r for r, c in RULE_WITNESSES.items() if c == candidate_case}
    assert witnessed <= applied, f"never applied: {sorted(witnessed - applied)}"


def _process_grid_from_params_models() -> dict[str, Callable[[], ModelAndParams]]:
    from lcm_examples import precautionary_savings  # noqa: PLC0415

    cases: dict[str, Callable[[], ModelAndParams]] = {
        "precautionary_savings": lambda: (
            precautionary_savings.get_model.__wrapped__(
                n_periods=4, shock_type="rouwenhorst", solver=GridSearch()
            ),
            precautionary_savings.get_params(
                shock_type="rouwenhorst", sigma=0.2, rho=0.9
            ),
        ),
    }
    for dist in ("uniform", "normal", "lognormal", "tauchen", "rouwenhorst"):
        cases[f"processes_{dist}"] = lambda dist=dist: (
            processes.get_model.__wrapped__(n_periods=4, distribution_type=dist),
            _well_conditioned(processes.get_params(dist)),
        )
        cases[f"processes_two_regimes_{dist}"] = lambda dist=dist: (
            processes.get_multi_regime_model(
                n_periods=6, distribution_type=dist, execution_config=ExecutionConfig()
            ),
            _well_conditioned(processes.get_multi_regime_params(dist)),
        )
    return cases


def _well_conditioned(params: UserParams) -> UserParams:
    """Return `params` with an AR(1) income's `sigma` lowered to 0.1.

    Next wealth adds `exp(income)` and is read with linear extrapolation on a wealth
    grid from 1 to 5. At the models' `sigma=1` (`rho=0.975`) the income nodes reach
    about +-13, so the reads extrapolate some 4e5 off the grid and amplify the
    rounding of `exp` (which differs by an ULP between any two compiled programs) to
    about 1e-5 in the values (the brute-force plan, `GridSearch`'s computation, is
    off by 1e-13). At 0.1 the nodes stay near the grid and the solvers agree to the
    last places; `test_an_ar1_read_far_off_the_grid_agrees_with_grid_search_to_its_
    conditioning` compares the models at their own `sigma`.
    """
    out = dict(params)
    for regime, values in params.items():
        income = values.get("income") if isinstance(values, Mapping) else None
        if (
            isinstance(values, Mapping)
            and isinstance(income, Mapping)
            and "rho" in income
        ):
            out[regime] = {**values, "income": {**income, "sigma": 0.1}}
    return out


PROCESS_GRID_FROM_PARAMS = _process_grid_from_params_models()


@pytest.mark.parametrize("case", sorted(PROCESS_GRID_FROM_PARAMS))
def test_a_process_grid_from_the_parameters_agrees_with_grid_search(
    case: str,
) -> None:
    """A process whose parameters arrive with `params` is solved as by `GridSearch`.

    Its nodes are unknown when the model is built; pylcm computes them from the
    parameters when it solves and passes them to the program as the state's grid.
    """
    model, params = PROCESS_GRID_FROM_PARAMS[case]()
    with _factored_regimes():
        factored_model, _ = PROCESS_GRID_FROM_PARAMS[case]()
    _assert_switched(factored_model)
    _assert_agree(
        got=_values(model=factored_model, params=params),
        expected=_values(model=model, params=params),
    )


# Relative to the largest value: ten times the gap the far-off-grid reads open
# (3e-5 at most), and far below what a wrong node or weight moves a value by.
_FAR_OFF_GRID_RTOL = 1e-4


@pytest.mark.skipif(not X64_ENABLED, reason="extrapolation amplifies fp32 rounding")
@pytest.mark.parametrize("dist", ["tauchen", "rouwenhorst"])
@pytest.mark.parametrize("n_regimes", [1, 2])
def test_an_ar1_read_far_off_the_grid_agrees_with_grid_search_to_its_conditioning(
    *, dist: Literal["tauchen", "rouwenhorst"], n_regimes: int
) -> None:
    """The AR(1) models at their own `sigma=1` agree with `GridSearch` to 1e-4.

    There the next wealth lands some 4e5 off its grid (see `_well_conditioned`), and
    the extrapolation amplifies the one-ULP rounding of `exp` between two compiled
    programs to about 1e-5 of the values; the bound is set by that conditioning, not
    by the solvers.
    """

    def build() -> ModelAndParams:
        if n_regimes == 2:
            return processes.get_multi_regime_model(
                n_periods=6, distribution_type=dist, execution_config=ExecutionConfig()
            ), processes.get_multi_regime_params(dist)
        return processes.get_model.__wrapped__(
            n_periods=4, distribution_type=dist
        ), processes.get_params(dist)

    model, params = build()
    with _factored_regimes():
        factored_model, _ = build()
    _assert_switched(factored_model)
    got = _values(model=factored_model, params=params)
    expected = _values(model=model, params=params)
    assert got.keys() == expected.keys()
    scale = max(
        float(np.max(np.abs(v[np.isfinite(v)]), initial=0.0))
        for v in map(np.asarray, expected.values())
    )
    for key, value in expected.items():
        np.testing.assert_allclose(
            np.asarray(got[key]),
            np.asarray(value),
            rtol=0.0,
            atol=_FAR_OFF_GRID_RTOL * scale,
            err_msg=f"{key}",
        )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            {
                "rule": MutualConsent(
                    transfer=Transfer(
                        name="share",
                        candidates=LinSpacedGrid(start=0.0, stop=1.0, n_points=3),
                        default=fm.half,
                        increasing_favours="her",
                    )
                )
            },
            "MutualConsent",
        ),
        ({"nodes": MonteCarlo(n=4, seed=0)}, "`nodes`"),
    ],
)
def test_a_composition_action_beyond_the_lowered_rules_is_refused(
    *, change: Mapping[str, MutualConsent | MonteCarlo], match: str
) -> None:
    """Mutual consent and sampled outside options are refused."""
    model, _ = fm.divorce_model("actions_stay")
    regimes = dict(model.user_regimes)
    couple = regimes["couple"]
    declaration = cast("CompositionAction", couple.composition_action)
    regimes["couple"] = dataclasses.replace(
        couple,
        composition_action=dataclasses.replace(declaration, **change),
    )
    reason = composition.unsupported_composition(
        regime="couple", user_regimes=frozendict(regimes), ages=ModelTime(n_steps=4)
    )
    assert reason is not None
    assert match in reason


def _sum_of_actions(*, first: FloatND, second: FloatND) -> FloatND:
    return first + second


@pytest.mark.parametrize("names", [("first", "second"), ("second", "first")])
def test_the_refusal_names_every_unsupported_action(
    names: tuple[str, str],
) -> None:
    """Every unsupported grid is named, whatever the order the regime declares."""
    regime = Regime(
        actions={
            name: LinSpacedGrid(start=0, stop=1, n_points=2, off_grid="raise")
            for name in names
        },
        functions={"utility": _sum_of_actions},
    )
    assert unsupported(regime) == (
        "'first' declares off_grid='raise' (needs GridSearch's landing counts); "
        "'second' declares off_grid='raise' (needs GridSearch's landing counts)"
    )


def test_the_grid_inside_a_conditional_action_is_checked() -> None:
    """A conditional action does not hide a grid the solver does not support."""
    regime = Regime(
        actions={
            "work": DiscreteGrid(category_class=fm.Work),
            "hours": lcm.ConditionalAction(
                grid=LinSpacedGrid(start=0, stop=1, n_points=2, off_grid="raise"),
                active_when={"work": fm.Work.yes},
                inactive_value=0.0,
            ),
        },
        functions={"utility": _hours_alone},
    )
    assert unsupported(regime) == (
        "'hours' declares off_grid='raise' (needs GridSearch's landing counts)"
    )


def _hours_alone(*, hours: FloatND) -> FloatND:
    return hours


@lcm.categorical(ordered=False)
class _PhaseFormationRegimes:
    single_her: ScalarInt
    single_him: ScalarInt
    couple: ScalarInt
    apart_her: ScalarInt
    apart_him: ScalarInt


@lcm.categorical(ordered=True)
class _PhaseFormationBinary:
    low: ScalarInt
    high: ScalarInt


def _phase_her_single() -> FloatND:
    return jnp.asarray(4.0)


def _phase_him_single() -> FloatND:
    return jnp.asarray(1.0)


def _phase_her_apart() -> FloatND:
    return jnp.asarray(4.5)


def _phase_her_solve(*, eps: IntND, eta: IntND) -> FloatND:
    return 2.0 + 2.0 * eps + 4.0 * eta


def _phase_her_simulate(*, eps: IntND) -> FloatND:
    return 4.0 + 2.0 * eps


def _phase_him_couple() -> FloatND:
    return jnp.asarray(7.0)


def _phase_information_model(
    *,
    solver: GridSearch | FactoredGridSearch,
    observe_eta: bool,
    phased: bool,
    unused_group: bool = False,
) -> lcm.Model:
    """Build a one-action couple with a phase-specific information requirement."""
    her_utility = (
        lcm.Phased(solve=_phase_her_solve, simulate=_phase_her_simulate)
        if phased
        else _phase_her_solve
    )
    group_shocks = (("eps_group", "eps"), ("eta_group", "eta"))
    if unused_group:
        group_shocks = (*group_shocks, ("unused_group", "unused"))
    shocks = {
        group: lcm_shocks.ShockGroup(
            shocks={
                shock: lcm_shocks.Discrete(
                    categories=_PhaseFormationBinary, probs=(0.5, 0.5)
                )
            }
        )
        for group, shock in group_shocks
    }
    return lcm.Model(
        n_periods=1,
        regimes={
            "single_her": lcm.Regime(
                functions={"utility": _phase_her_single},
                composition_action=lcm.CompositionAction(
                    destinations={
                        "self": lcm.Destination(
                            regime="couple", role="her", projection={}
                        )
                    },
                    rule=lcm.Consent(
                        counterparty=lcm.Counterparty(
                            regime="single_him", role="him", projection={}
                        )
                    ),
                    observes=("eps", "eta") if observe_eta else ("eps",),
                ),
                solver=solver,
            ),
            "single_him": lcm.Regime(functions={"utility": _phase_him_single}),
            "couple": lcm.Regime(
                functions={
                    "utility": lcm.CollectiveUtility(
                        utilities={"her": her_utility, "him": _phase_him_couple},
                        tie_order=("her", "him"),
                    )
                },
                shocks=tuple(group for group, _ in group_shocks),
                composition_action=lcm.CompositionAction(
                    destinations={
                        "her": lcm.Destination(regime="apart_her", projection={}),
                        "him": lcm.Destination(regime="apart_him", projection={}),
                    },
                    rule=lcm.PCOnActions(),
                ),
            ),
            "apart_her": lcm.Regime(functions={"utility": _phase_her_apart}),
            "apart_him": lcm.Regime(functions={"utility": _phase_him_single}),
        },
        regime_id_class=_PhaseFormationRegimes,
        initial_nodes=lcm.InitialNodes(by_period={0: ("single_her",)}),
        edges={},
        shocks=shocks,
        execution_config=lcm.ExecutionConfig(device_memory_bytes=None),
    )


def _her_single_value(model: lcm.Model) -> np.ndarray:
    values = model.solve(params={}, log_level="off").values
    return np.asarray(values[0]["single_her"]).ravel()


@pytest.mark.parametrize("solver", [GridSearch(), FactoredGridSearch()])
@pytest.mark.parametrize("phased", [False, True])
def test_formation_requires_the_couples_solve_information(
    *, solver: GridSearch | FactoredGridSearch, phased: bool
) -> None:
    """A formed couple's solve policy cannot depend on an unobserved shock."""
    with pytest.raises(
        (RegimeInitializationError, UnsupportedModelError),
        match=r"unobserved decision information.*eta",
    ):
        _her_single_value(
            _phase_information_model(solver=solver, observe_eta=False, phased=phased)
        )


@pytest.mark.parametrize("solver", [GridSearch(), FactoredGridSearch()])
@pytest.mark.parametrize("unused_group", [False, True])
def test_formation_observes_only_information_used_by_the_couple(
    *, solver: GridSearch | FactoredGridSearch, unused_group: bool
) -> None:
    """Observed participation gives 5.5; an unread group need not be observed."""
    model = _phase_information_model(
        solver=solver, observe_eta=True, phased=False, unused_group=unused_group
    )
    aaae(_her_single_value(model), [5.5], decimal=DECIMAL_PRECISION)


@categorical(ordered=False)
class _LeavingRegimeId:
    stay: ScalarInt
    leave: ScalarInt


def _offered_utility(*, offer: FloatND) -> FloatND:
    return offer


def _outside_utility() -> FloatND:
    return jnp.asarray(0.0)


def _model_of_leaving(*, observes: tuple[str, ...]) -> Model:
    """Staying gives zero; leaving gives an offer that only `leave` draws."""
    return Model(
        n_periods=1,
        regimes={
            "stay": Regime(
                functions={"utility": _outside_utility},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(regime="leave", projection={}),
                    },
                    rule=PCOnActions(),
                    observes=observes,
                ),
                solver=FactoredGridSearch(),
            ),
            "leave": Regime(
                functions={"utility": _offered_utility}, shocks=("offers",)
            ),
        },
        regime_id_class=_LeavingRegimeId,
        initial_nodes=InitialNodes(by_period={0: ("stay",)}),
        edges={},
        shocks={
            "offers": lcm_shocks.ShockGroup(
                shocks={"offer": lcm_shocks.Normal(mu=0.0, sigma=1.0)},
                nodes=lcm_shocks.Product(offer=lcm_shocks.GaussHermite(n=2)),
            )
        },
    )


@pytest.mark.parametrize(("observes", "expected"), [(("offer",), 0.5), ((), 0.0)])
def test_the_choice_to_leave_uses_the_offer_it_observes(
    *, observes: tuple[str, ...], expected: float
) -> None:
    """Staying gives 0 and the offer is -1 or 1 with equal probability.

    Observed, the offer is taken only when it is 1: E max(0, offer) = 0.5. Not
    observed, the choice compares 0 with its mean: max(0, E offer) = 0.
    """
    model = _model_of_leaving(observes=observes)
    values = model.solve(params={}, log_level="off").values
    aaae(np.asarray(values[0]["stay"]).ravel(), [expected], decimal=DECIMAL_PRECISION)


@categorical(ordered=False)
class _DepartureRegimeId:
    stay: ScalarInt
    leave: ScalarInt
    end: ScalarInt


@categorical(ordered=True)
class _Barrier:
    open: ScalarInt
    closed: ScalarInt


def _standard_normals(*names: str) -> lcm_shocks.ShockGroup:
    """Independent standard normals, each with the nodes -1 and 1."""
    return lcm_shocks.ShockGroup(
        shocks={name: lcm_shocks.Normal(mu=0.0, sigma=1.0) for name in names},
        nodes=lcm_shocks.Product(
            **{name: lcm_shocks.GaussHermite(n=2) for name in names}
        ),
        order=names,
    )


def _solve_departure(
    *,
    solver: Solver,
    stay: Regime,
    leave: Regime,
    shocks: Mapping[str, lcm_shocks.ShockGroup],
    params: UserParams | None = None,
) -> np.ndarray:
    """Return the first period's value of `stay`, which may leave for `leave`."""
    model = Model(
        ages=AgeGrid(exact_values=(0, 1)),
        regimes={
            "stay": dataclasses.replace(stay, solver=solver),
            "leave": leave,
            "end": Regime(functions={"utility": _outside_utility}),
        },
        regime_id_class=_DepartureRegimeId,
        initial_nodes=InitialNodes(by_age={0: ("stay",)}),
        edges={"stay": {"end": 0}, "leave": {"end": 0}},
        shocks=shocks,
    )
    solution = model.solve(
        params={"discount_factor": 1.0, **(params or {})}, log_level="off"
    )
    return np.asarray(solution.values[0]["stay"]).ravel()


def _departure(
    *, observes: tuple[str, ...] = (), available: Callable[..., BoolND] | None = None
) -> CompositionAction:
    return CompositionAction(
        destinations={"self": Destination(regime="leave", projection={})},
        rule=PCOnActions(),
        observes=observes,
        available=available,
    )


def _ignores_the_weather(*, weather: FloatND) -> FloatND:
    return 0.0 * weather


def test_a_shock_group_the_decision_sees_in_part_is_refused() -> None:
    """`stay` reads `weather` only; `offer` of the same group stays hidden from it."""
    with pytest.raises(UnsupportedModelError, match=r"sees only .*'weather'.*'offers'"):
        _solve_departure(
            solver=FactoredGridSearch(),
            stay=Regime(
                functions={"utility": _ignores_the_weather},
                shocks=("offers",),
                composition_action=_departure(),
            ),
            leave=Regime(functions={"utility": _offered_utility}, shocks=("offers",)),
            shocks={"offers": _standard_normals("weather", "offer")},
        )


def _barrier_is_open(*, barrier: DiscreteState) -> BoolND:
    return barrier == _Barrier.open


@pytest.mark.parametrize("solver", [GridSearch(), FactoredGridSearch()])
def test_an_infeasible_shock_of_probability_zero_leaves_the_offer_open(
    solver: Solver,
) -> None:
    """The barrier is never closed, so the value is E max(0, offer) = 0.5."""
    value = _solve_departure(
        solver=solver,
        stay=Regime(
            functions={"utility": _outside_utility},
            composition_action=_departure(observes=("offer",)),
        ),
        leave=Regime(
            functions={"utility": _offered_utility},
            constraints={"open": _barrier_is_open},
            shocks=("offers", "barriers"),
        ),
        shocks={
            "offers": _standard_normals("offer"),
            "barriers": lcm_shocks.ShockGroup(
                shocks={
                    "barrier": lcm_shocks.Discrete(
                        categories=_Barrier, probs=jnp.array([1.0, 0.0])
                    )
                }
            ),
        },
    )
    aaae(value, [0.5], decimal=DECIMAL_PRECISION)


def _offer_is_finite(*, offer: FloatND) -> BoolND:
    return jnp.isfinite(offer)


def _by_offer(*, listens: BoolND) -> BoolND:
    return listens


@pytest.mark.parametrize("solver", [GridSearch(), FactoredGridSearch()])
@pytest.mark.parametrize("age_specialized", [False, True])
def test_a_decision_sees_a_shock_that_a_helper_of_its_rule_reads(
    *, solver: Solver, age_specialized: bool
) -> None:
    """`available` reads the offer through `listens`: E max(0, offer) = 0.5."""
    value = _solve_departure(
        solver=solver,
        stay=Regime(
            functions={
                "utility": _outside_utility,
                "listens": AgeSpecializedFunction(
                    build=lambda _age: _offer_is_finite, signature=lambda _age: 0
                )
                if age_specialized
                else _offer_is_finite,
            },
            shocks=("offers",),
            composition_action=_departure(available=_by_offer),
        ),
        leave=Regime(functions={"utility": _offered_utility}, shocks=("offers",)),
        shocks={"offers": _standard_normals("offer")},
    )
    aaae(value, [0.5], decimal=DECIMAL_PRECISION)


def _never(*, offer: FloatND) -> BoolND:
    return jnp.zeros_like(offer, dtype=bool)


@pytest.mark.parametrize("solver", [GridSearch(), FactoredGridSearch()])
def test_a_rule_reads_the_helper_of_its_own_age(solver: Solver) -> None:
    """Leaving is open at age 0 only: E max(0, offer) = 0.5 there, and 0 later.

    The rule is the only reader of the age-specialized helper.
    """
    model = Model(
        ages=AgeGrid(exact_values=(0, 1, 2, 3)),
        regimes={
            "stay": Regime(
                functions={
                    "utility": _outside_utility,
                    "listens": AgeSpecializedFunction(
                        build=lambda age: _offer_is_finite if age == 0 else _never,
                        signature=lambda age: age == 0,
                    ),
                },
                shocks=("offers",),
                composition_action=_departure(available=_by_offer),
                solver=solver,
            ),
            "leave": Regime(
                functions={"utility": _offered_utility}, shocks=("offers",)
            ),
            "end": Regime(functions={"utility": _outside_utility}),
        },
        regime_id_class=_DepartureRegimeId,
        initial_nodes=InitialNodes(by_age={0: ("stay",)}),
        edges={"stay": {"stay": (0, 1), "end": 2}, "leave": {"end": (0, 1, 2)}},
        shocks={"offers": _standard_normals("offer")},
    )
    values = model.solve(params={"discount_factor": 1.0}, log_level="off").values
    aaae(
        np.array([np.asarray(values[period]["stay"]).item() for period in range(3)]),
        [0.5, 0.0, 0.0],
        decimal=DECIMAL_PRECISION,
    )


def test_an_invalid_law_of_a_shock_only_the_destination_draws_is_reported() -> None:
    """The offer's standard deviation is negative."""
    with pytest.raises(ShockDeclarationError, match="invalid or unresolved"):
        _solve_departure(
            solver=FactoredGridSearch(),
            stay=Regime(
                functions={"utility": _outside_utility},
                composition_action=_departure(observes=("offer",)),
            ),
            leave=Regime(functions={"utility": _offered_utility}, shocks=("offers",)),
            shocks={
                "offers": lcm_shocks.ShockGroup(
                    shocks={"offer": lcm_shocks.Normal(mu=0.0)},
                    nodes=lcm_shocks.Product(offer=lcm_shocks.GaussHermite(n=2)),
                )
            },
            params={"offers": {"offer__sigma": -1.0}},
        )


def test_a_composition_action_into_another_stage_is_refused() -> None:
    """A destination of a later stage is read as its solved value, not lowered."""
    model, _ = fm.divorce_model("actions_stay")
    staged = ModelTime(
        n_steps=8,
        stages=(
            ("household", ("couple", "retired", "dead")),
            ("single", ("single_her", "single_him")),
        ),
    )
    reason = composition.unsupported_composition(
        regime="couple", user_regimes=model.user_regimes, ages=staged
    )
    assert reason is not None
    assert "another stage" in reason


@pytest.mark.parametrize(
    ("build", "regime"),
    [
        (functools.partial(fm.weight_state_model, variant="stay"), "couple"),
        (
            functools.partial(fm.weight_state_formation_model, variant="all_draw"),
            "single_her",
        ),
    ],
    ids=["couple", "formation"],
)
def test_the_pareto_weight_moves_before_the_members_separate(
    *, build: Callable[..., ModelAndParams], regime: RegimeName
) -> None:
    """Some couples stay together at another weight and would separate at their own."""
    with _factored_regimes():
        model, params = build()
        still, _ = build(moves=False)
    moved = _values(model=model, params=params)
    separated = _values(model=still, params=params)
    gains = [
        np.nan_to_num(moved[key] - separated[key], posinf=0.0)
        for key in moved
        if regime in key
    ]
    assert max(np.max(gain) for gain in gains) > 0.01


@pytest.mark.parametrize("tie", ["stay", "leave"])
@pytest.mark.parametrize(
    "values",
    [
        ((-3, 4), (-1, 3), (1, 2), (2, 1)),
        ((1, 2), (2, 1), (3, -1), (4, -3)),
        ((-1, -1), (1, 1), (2, 2), (-2, -2)),
        ((-2, 3), (-1, -1), (2, 2), (3, 1)),
        ((1, 1), (0, 2), (2, 0), (1, 1)),
    ],
)
def test_the_pareto_weight_walks_as_the_reference_does(
    *, values: tuple[tuple[int, int], ...], tie: Literal["stay", "leave"]
) -> None:
    """The couple stays at the first node both accept, and never crosses a refusal."""
    nodes = [
        test_renegotiation._reference_node(values=values, incumbent=i, tie=tie)
        for i in range(len(values))
    ]
    with _factored_regimes():
        model = test_renegotiation._model(values=values, tie=tie)
    solution = model.solve(params={}, log_level="off")
    np.testing.assert_array_equal(
        solution.values[0]["couple"],
        [(0, 0) if node is None else values[node] for node in nodes],
    )


@pytest.mark.parametrize("moves", [True, False])
def test_an_undefined_objective_is_no_refusal_to_stay(*, moves: bool) -> None:
    """A couple whose objective is NaN at a feasible choice does not separate silently.

    `GridSearch` stops such a solve too, naming the value it cannot compute.
    """
    case = test_renegotiation.NativeCase(name="nan", n=2, bad=1, kind="undefined_alt")
    with _factored_regimes():
        model = test_renegotiation.build_model(case=case)
        if not moves:
            couple = model.user_regimes["couple"]
            action = couple.composition_action
            assert action is not None
            model = Model(
                regimes={
                    **model.user_regimes,
                    "couple": dataclasses.replace(
                        couple,
                        composition_action=dataclasses.replace(
                            action, rule=PCOnWeight()
                        ),
                    ),
                },
                n_periods=1,
                edges={},
                initial_nodes=InitialNodes(by_period={0: "couple"}),
                regime_id_class=test_renegotiation.Household,
            )
    with pytest.raises(InvalidValueFunctionError):
        model.solve(params={}, log_level="off", runtime_checks=True)


@pytest.mark.parametrize("moves", [True, False])
def test_an_undefined_value_of_a_member_without_weight_is_no_refusal(
    *, moves: bool
) -> None:
    """A NaN of the member with Pareto weight zero stops the solve as well.

    The household's objective does not read that member's value, so it stays finite.
    """
    with _factored_regimes():
        base = test_renegotiation._model(values=((5, 5), (5, 5)))
        couple = base.user_regimes["couple"]
        action = couple.composition_action
        assert action is not None
        model = Model(
            regimes={
                **base.user_regimes,
                "couple": dataclasses.replace(
                    couple,
                    functions={
                        "utility": lcm.CollectiveUtility(
                            utilities={"f": _undefined_at_first_node, "m": _five},
                            tie_order=("f", "m"),
                            objective=lcm.ParetoObjective(
                                weights={"f": _node_share, "m": _node_rest}
                            ),
                        )
                    },
                    composition_action=action
                    if moves
                    else dataclasses.replace(action, rule=PCOnWeight()),
                ),
            },
            n_periods=1,
            edges={},
            initial_nodes=InitialNodes(by_period={0: "couple"}),
            regime_id_class=test_renegotiation._Household,
        )
    with pytest.raises(InvalidValueFunctionError):
        model.solve(params={}, log_level="off", runtime_checks=True)


def _undefined_at_first_node(*, mu: DiscreteState, choice: DiscreteAction) -> FloatND:
    return jnp.where(mu == 0, jnp.nan, 5.0 + 0.0 * choice)


def _five(*, choice: DiscreteAction) -> FloatND:
    return 5.0 + 0.0 * choice


def _node_share(*, mu: DiscreteState) -> FloatND:
    return 1.0 * mu


def _node_rest(*, mu: DiscreteState) -> FloatND:
    return 1.0 - mu


@pytest.mark.parametrize(
    ("undefined", "rule"),
    [
        ("couple", None),
        ("counterparty", None),
        ("first_node", None),
        ("outside", None),
        ("outside", PCOnWeight()),
        ("outside", PCOnActions()),
        ("adjustment", None),
        ("adjustment", PCOnActions()),
    ],
)
def test_an_undefined_formation_is_no_refusal_to_form(
    *, undefined: str, rule: PCOnWeight | PCOnActions | None
) -> None:
    """A single does not stay single silently where the formation is undefined.

    The couple's or the counterparty's utility, her outside option once in the couple or
    her cost of leaving it is NaN at a state only the projection reaches, or the
    couple's first Pareto weight is no node of its grid. `rule` replaces the couple's
    rule for staying together, which moves the Pareto weight.
    """
    with _factored_regimes():
        model, params = _undefined_formation_model(undefined=undefined, divorce=rule)
    with pytest.raises(InvalidValueFunctionError, match="single_her"):
        model.solve(params=params, log_level="off", runtime_checks=True)


def test_a_first_node_off_the_grid_is_unread_where_no_couple_can_form() -> None:
    """The first Pareto weight may be undefined where the formation is unavailable."""
    with _factored_regimes():
        model, params = _undefined_formation_model(
            undefined="first_node", available=_poor
        )
    values = _values(model=model, params=params)
    assert all(not np.isnan(value).any() for value in values.values())


def _undefined_formation_model(
    *,
    undefined: str,
    available: Callable[..., BoolND] | None = None,
    divorce: PCOnWeight | PCOnActions | None = None,
) -> fm.ModelAndParams:
    """A formation that is undefined at her highest wealth."""
    base, params = fm.weight_state_formation_model(variant="shared")
    regimes = dict(base.user_regimes)
    single, couple = regimes["single_her"], regimes["couple"]
    action = single.composition_action
    assert action is not None
    assert isinstance(action.rule, Consent)
    destination = action.destinations["self"]
    projection = dict(
        cast("Mapping[str, Callable[..., FloatND]]", destination.projection)
    )
    rule = action.rule
    if undefined == "couple":
        projection["wealth"] = _richer
        utility = couple.functions["utility"]
        assert isinstance(utility, lcm.CollectiveUtility)
        regimes["couple"] = dataclasses.replace(
            couple,
            functions={
                "utility": dataclasses.replace(
                    utility,
                    utilities={**utility.utilities, "him": _his_part_up_to_ten},
                )
            },
        )
    if undefined in ("outside", "adjustment"):
        projection["wealth"] = _richer
        leaving = couple.composition_action
        assert leaving is not None
        if undefined == "outside":
            regimes["apart_her"] = dataclasses.replace(
                regimes["apart_her"], functions={"utility": _moody_up_to_ten}
            )
        else:
            her = dataclasses.replace(
                leaving.destinations["her"], utility_adjustment=_cost_up_to_ten
            )
            leaving = dataclasses.replace(
                leaving, destinations={**leaving.destinations, "her": her}
            )
        regimes["couple"] = dataclasses.replace(
            couple,
            composition_action=dataclasses.replace(
                leaving, rule=leaving.rule if divorce is None else divorce
            ),
        )
    if undefined == "counterparty":
        rule = dataclasses.replace(
            rule,
            counterparty=dataclasses.replace(
                rule.counterparty, projection={"wealth": _richer}
            ),
        )
        regimes["single_him"] = dataclasses.replace(
            regimes["single_him"], functions={"utility": _lucky_up_to_ten}
        )
    if undefined == "first_node":
        projection["her_share"] = _first_share_off_the_grid
    regimes["single_her"] = dataclasses.replace(
        single,
        composition_action=dataclasses.replace(
            action,
            destinations={
                "self": dataclasses.replace(destination, projection=projection)
            },
            rule=rule,
            available=available,
        ),
    )
    singles = ("single_her", "single_him", "apart_her", "apart_him")
    model = Model(
        regimes=regimes,
        ages=fm.AGES,
        regime_id_class=fm.FormationRegimeId,
        initial_nodes={fm.AGES.exact_values[0]: ("single_her", "single_him")},
        edges={
            **{name: {name: (0, 1), "dead": (2,)} for name in singles},
            "couple": {"couple": (0, 1), "retired": (2,)},
        },
        shocks=fm._mood_and_luck(),
    )
    return model, params


def _richer(*, wealth: ContinuousState) -> ContinuousState:
    return wealth + 0.5


def _poor(*, wealth: ContinuousState) -> BoolND:
    return wealth < 8.0


def _first_share_off_the_grid(*, wealth: ContinuousState) -> DiscreteState:
    return jnp.where(wealth < 8.0, 2, 5).astype(jnp.int32)


def _his_part_up_to_ten(
    *, consumption: ContinuousAction, split: ContinuousAction, wealth: ContinuousState
) -> FloatND:
    part = jnp.log((1.0 - split) * consumption) + 0.8
    return jnp.where(wealth > 10.1, jnp.nan, part)


def _moody_up_to_ten(
    *, consumption: ContinuousAction, mood: FloatND, wealth: ContinuousState
) -> FloatND:
    return jnp.where(
        wealth > 10.1, jnp.nan, fm._moody(consumption=consumption, mood=mood)
    )


def _cost_up_to_ten(*, wealth: ContinuousState) -> FloatND:
    return jnp.where(wealth > 10.1, jnp.nan, -0.1)


def _lucky_up_to_ten(
    *, consumption: ContinuousAction, luck: DiscreteState, wealth: ContinuousState
) -> FloatND:
    return jnp.where(
        wealth > 10.1, jnp.nan, fm._lucky(consumption=consumption, luck=luck)
    )


def test_a_moving_pareto_weight_is_not_solved_one_code_at_a_time() -> None:
    """The weight walks over every node, so the block-major schedule is refused."""
    with _factored_regimes():
        model = test_renegotiation._model(
            values=((-3, 4), (-1, 3), (1, 2), (2, 1)),
            n_periods=2,
            execution_config=ExecutionConfig(
                invariant_block_widths={"mu": 1},
                invariant_block_schedule=lcm.InvariantBlockSchedule.BLOCK_MAJOR,
            ),
        )
    with pytest.raises(ExecutionPlanningError, match="Pareto weight 'mu'"):
        model.solve(params={"discount_factor": 0.95}, log_level="off")


def test_a_keyword_bound_by_partial_is_not_a_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A function bound with `functools.partial` solves as under `GridSearch`.

    The bound keyword is a constant of the function, not a parameter of the model.
    """
    from lcm_examples import tiny  # noqa: PLC0415

    params = tiny.get_params()
    working_life = cast("Mapping[str, Mapping[str, float]]", params["working_life"])
    bound = functools.partial(tiny.earnings, wage=working_life["earnings"]["wage"])
    monkeypatch.setattr(
        tiny,
        "working_life",
        tiny.working_life.replace(
            functions={**tiny.working_life.functions, "earnings": bound}
        ),
    )
    params = {**params, "working_life": {**working_life, "earnings": {}}}

    _assert_agree(
        got=_values(model=tiny.get_model(solver=FactoredGridSearch()), params=params),
        expected=_values(model=tiny.get_model(solver=GridSearch()), params=params),
    )


# Bytes per device at which the mortality model's plans need loops over wealth.
def test_runtime_checks_validate_the_regime_transition_probabilities() -> None:
    """pylcm's runtime checks run under the factored solver as under `GridSearch`."""
    from lcm_examples import mortality  # noqa: PLC0415

    with _factored_regimes():
        model = mortality.get_model(n_periods=4, solver=GridSearch())
    params = mortality.get_params(n_periods=4, survival_probs=jnp.full(4, 1.5))
    with pytest.raises(InvalidRegimeTransitionProbabilitiesError, match="outside"):
        model.solve(params=params, log_level="off", runtime_checks=True)


def test_lottery_contraction_is_refused() -> None:
    """GridSearch's `lottery_contraction` would have no effect on the factored plan."""
    with pytest.raises(ValueError, match="does not take `lottery_contraction`"):
        FactoredGridSearch(lottery_contraction=True)


_FEW_LOOPS_BUDGET = 100_000

# Bytes per device that pylcm's own admission accepts and no factored plan fits.
_NO_PLAN_BUDGET = 20_000


def test_a_regime_no_plan_fits_the_budget_for_is_refused_at_solve() -> None:
    """A device budget below every plan's memory raises `UnsupportedModelError`."""
    config = ExecutionConfig(device_memory_bytes=_NO_PLAN_BUDGET)
    with _factored_regimes(execution_config=config):
        model, params = CASES["mortality"]()
    with pytest.raises(UnsupportedModelError, match="memory budget"):
        model.solve(params=params, log_level="off")


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="the CPU default budget")
def test_on_cpu_an_unbudgeted_model_takes_the_first_plan(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On CPU, a configuration budgeting nothing gives the plan no budget either.

    Every schedule is estimated far above any machine's memory; with pylcm budgeting
    nothing, the regime is still solved instead of refused.
    """

    def oversized(self: BellmanPlan) -> int:  # noqa: ARG001
        return 2**61

    model, params = CASES["mortality"]()
    monkeypatch.setattr(BellmanPlan, "peak_bytes", oversized)
    with _factored_regimes(execution_config=ExecutionConfig(device_memory_bytes=None)):
        factored_model, _ = CASES["mortality"]()
    _assert_agree(
        got=_values(model=factored_model, params=params),
        expected=_values(model=model, params=params),
    )


def _two_period_kernels_of_one_group() -> tuple[
    Model, UserParams, adapter._Kernel, adapter._Kernel, RegimeName
]:
    """Return a factored model and two period kernels sharing one group's program."""
    with _factored_regimes():
        model, params = CASES["mortality"]()
    for name, regime in model._regimes.items():
        by_key: dict[Hashable, list[adapter._Kernel]] = {}
        for kernel in regime.solution.period_kernels.values():
            if isinstance(kernel, adapter._Kernel):
                by_key.setdefault(kernel.period_group_key, []).append(kernel)
        for kernels in by_key.values():
            if len(kernels) > 1:
                return model, params, kernels[0], kernels[1], name
    raise AssertionError("no group with two periods")


def test_binding_fixed_params_returns_the_groups_one_bound_program() -> None:
    """A bound kernel carries a bound program; the kernel it came from is unchanged.

    pylcm requires the periods of one group to reach one callable object, so two
    periods bound with one parameters object share the bound program.
    """
    _, _, a, b, name = _two_period_kernels_of_one_group()
    assert a.lazy is b.lazy
    fixed_before = a.lazy.fixed_flat_params
    fixed = frozendict({name: frozendict({})})

    bound_a = a.with_fixed_params(fixed_flat_params=fixed)
    bound_b = b.with_fixed_params(fixed_flat_params=fixed)

    assert bound_a is not a
    assert bound_a.lazy is bound_b.lazy
    assert bound_a.lazy is not a.lazy
    assert bound_a.lazy.fixed_flat_params is fixed
    assert a.lazy.fixed_flat_params is fixed_before
    assert bound_a.programs[program.CORE].function is bound_a.lazy
    assert bound_a.period_group_key == a.period_group_key
    other = a.with_fixed_params(fixed_flat_params=frozendict({name: frozendict({})}))
    assert other.lazy is not bound_a.lazy


def test_a_solve_leaves_a_groups_program_object_as_it_was_built() -> None:
    """Compiling a group binds no attribute of its program object."""
    model, params, kernel, _, _ = _two_period_kernels_of_one_group()
    lazy = kernel.lazy
    before = dict(vars(lazy))
    assert lazy.compiled is None

    model.solve(params=params, log_level="off")

    assert lazy.compiled is not None
    after = vars(lazy)
    assert after.keys() == before.keys()
    assert all(after[key] is before[key] for key in before)


def test_a_group_lowered_under_a_jit_inside_a_jit_solves_as_grid_search(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lowering runs on its own thread even two `jit` traces deep in pylcm's trace.

    Each period program is called inside a `jit` inside a `jit` while pylcm traces its
    own program, so the group's first lowering and admission start from there.
    """
    model, params = CASES["mortality"]()
    called = program.LazyGroupProgram.__call__
    lowered_nested: list[bool] = []

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def nested(
        self: program.LazyGroupProgram,
        *,
        period: Period,
        age: ValueND,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        flat_params: FlatParamsView,
        **grids: ValueND,
    ) -> FloatND:
        lowered_nested.append(self.compiled is None)
        return jax.jit(
            jax.jit(
                lambda: called(
                    self,
                    period=period,
                    age=age,
                    next_regime_to_V_arr=next_regime_to_V_arr,
                    flat_params=flat_params,
                    **grids,
                )
            )
        )()

    monkeypatch.setattr(program.LazyGroupProgram, "__call__", nested)
    with _factored_regimes():
        factored_model, _ = CASES["mortality"]()
    _assert_agree(
        got=_values(model=factored_model, params=params),
        expected=_values(model=model, params=params),
    )
    assert any(lowered_nested), "no group was lowered inside the nested jit"


def test_a_plan_whose_estimate_alone_is_over_budget_is_compiled_and_admitted(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Admission compiles a plan the cost model overestimates, and XLA admits it.

    Every schedule is estimated at 1.5 budgets, within the calibration margin: the
    raw estimate alone would refuse the regime, XLA's own report admits it.
    """
    budget = 2**30

    def overestimated(self: BellmanPlan) -> int:  # noqa: ARG001
        return int(1.5 * budget)

    model, params = CASES["mortality"]()
    monkeypatch.setattr(BellmanPlan, "peak_bytes", overestimated)
    with _factored_regimes(
        execution_config=ExecutionConfig(device_memory_bytes=budget)
    ):
        factored_model, _ = CASES["mortality"]()
    _assert_agree(
        got=_values(model=factored_model, params=params),
        expected=_values(model=model, params=params),
    )


def test_a_regime_with_gated_edges_is_refused_when_the_model_is_built() -> None:
    """The source of a gated edge raises `UnsupportedModelError` from `Model(...)`."""
    with (
        _factored_regimes(),
        pytest.raises(UnsupportedModelError, match="gated regime edges"),
    ):
        fm.gated_edge_model()


@pytest.mark.requires(min_devices=2, device="cpu")
def test_action_partitions_are_refused_when_the_model_is_built() -> None:
    """A regime whose action product is shared by two devices is refused by `Model`."""
    if len(jax.devices()) < 2:
        pytest.skip("Requires two visible CPU devices.")
    from tests.test_models import many_actions  # noqa: PLC0415

    config = ExecutionConfig(devices=(0, 1), action_partitions={"working": 2})
    with (
        _factored_regimes(execution_config=config),
        pytest.raises(UnsupportedModelError, match="action partitions"),
    ):
        many_actions.get_model()


def _captured_builds(
    build: Callable[[], ModelAndParams],
) -> dict[RegimeName, SolverBuildContext]:
    """Return the build context pylcm hands each factored regime of a model.

    A regime refused by its declaration is captured too.
    """
    seen: dict[RegimeName, SolverBuildContext] = {}
    reason_of = adapter.unsupported_reason

    def recording(build: SolverBuildContext) -> str | None:
        seen.setdefault(build.regime_name, build)
        return reason_of(build)

    with (
        pytest.MonkeyPatch.context() as patch,
        _factored_regimes(),
        contextlib.suppress(UnsupportedModelError),
    ):
        patch.setattr(adapter, "unsupported_reason", recording)
        build()
    return seen


def test_period_signature_is_keyed_by_function_name() -> None:
    build = _captured_builds(lambda: fm.divorce_model("actions_stay"))["couple"]

    def zero(*_args: EconFunctionArg, **_kwargs: EconFunctionArg) -> FloatND:
        return jnp.asarray(0.0)

    def at(label: str) -> PeriodizedEconFunction:
        return PeriodizedEconFunction(
            representative=zero,
            function_by_signature=frozendict({label: zero}),
            signature_by_period=frozendict({0: label}),
        )

    def signature(*pairs: tuple[str, str]) -> Hashable:
        return model_context.period_signature(
            build=dataclasses.replace(
                build, functions=frozendict({key: at(value) for key, value in pairs})
            ),
            period=0,
        )

    first = signature(("z", "first"), ("a", "second"))
    assert first == signature(("a", "second"), ("z", "first"))
    assert first != signature(("a", "first"), ("z", "second"))


def _gated_destination(build: SolverBuildContext) -> SolverBuildContext:
    gated = _captured_builds(fm.gated_edge_model)["alive"].laws["alive"]
    assert gated.gated_edges
    laws = {**build.laws, "single_her": gated}
    return dataclasses.replace(build, laws=frozendict(laws))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            lambda b: dataclasses.replace(b, sharded_state_names=frozenset({"wealth"})),
            "sharded states",
        ),
        (lambda b: dataclasses.replace(b, action_partitions=2), "action partitions"),
        (_gated_destination, "edges are gated"),
    ],
    ids=["sharded_states", "action_partitions", "gated_destination"],
)
def test_declaration_refusals_need_no_second_device(
    *, change: Callable[[SolverBuildContext], SolverBuildContext], match: str
) -> None:
    """Each refusal read off the declaration names its construct when `Model` builds.

    The build context of the divorce model's couple is changed in one field: sharded
    states and action partitions need two devices to declare, so the context stands in.
    """
    builds = _captured_builds(lambda: fm.divorce_model("actions_stay"))
    assert model_context.unsupported_reason(builds["couple"]) is None
    reason = model_context.unsupported_reason(change(builds["couple"]))
    assert reason is not None
    assert match in reason


def _off_grid_raise() -> ModelAndParams:
    """A wealth grid that raises off the grid, which needs `GridSearch`'s counts."""
    wealth = LinSpacedGrid(start=1.0, stop=10.0, n_points=8, off_grid="raise")
    return fm._model(alive=fm._alive(wealth=wealth)), fm._interest_params()


def _target_solved_by_dcegm() -> ModelAndParams:
    """Grid-search working life whose retirement target is solved by DC-EGM."""
    from lcm_examples import iskhakov_et_al_2017 as isk  # noqa: PLC0415

    ages = AgeGrid(start=40, inclusive_stop=90, step="10Y")
    model = Model(
        edges=isk.get_edges(ages=ages),
        regimes={
            "working_life": isk.working_life,
            "retirement": isk.dcegm_retirement,
            "dead": isk.dead,
        },
        ages=ages,
        regime_id_class=isk.RegimeId,
        initial_nodes={40: "working_life"},
    )
    return model, isk.get_params(n_periods=6)


def _couple_with_an_aggregator_per_member() -> ModelAndParams:
    """The couple whose members discount with an aggregator each."""
    return fm.couple_with(aggregator={"her": fm.weighted, "him": fm.weighted}), {}


def _couple_with_a_decoupled_aggregator() -> ModelAndParams:
    """The couple choosing with one aggregator and storing another."""
    aggregator = Decoupled(objective=fm.weighted, value=fm.weighted)
    return fm.couple_with(aggregator=aggregator), {}


def _current_and_post_decision_shocks() -> ModelAndParams:
    """A birth lottery (a post-decision shock) and a current income shock."""
    model, params = fm.joint_transition_model("literal")
    group, law = fm._shock_groups()["lognormal"]
    alive = dataclasses.replace(
        model.user_regimes["alive"],
        shocks=("risk",),
        state_transitions={"wealth": law},
    )
    return fm._model(alive=alive, shocks={"risk": group}), params


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (_off_grid_raise, "off_grid='raise'"),
        (_target_solved_by_dcegm, "reads retirement, solved by"),
        (_current_and_post_decision_shocks, "current-period and post-decision shocks"),
        (_couple_with_an_aggregator_per_member, "a Koopmans aggregator per member"),
        (_couple_with_a_decoupled_aggregator, "Decoupled aggregator for several"),
    ],
    ids=[
        "off_grid_raise",
        "target_solved_by_dcegm",
        "current_and_post_decision",
        "aggregator_per_member",
        "couple_decoupled",
    ],
)
def test_a_declaration_the_solver_does_not_lower_is_refused_when_the_model_is_built(
    *, build: Callable[[], ModelAndParams], match: str
) -> None:
    """`Model(...)` raises `UnsupportedModelError` naming the construct."""
    with _factored_regimes(), pytest.raises(UnsupportedModelError, match=match):
        build()


def _household_with_taste_shocks() -> ModelAndParams:
    """The taste-shock toy as a household of two in which one member decides."""
    from tests.test_models import taste_shocks_toy  # noqa: PLC0415

    return (
        taste_shocks_toy.get_household_model(weights={"x": 1.0, "y": 0.0}),
        taste_shocks_toy.get_household_params(scale=0.5),
    )


def _couple_with_ces_aggregator() -> ModelAndParams:
    """The couple combining utility and continuation by a CES aggregator."""
    model, params = fm.couple_model(weights={"her": 0.6, "him": 0.4})
    regimes = dict(model.user_regimes)
    regimes["couple"] = dataclasses.replace(
        regimes["couple"], koopmans_aggregator=CESAggregator()
    )
    model = Model(
        regimes=regimes,
        ages=fm.AGES,
        regime_id_class=fm.CoupleRegimeId,
        initial_nodes={fm.AGES.exact_values[0]: "couple"},
        edges={"couple": {"couple": (0, 1), "retired": (2,)}},
    )
    couple = cast("Mapping[str, UserParamsNode]", params["couple"])
    aggregator = {"intertemporal_elasticity_of_substitution": 0.5}
    return model, {**params, "couple": {**couple, "koopmans_aggregator": aggregator}}


def _taste_shocks_with_ces_aggregator() -> ModelAndParams:
    """The taste-shock toy combining utility and continuation by a CES aggregator."""
    from tests.test_models import taste_shocks_toy as toy  # noqa: PLC0415

    model = Model(
        edges={"alive": {"done": 40}},
        regimes={
            "alive": dataclasses.replace(
                toy.alive, koopmans_aggregator=CESAggregator()
            ),
            "done": toy.done,
        },
        ages=AgeGrid(start=40, inclusive_stop=41, step="Y"),
        regime_id_class=toy.ToyRegimeId,
        initial_nodes={40: "alive"},
    )
    params = toy.get_params(scale=0.5)
    alive = cast("Mapping[str, UserParamsNode]", params["alive"])
    aggregator = {"intertemporal_elasticity_of_substitution": 0.5}
    return model, {**params, "alive": {**alive, "koopmans_aggregator": aggregator}}


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (_household_with_taste_shocks, "taste shocks in a regime with several members"),
        (_couple_with_ces_aggregator, "certainty equivalent in a regime with several"),
        (_taste_shocks_with_ces_aggregator, "with current shocks or taste shocks"),
        (
            functools.partial(fm.aggregator_couple_model, "curved"),
            "certainty equivalent in a regime with several",
        ),
        (
            functools.partial(fm.aggregator_taste_shock_model, "decoupled_curved"),
            "with current shocks or taste shocks",
        ),
        (
            functools.partial(fm.aggregator_shock_model, "curved"),
            "with current shocks or taste shocks",
        ),
    ],
    ids=[
        "household_taste_shocks",
        "household_ces",
        "taste_shocks_ces",
        "household_curved",
        "taste_shocks_curved",
        "current_shocks_curved",
    ],
)
def test_a_construct_found_in_the_lowering_is_refused_at_the_first_solve(
    *, build: Callable[[], ModelAndParams], match: str
) -> None:
    """The first solve raises `UnsupportedModelError` naming the construct."""
    with _factored_regimes():
        model, params = build()
    with pytest.raises(UnsupportedModelError, match=match):
        model.solve(params=params, log_level="off")


def _phased_projection(
    regimes: frozendict[RegimeName, Regime],
) -> frozendict[RegimeName, Regime]:
    """Her landing wealth declared per phase."""
    couple = regimes["couple"]
    declaration = cast("CompositionAction", couple.composition_action)
    her = declaration.destinations["her"]
    phased = Phased(solve=her.projection, simulate=her.projection)
    destinations = {
        **declaration.destinations,
        "her": dataclasses.replace(her, projection=phased),
    }
    action = dataclasses.replace(declaration, destinations=destinations)
    return regimes | {"couple": dataclasses.replace(couple, composition_action=action)}


def _clipped_landing_grid(
    regimes: frozendict[RegimeName, Regime],
) -> frozendict[RegimeName, Regime]:
    """Her single wealth grid clips states that leave it."""
    single = regimes["single_her"]
    wealth = LinSpacedGrid(start=0.4, stop=10.0, n_points=8, off_grid="clip_state")
    return regimes | {"single_her": single.replace(states={"wealth": wealth})}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (_phased_projection, "a Phased projection"),
        (_clipped_landing_grid, "off_grid='clip_state'"),
    ],
    ids=["phased_projection", "clipped_landing_grid"],
)
def test_a_divorce_the_kernel_does_not_lower_is_refused(
    *,
    change: Callable[[frozendict[RegimeName, Regime]], frozendict[RegimeName, Regime]],
    match: str,
) -> None:
    """A per-phase projection and a landing grid that clips are named as refusals."""
    model, _ = fm.divorce_model("actions_stay")
    reason = composition.unsupported_composition(
        regime="couple",
        user_regimes=change(model.user_regimes),
        ages=ModelTime(n_steps=4),
    )
    assert reason is not None
    assert match in reason


def test_a_divorce_into_a_regime_the_ir_does_not_lower_is_refused_when_built() -> None:
    """Her consumption grid raises off the grid: the couple is refused by `Model`.

    Her regime keeps `GridSearch`; only the couple, whose divorce lowers her problem,
    takes the factored solver.
    """
    model, _ = fm.divorce_model("actions_stay")
    regimes = dict(model.user_regimes)
    regimes["single_her"] = dataclasses.replace(
        regimes["single_her"],
        actions={
            "consumption": LinSpacedGrid(
                start=0.5, stop=5.0, n_points=8, off_grid="raise"
            )
        },
    )
    with (
        _factored_regimes(only=frozenset({"couple"})),
        pytest.raises(
            UnsupportedModelError,
            match="single_her: 'consumption' declares off_grid='raise'",
        ),
    ):
        Model(
            regimes=regimes,
            ages=fm.AGES,
            regime_id_class=fm.DivorceRegimeId,
            initial_nodes={fm.AGES.exact_values[0]: "couple"},
            edges={
                "couple": {"couple": (0, 1), "retired": (2,)},
                "single_her": {"single_her": (0, 1), "dead": (2,)},
                "single_him": {"single_him": (0, 1), "dead": (2,)},
            },
        )


def _negative_pareto_weight() -> None:
    fm.couple_model(weights={"her": -0.5, "him": 1.5})


def _all_zero_pareto_weights() -> None:
    fm.couple_model(weights={"her": 0.0, "him": 0.0})


def _own_state_without_law() -> None:
    fm._model(alive=dataclasses.replace(fm._alive(), state_transitions={}))


def _flag_utility(*, flag: DiscreteState) -> FloatND:
    return jnp.asarray(flag, dtype=float)


def _target_state_without_law() -> None:
    dead = Regime(
        states={"flag": DiscreteGrid(category_class=fm.Health)},
        functions={"utility": _flag_utility},
    )
    Model(
        regimes={"alive": fm._alive(), "dead": dead},
        ages=fm.AGES,
        regime_id_class=fm.RegimeId,
        initial_nodes={fm.AGES.exact_values[0]: "alive"},
        edges=fm.ALIVE_EDGES,
    )


def _couple_into_a_single() -> None:
    model, _ = fm.couple_model(weights={"her": 0.6, "him": 0.4})
    retired = Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8)},
        functions={"utility": fm._bequest_her},
    )
    Model(
        regimes={**model.user_regimes, "retired": retired},
        ages=fm.AGES,
        regime_id_class=fm.CoupleRegimeId,
        initial_nodes={fm.AGES.exact_values[0]: "couple"},
        edges={"couple": {"couple": (0, 1), "retired": (2,)}},
    )


def _formation_with_a_couple_as_counterparty() -> None:
    from lcm_examples import collective_household as ch  # noqa: PLC0415

    model = ch.get_model(n_periods=4, solver=GridSearch())
    regimes = dict(model.user_regimes)
    single = regimes["single_f"]
    declaration = cast("CompositionAction", single.composition_action)
    consent = declaration.rule
    assert isinstance(consent, Consent)
    counterparty = dataclasses.replace(consent.counterparty, regime="couple")
    rule = dataclasses.replace(consent, counterparty=counterparty)
    regimes["single_f"] = dataclasses.replace(
        single, composition_action=dataclasses.replace(declaration, rule=rule)
    )
    Model(
        regimes=regimes,
        ages=model.ages,
        regime_id_class=ch.RegimeId,
        initial_nodes={0: ("couple", "single_f", "single_m")},
        edges=model.edges,
        shocks=model.shocks,
    )


@pytest.mark.parametrize(
    ("build", "expected", "match"),
    [
        (_negative_pareto_weight, RegimeInitializationError, "non-negative"),
        (_all_zero_pareto_weights, RegimeInitializationError, "positive total"),
        (_own_state_without_law, RegimeInitializationError, "entry in state_trans"),
        (_target_state_without_law, ModelInitializationError, "no entry law"),
        (_couple_into_a_single, NotImplementedError, "identical `members` tuple"),
        (
            _formation_with_a_couple_as_counterparty,
            RegimeInitializationError,
            "regime 'couple' has the members",
        ),
    ],
    ids=[
        "negative_pareto_weight",
        "all_zero_pareto_weights",
        "own_state_without_law",
        "target_state_without_law",
        "couple_into_a_single",
        "couple_as_counterparty",
    ],
)
def test_a_declaration_pylcm_refuses_never_reaches_the_lowering(
    *, build: Callable[[], None], expected: type[Exception], match: str
) -> None:
    """pylcm's own checks refuse these when `Model` builds, before any lowering."""
    with _factored_regimes(), pytest.raises(expected, match=match):
        build()


def test_a_nonlinear_certainty_equivalent_is_lowered_with_joint_reads_only() -> None:
    """Split reads are offered only for the linear expectation."""
    enabled = frozenset(rules.ALL_RULES)
    assert split_reads.alternatives(
        enabled=enabled, certainty_equivalent=PowerMean()
    ) == (False,)
    assert split_reads.alternatives(enabled=enabled, certainty_equivalent=None) == (
        True,
        False,
    )


@pytest.mark.parametrize(
    ("members", "n_offered"), [(("self",), 1), (("wife", "husband"), 0)]
)
def test_the_stay_switch_split_is_offered_to_one_agent_only(
    *,
    members: tuple[str, ...],
    n_offered: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The switch cost leaves the max of a single, never the members' common choice.

    Members choose jointly by the Pareto-weighted objective, so splitting the max
    would let each member stay or switch on its own.
    """
    irs = _term_irs(case="switching_cost", monkeypatch=monkeypatch, disabled=())
    ir, factor = next(
        (ir, factor)
        for _, ir in irs.values()
        for factor in ir.factors
        if factor.select is not None
    )
    assert factor.select is not None
    action = next(a for a in (factor.select.a, factor.select.b) if a in ir.actions)

    offered, refused = stay_switch.alternatives(
        ir=dataclasses.replace(ir, members=members),
        site=stay_switch.Site(action=action, terms=((factor.id, factor),)),
        enabled=frozenset(rules.ALL_RULES),
    )

    assert len(offered) == n_offered
    assert len(refused) == 1 - n_offered
    assert all("members" in reason for reason in refused)


def test_an_unknown_rule_name_is_refused_when_the_options_are_built() -> None:
    """`PlanOptions` takes only the rules the planner knows."""
    with pytest.raises(BeartypeCallHintParamViolation, match="disable_rules"):
        PlanOptions(disable_rules=("no_such_rule",))  # ty: ignore[invalid-argument-type] - an unknown rule is the refused input


def test_a_formation_into_a_couple_the_kernel_does_not_lower_is_refused() -> None:
    """A single's formation reads the couple's divorce; a refused divorce refuses it."""
    from lcm_examples import collective_household  # noqa: PLC0415

    regimes = collective_household.get_model(
        n_periods=4, solver=GridSearch()
    ).user_regimes
    couple = regimes["couple"]
    declaration = cast("CompositionAction", couple.composition_action)
    consent = MutualConsent(
        transfer=Transfer(
            name="share",
            candidates=LinSpacedGrid(start=0.0, stop=1.0, n_points=3),
            default=fm.half,
            increasing_favours="f",
        )
    )
    divorce = dataclasses.replace(declaration, rule=consent)
    reason = composition.unsupported_composition(
        regime="single_f",
        user_regimes=regimes
        | {"couple": dataclasses.replace(couple, composition_action=divorce)},
        ages=ModelTime(n_steps=4),
    )
    assert reason is not None
    assert "its formation reads a couple with" in reason
    assert "MutualConsent" in reason


def test_plan_overrides_that_change_the_bellman_equation_are_refused(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An elimination order or a loop that is not exact raises `IllegalOverrideError`.

    The taste-shock toy reduces consumption by a max inside the smoothed max over
    work, and the two do not commute; its wealth grid has six points.
    """
    from tests.test_models import taste_shocks_toy  # noqa: PLC0415

    admitted = _record_admitted(monkeypatch)
    with _factored_regimes():
        model = taste_shocks_toy.get_model()
    model.solve(params=taste_shocks_toy.get_params(scale=0.5), log_level="off")
    ir = next(group.plan.ir for group in admitted if group.regime == "alive")
    assert set(ir.actions) == {"consumption", "work"}
    assert elimination_order.check_order(ir=ir, order=("consumption", "work")) == (
        (),
        ("consumption", "work"),
    )
    with pytest.raises(rules.IllegalOverrideError, match="unknown variables"):
        elimination_order.check_order(ir=ir, order=("consumption", "work", "colour"))
    with pytest.raises(rules.IllegalOverrideError, match="must contain every action"):
        elimination_order.check_order(ir=ir, order=("consumption",))
    with pytest.raises(rules.IllegalOverrideError, match="do not commute"):
        elimination_order.check_order(ir=ir, order=("work", "consumption"))
    rules.check_schedule(ir=ir, schedule=Schedule(loops=(("wealth", 3),)))
    with pytest.raises(rules.IllegalOverrideError, match="reduce it inside the loop"):
        rules.check_schedule(ir=ir, schedule=Schedule(loops=(("consumption", 1),)))
    with pytest.raises(rules.IllegalOverrideError, match="does not divide"):
        rules.check_schedule(ir=ir, schedule=Schedule(loops=(("wealth", 4),)))


def test_many_actions_with_taste_shocks_are_offered_legal_orders_only(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every offered order maximizes both continuous actions before the smoothed max.

    Either continuous action may come first, and each gives an order of its own.
    """
    irs = _term_irs(
        case="taste_shocks_six_actions", monkeypatch=monkeypatch, disabled=()
    )
    ir = next(ir for (regime, _), (_, ir) in irs.items() if regime == "alive")
    assert len(ir.actions) > elimination_order.MAX_EXHAUSTIVE_ACTIONS

    orders = elimination_order.legal_action_orders(ir)

    assert {order[:2] for order in orders} == {("c1", "c2"), ("c2", "c1")}
    assert all(set(order) == set(ir.actions) for order in orders)


def test_an_order_that_changes_the_bellman_equation_is_never_planned(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an order the planner takes a legal one; an illegal one raises."""
    irs = _term_irs(
        case="taste_shocks_six_actions", monkeypatch=monkeypatch, disabled=()
    )
    ir = next(ir for (regime, _), (_, ir) in irs.items() if regime == "alive")
    enabled = frozenset(rules.ALL_RULES)

    order, _ = elimination_order.choose(ir=ir, enabled=enabled, action_order=None)
    assert order[:2] == ("c1", "c2")
    with pytest.raises(RuntimeError, match="do not commute"):
        elimination_order.choose(
            ir=ir,
            enabled=enabled,
            action_order=("d1", "d2", "d3", "d4", "c1", "c2"),
        )


def _stream_first_step(*, monkeypatch: pytest.MonkeyPatch, max_step: bool) -> None:
    """Force every group to stream its first max step, or its first other step."""

    def streamed(
        *,
        ctx: ModelContext,
        regime: RegimeName,
        periods: tuple[int, ...],
        targets: tuple[RegimeName, ...],
        opts: PlanOptions,
        log: Callable[[str], None] | None = None,
    ) -> CompiledGroup:
        group = _COMPILE_GROUP(
            ctx=ctx, regime=regime, periods=periods, targets=targets, opts=opts, log=log
        )
        step = next(
            (s for s in group.plan.steps if (s.kind == "max") == max_step), None
        )
        if step is None:
            return group
        forced = dataclasses.replace(
            opts, schedule=frozendict({regime: Schedule(stream=(step.id, 1))})
        )
        return _COMPILE_GROUP(
            ctx=ctx,
            regime=regime,
            periods=periods,
            targets=targets,
            opts=forced,
            log=log,
        )

    monkeypatch.setattr(program, "compile_group", streamed)


@pytest.mark.parametrize(
    ("case", "max_step", "match"),
    [
        ("couple_pareto_weights", True, "streamed max over a regime with several"),
        ("mortality", False, "has no stream rule"),
    ],
)
def test_a_streamed_step_the_primitives_cannot_stream_is_refused(
    *, case: str, max_step: bool, match: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A schedule streaming a members' max, or a step that is no max, raises."""
    _stream_first_step(monkeypatch=monkeypatch, max_step=max_step)
    with _factored_regimes():
        model, params = CASES[case]()
    with pytest.raises(NotImplementedError, match=match):
        model.solve(params=params, log_level="off")


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (KeyError("a bug in the lowering"), KeyError),
        (NotRepresentable("a construct it does not represent"), UnsupportedModelError),
    ],
)
def test_only_a_construct_the_lowering_does_not_represent_reads_as_a_refusal(
    *,
    raised: Exception,
    expected: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lowering error propagates as it is; `NotRepresentable` becomes a refusal."""

    def failing(
        *,
        ctx: ModelContext,  # noqa: ARG001
        regime: RegimeName,  # noqa: ARG001
        periods: tuple[int, ...],  # noqa: ARG001
        targets: tuple[RegimeName, ...],  # noqa: ARG001
        opts: PlanOptions,  # noqa: ARG001
        log: Callable[[str], None] | None = None,  # noqa: ARG001
    ) -> CompiledGroup:
        raise raised

    monkeypatch.setattr(program, "compile_group", failing)
    with _factored_regimes():
        model, params = fm.switching_cost_model()
    with pytest.raises(expected, match=str(raised).strip("'")):
        model.solve(params=params, log_level="off")


def test_invalid_current_shock_params_are_refused_as_under_grid_search() -> None:
    """A negative standard deviation raises `ShockDeclarationError` under both."""

    def build() -> ModelAndParams:
        group = lcm_shocks.ShockGroup(
            shocks={"income": lcm_shocks.Normal(mu=0.0, sigma=None)},
            nodes=lcm_shocks.Product(income=lcm_shocks.GaussHermite(n=4)),
        )
        alive = Regime(
            states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8)},
            state_transitions={"wealth": fm._next_wealth_shock},
            actions={"consumption": fm.CONSUMPTION},
            functions={"utility": fm._utility},
            constraints={"affordable": fm._affordable},
            shocks=("risk",),
        )
        return fm._model(alive=alive, shocks={"risk": group}), {
            "discount_factor": 0.95,
            "risk": {"income__sigma": -1.0},
        }

    model, params = build()
    with pytest.raises(ShockDeclarationError, match="invalid or unresolved"):
        _values(model=model, params=params)
    with _factored_regimes():
        factored_model, _ = build()
    with pytest.raises(ShockDeclarationError, match="invalid or unresolved"):
        _values(model=factored_model, params=params)


def test_a_debug_log_saves_the_solve(*, tmp_path: Path) -> None:
    """The debug snapshot pickles the model: its lowered programs are rebuilt."""
    with _factored_regimes():
        model, params = fm.divorce_model("actions_stay")
    model.solve(params=params, log_level="debug", log_path=tmp_path)
    reloaded = cloudpickle.loads(cloudpickle.dumps(model))
    _assert_agree(
        got=_values(model=reloaded, params=params),
        expected=_values(model=model, params=params),
    )


def test_the_refusal_pickles() -> None:
    """`UnsupportedModelError` survives pickling with its regime and reason."""
    error = UnsupportedModelError(regime="alive", reason="a construct")
    restored = pickle.loads(pickle.dumps(error))
    assert str(restored) == str(error)
    assert (restored.regime, restored.reason) == ("alive", "a construct")


def test_policy_lookup_reads_a_taste_shock_regime_solved_here() -> None:
    """A taste-shock regime solved here is looked up as under `GridSearch`."""
    from tests.test_models import taste_shocks_toy  # noqa: PLC0415

    params = taste_shocks_toy.get_params(scale=0.5)
    lookups = []
    for factored in (False, True):
        with _factored_regimes() if factored else contextlib.nullcontext():
            model = taste_shocks_toy.get_model()
        lookups.append(
            model.lookup_policy(
                params=params,
                solution=model.solve(params=params, log_level="off"),
                period=0,
                regime_name="alive",
                states={"wealth": jnp.asarray([2.0, 5.0])},
            )
        )
    assert_agrees_to_ulp(
        got=np.asarray(lookups[1].choice_probabilities),
        expected=np.asarray(lookups[0].choice_probabilities),
        n_ulp=_N_ULP,
        operand_magnitude=1.0,
    )


def test_regimes_solved_by_both_solvers_agree() -> None:
    """The couple solved here, its destinations by `GridSearch`, agrees with all GS."""
    model, params = fm.divorce_model("actions_stay")
    with _factored_regimes(only=frozenset({"couple"})):
        mixed, _ = fm.divorce_model("actions_stay")
    assert type(mixed.user_regimes["couple"].solver) is FactoredGridSearch
    assert type(mixed.user_regimes["single_her"].solver) is GridSearch
    _assert_agree(
        got=_values(model=mixed, params=params),
        expected=_values(model=model, params=params),
    )


def _swapped_twice(*, c: ValueND, w: ValueND, x: ValueND) -> ValueND:
    a, b = jax.lax.fori_loop(0, 2, lambda _, ab: (ab[1], ab[0]), (c, x))
    return jnp.log(a) - 0.4 * w + 0.1 * b


def _constant_summand(*, c: ValueND, w: ValueND, x: ValueND) -> ValueND:  # noqa: ARG001
    return jnp.log(c) - 0.4 * w + 0.7


def _crra(*, c: ValueND, w: ValueND, x: ValueND) -> ValueND:  # noqa: ARG001
    return (c ** (1 - 2.0) - 1) / (1 - 2.0) - 0.4 * w


def _leisure_product(*, c: ValueND, w: ValueND, x: ValueND) -> ValueND:  # noqa: ARG001
    return jnp.log(c) + 0.3 * (1 - w)


def _negated(*, c: ValueND, w: ValueND, x: ValueND) -> ValueND:  # noqa: ARG001
    return jnp.log(c) - 0.1 * w + 0.3 * ~(w == 1)


def _integer_cast(*, c: ValueND, w: ValueND, x: ValueND) -> ValueND:
    return jnp.log(c) - 0.4 * w + 0.1 * x.astype(int)


def _select(*, c: ValueND, w: ValueND, x: ValueND) -> ValueND:
    return jnp.where(w > 0, 1.0, -x) + jnp.log(c) - 3.0


def _quadratic(*, c: ValueND, w: ValueND, x: ValueND) -> ValueND:
    return -((c - x) ** 2) + w * x - 3.0


# Utility bodies of `c`, `w` and `x`; some read only two of them.
_SPLIT_BODIES: dict[str, Callable[..., ValueND]] = {
    "constant_summand": _constant_summand,
    "crra": _crra,
    "leisure_product": _leisure_product,
    "negated": _negated,
    "integer_cast": _integer_cast,
    "loop": _swapped_twice,
    "select": _select,
    "quadratic": _quadratic,
}


@pytest.mark.parametrize("body", sorted(_SPLIT_BODIES))
def test_split_terms_sum_to_the_utility(body: str) -> None:
    """The additive split's signed terms sum to the unsplit body at random points."""
    fn = _SPLIT_BODIES[body]
    f = facts.analyze(
        name=body,
        fn=fn,
        inputs=frozenset({"c", "w", "x"}),
        dtypes=frozendict(
            {
                "c": jnp.result_type(float),
                "w": jnp.int32,
                "x": jnp.result_type(float),
            }
        ),
        params=Params(flat=frozendict()),
    )
    assert f.terms is not None
    pieces = [
        (t.sign, facts.piece_function(facts=f, out_ref=t.ref, coefs=t.coefs))
        for t in f.terms
        if t.ref is not None
    ]
    assert len(pieces) == len(f.terms)
    rng = np.random.default_rng(0)
    for _ in range(20):
        point = {
            "c": jnp.asarray(rng.uniform(0.5, 5.0)),
            "w": jnp.asarray(rng.integers(0, 2), dtype=jnp.int32),
            "x": jnp.asarray(rng.uniform(0.0, 10.0)),
        }
        values = [
            sign * jnp.asarray(p(Params(flat=frozendict()), **point))
            for sign, p in pieces
        ]
        assert_agrees_to_ulp(
            got=np.asarray(sum(values)),
            expected=np.asarray(fn(**point)),
            n_ulp=_N_ULP,
            operand_magnitude=float(max(np.max(np.abs(np.asarray(v))) for v in values)),
        )


@pytest.mark.parametrize("case", sorted(CASES))
def test_split_terms_sum_to_the_utility_of_each_model(
    *, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each model's split utility terms sum to its unsplit utility at random points.

    Every period group is lowered with `additive_split` and without; at random grid
    points (states, actions and draws, shocks and members included) and random
    parameter values, the term factors of the one sum to those of the other. The
    identity holds for any parameter values, so they are drawn from the shapes.
    """
    whole = _term_irs(case=case, monkeypatch=monkeypatch, disabled=("additive_split",))
    split = _term_irs(case=case, monkeypatch=monkeypatch, disabled=())
    assert split.keys() == whole.keys()
    if case in _SPLIT_FIRES:
        # the identity holds trivially where the rule leaves the utility whole
        assert any(
            _n_terms(split[key][1]) > _n_terms(whole[key][1]) for key in whole
        ), f"additive_split did not fire in {case}"
    rng = np.random.default_rng(0)
    for key, (flat, ir_whole) in whole.items():
        _, ir_split = split[key]
        variables = {**ir_whole.vars, **ir_split.vars}
        params = Params(flat=_random_params(flat=flat, seed=len(key[1])))
        for _ in range(5):
            values = frozendict(
                {
                    name: jnp.asarray(var.values)[rng.integers(var.size)]
                    for name, var in variables.items()
                }
            )
            period = jnp.asarray(key[1][0], jnp.int32)
            split_terms = _terms(
                ir=ir_split, values=values, period=period, params=params
            )
            whole_terms = _terms(
                ir=ir_whole, values=values, period=period, params=params
            )
            # the split sums its terms in another order, so the two sums agree
            # to the rounding of the largest term
            assert_agrees_to_ulp(
                got=np.asarray(sum(split_terms, start=jnp.asarray(0.0))),
                expected=np.asarray(sum(whole_terms, start=jnp.asarray(0.0))),
                n_ulp=_N_ULP,
                operand_magnitude=float(
                    np.nanmax(np.abs(np.asarray([*split_terms, *whole_terms])))
                ),
                err_msg=f"{key}",
            )


def _term_irs(
    *, case: str, monkeypatch: pytest.MonkeyPatch, disabled: tuple[str, ...]
) -> dict[tuple[RegimeName, tuple[int, ...]], tuple[FlatParamsView, BellmanIR]]:
    """Solve `case` with `disabled` rules; return each group's parameters and IR."""
    irs: dict[tuple[RegimeName, tuple[int, ...]], tuple[FlatParamsView, BellmanIR]] = {}
    options = functools.partial(PlanOptions, disable_rules=disabled)

    def recording(
        *,
        ctx: ModelContext,
        regime: RegimeName,
        periods: tuple[int, ...],
        targets: tuple[RegimeName, ...],
        opts: PlanOptions,
        log: Callable[[str], None] | None = None,
    ) -> CompiledGroup:
        group = _COMPILE_GROUP(
            ctx=ctx, regime=regime, periods=periods, targets=targets, opts=opts, log=log
        )
        irs[(regime, tuple(periods))] = (ctx.flat, group.plan.ir)
        return group

    with monkeypatch.context() as patch:
        patch.setattr(program, "PlanOptions", options)
        patch.setattr(program, "compile_group", recording)
        with _factored_regimes():
            model, model_params = CASES[case]()
        model.solve(params=model_params, log_level="off")
    return irs


# Cases whose utility is a sum the rule splits into several terms.
_SPLIT_FIRES = frozenset(
    {
        "switching_cost",
        "switching_cost_changed",
        "switching_cost_function",
        "utility_reads_a_float_and_a_code_shock",
    }
)


def _n_terms(ir: BellmanIR) -> int:
    return sum(f.kind == "term" for f in ir.factors)


def _terms(
    *,
    ir: BellmanIR,
    values: frozendict[VarName, ValueND],
    period: Period,
    params: Params,
) -> list[ValueND]:
    """Return the IR's term factors at `values` under `params`."""
    return [
        jnp.asarray(f.fn(values=values, period=period, params=params))
        for f in ir.factors
        if f.kind == "term" and f.fn is not None
    ]


def _random_params(*, flat: FlatParamsView, seed: int) -> FlatParamsView:
    """Return concrete parameters of the shapes in `flat`: floats in [0.5, 1.5]."""
    rng = np.random.default_rng(seed)

    def concrete(leaf: jax.ShapeDtypeStruct | ArgumentTree) -> ArgumentTree:
        if not isinstance(leaf, jax.ShapeDtypeStruct):
            return leaf
        if jnp.issubdtype(leaf.dtype, jnp.floating):
            return jnp.asarray(rng.uniform(0.5, 1.5, leaf.shape), leaf.dtype)
        return jnp.ones(leaf.shape, leaf.dtype)

    return cast("FlatParamsView", jax.tree.map(concrete, flat))


def test_the_brute_force_plan_keeps_the_actions_a_composition_rule_reads(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no factored plan admitted, `PCOnActions` still checks every action.

    The rule admits the couple's best action at which every member would rather stay,
    so the couple's stay problem keeps its actions. Without a divorce cost, a member's
    participation decides between actions in some cells, so a plan that maximized over
    the actions first would change the couple's value there.
    """
    admit = admission._Admission.admit

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def refuse_factored(
        self: admission._Admission,
        *,
        plan: BellmanPlan,
        schedules: tuple[Schedule, ...],
        tally: admission._Tally,
    ) -> tuple[BellmanPlan | None, admission._Tally]:
        if set(self.opts.disable_rules) != set(rules.ALL_RULES):
            return None, tally
        return admit(self, plan=plan, schedules=schedules, tally=tally)

    monkeypatch.setattr(admission._Admission, "admit", refuse_factored)
    model, params = fm.divorce_variant_model("free_divorce")
    with _factored_regimes():
        factored_model, _ = fm.divorce_variant_model("free_divorce")
    _assert_agree(
        got=_values(model=factored_model, params=params),
        expected=_values(model=model, params=params),
    )


def test_a_composition_group_is_lowered_once_without_jit(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without JIT, each composition group is lowered once across periods and solves."""
    compile_group_program = program.LazyGroupProgram.compile
    lowered: list[tuple[int, ...]] = []

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def counted(
        self: program.LazyGroupProgram, *, flat_params: program.FlatParamsShapes
    ) -> program._CompiledGroup:
        if self.composes:
            lowered.append(self.periods)
        return compile_group_program(self, flat_params=flat_params)

    monkeypatch.setattr(program.LazyGroupProgram, "compile", counted)
    with _factored_regimes(enable_jit=False):
        model, params = fm.divorce_model("actions_stay")
    for _ in range(2):
        model.solve(params=params, log_level="off")
    assert sorted(lowered) == sorted(set(lowered))


# Length of the array `_sorting_utility` sorts at every point.
_SORTED_LENGTH = 100_000


def _log_utility(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _sorting_utility(*, consumption: ContinuousAction) -> FloatND:
    """Return the log of consumption plus the smallest entry of a sorted array, 0."""
    smallest = jnp.sort(consumption[..., None] * jnp.arange(_SORTED_LENGTH), axis=-1)
    return jnp.log(consumption + smallest[..., 0])


def test_each_model_is_planned_with_the_workspace_of_its_own_functions(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two models whose utilities share a regime, name and scope are measured apart.

    A utility that sorts a large array at every point needs more workspace per chunk
    of points than a logarithm, so the second model's plan reads a larger workspace
    than the first's.
    """
    # a few points per chunk, so every utility table is evaluated in chunks
    monkeypatch.setattr(codegen, "EVAL_CHUNK", 4)
    admitted = _record_admitted(monkeypatch)
    workspaces: dict[str, int] = {}
    for name, utility in (("log", _log_utility), ("sorting", _sorting_utility)):
        start = len(admitted)
        with _factored_regimes():
            model, params = fm.utility_model(utility)
        model.solve(params=params, log_level="off")
        workspaces[name] = max(
            workspace
            for group in admitted[start:]
            if group.regime == "alive"
            for workspace in group.plan.chunk_workspace.values()
        )
    assert workspaces["sorting"] > workspaces["log"]


@dataclasses.dataclass(frozen=True)
class _SumOfVariables:
    """A factor function: the sum of the variables it reads."""

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return ()

    def __call__(
        self, *, values: VarValues, period: Period, params: Params
    ) -> ArgumentTree:
        del period, params
        return sum(values.values(), start=jnp.asarray(0.0))


def _no_scope() -> tuple[VarName, ...]:
    return ()


def _one_build_plan(*, n_points: int) -> BellmanPlan:
    """Return a plan of one term over four actions of `n_points` grid points each."""
    names = ("a", "b", "c", "d")
    grid = read_only_grid(np.linspace(0.0, 1.0, n_points, dtype=np.float32))
    term = Factor(id="u0", kind="term", source="sum", scope=names, fn=_SumOfVariables())
    ir = BellmanIR(
        regime="source",
        periods=(0,),
        vars=frozendict(
            {
                name: Var(name=name, kind="action", values=grid, discrete=False)
                for name in names
            }
        ),
        factors=(term,),
        states=(),
        actions=names,
        axis_order=names,
        target_order=(),
        blocks=frozendict(),
        hooks=LoweringHooks(
            compose=_SumOfVariables,
            scope=_no_scope,
            declared=_no_scope,
            funcs=frozendict(),
            variables=frozenset(names),
        ),
    )
    step = Step(id="u0", kind="build", inputs=(), axes=names, detail=term)
    return BellmanPlan(ir=ir, steps=(step,), decisions=(), order=((), ()))


def test_the_workspace_of_a_block_does_not_depend_on_the_number_of_points() -> None:
    """A step of more points than int32 counts needs the block memory of a small one.

    A step is evaluated in blocks of a fixed number of points, so the memory of one
    block is the same for 40^4 points and for 240^4, which exceeds 2^31.
    """
    workspaces = [
        codegen.attach_chunk_workspace(
            plan=_one_build_plan(n_points=n_points),
            ctx=_dispatch_context(None),
            period=0,
            workspaces=frozendict(),
        )[0].chunk_workspace["u0"]
        for n_points in (40, 240)
    ]
    assert workspaces[0] > 0
    assert workspaces[1] == workspaces[0]


_SIZES_AROUND_INT32 = (
    (40, 40, 40, 40),
    (2047, 1024, 1024),
    (2048, 1024, 1024),
    (2049, 1024, 1024),
    (3, 26, 25, 1_326_000),
    (240, 240, 240, 240),
    (7, 1000, 1001, 1003, 5),
)


@pytest.mark.parametrize("sizes", _SIZES_AROUND_INT32, ids=str)
def test_block_coordinates_are_the_unravelled_flat_indices(
    sizes: tuple[int, ...],
) -> None:
    """Each block reads the grid points numpy unravels from its 64-bit flat indices.

    The blocks around the int32 limit and at both ends of the product are checked.
    Points of the last block beyond the product are padding: only valid indices.
    """
    n = math.prod(sizes)
    n_blocks = -(-n // EVAL_CHUNK)
    at_limit = 2**31 // EVAL_CHUNK
    blocks = sorted(
        {0, 1, at_limit - 1, at_limit, at_limit + 1, n_blocks - 2, n_blocks - 1}
        & set(range(n_blocks))
    )
    coordinates = jax.jit(functools.partial(block_coordinates, sizes=sizes))
    for block in blocks:
        got = np.stack(coordinates(block=jnp.asarray(block, jnp.int32)))
        ids = block * EVAL_CHUNK + np.arange(EVAL_CHUNK, dtype=np.int64)
        inside = ids < n
        expected = np.stack(np.unravel_index(ids[inside], sizes))
        np.testing.assert_array_equal(got[:, inside], expected)
        assert np.all(got >= 0)
        assert np.all(got < np.asarray(sizes)[:, None])


def test_an_axis_too_long_for_int32_indices_is_refused() -> None:
    """An index along the axis plus the offset within a block would wrap around."""
    with pytest.raises(ExecutionPlanningError, match="along one state or action"):
        block_coordinates(block=jnp.asarray(0, jnp.int32), sizes=(2, 2**31 - 2**17))


def test_a_product_beyond_int32_is_evaluated_over_its_full_shape() -> None:
    """The program that evaluates more than 2^31 points returns one value per point.

    Only the program is traced; no array of that size is made.
    """
    names = ("a", "b", "c", "d")
    grid = jnp.linspace(0.0, 1.0, 240)

    def program_of(grids: Grids) -> ValueND:
        return evaluate(
            fn=_SumOfVariables(),
            scope=names,
            grids=grids,
            period=0,
            params=Params(flat=frozendict()),
        )

    out = jax.eval_shape(program_of, frozendict(dict.fromkeys(names, grid)))
    assert out.shape == (240, 240, 240, 240)


def test_a_loaded_solution_simulates_as_grid_search(*, tmp_path: Path) -> None:
    """A model built under another budget simulates a loaded solution.

    The solve runs under a budget that needs loops; the loading model is unbudgeted.
    Simulation recomputes each agent's choice from the stored values, so the plans
    need not agree, and its agents choose as `GridSearch`'s.
    """
    model, params = CASES["mortality"]()
    initial_conditions = _initial_conditions(model)
    expected = _simulate(
        model=model, params=params, initial_conditions=initial_conditions
    )
    with _factored_regimes(
        execution_config=ExecutionConfig(device_memory_bytes=_FEW_LOOPS_BUDGET)
    ):
        solving_model, _ = CASES["mortality"]()
    path = tmp_path / "solution.lcm"
    save_solution(
        solution=solving_model.solve(params=params, log_level="off"), path=path
    )
    with _factored_regimes(execution_config=ExecutionConfig(device_memory_bytes=None)):
        loading_model, _ = CASES["mortality"]()
    got = _simulate(
        model=loading_model,
        params=params,
        initial_conditions=initial_conditions,
        solution=load_solution(path=path),
    )
    _assert_simulations_agree(got=got, expected=expected, values=False)


# Rounding the factored plan's different summation order may accumulate.
_N_ULP = 64


@contextlib.contextmanager
def _factored_regimes(
    *,
    execution_config: ExecutionConfig | None = None,
    enable_jit: bool = True,
    only: frozenset[RegimeName] | None = None,
) -> Generator[None]:
    """Give every regime declaring plain `GridSearch` the factored solver instead.

    With `execution_config`, every model is built with it; with `enable_jit=False`,
    every model is built without JIT; with `only`, only those regimes switch.
    """
    switched = _switching_init(
        init=Model.__init__,
        solver=FactoredGridSearch(),
        execution_config=execution_config,
        enable_jit=enable_jit,
        only=only,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Model, "__init__", switched)
        yield


def _switching_init[**P](
    *,
    init: Callable[Concatenate[Model, P], None],
    solver: FactoredGridSearch,
    execution_config: ExecutionConfig | None,
    enable_jit: bool,
    only: frozenset[RegimeName] | None = None,
) -> Callable[Concatenate[Model, P], None]:
    """Wrap `Model.__init__` to replace plain `GridSearch` regimes' solver."""

    @functools.wraps(init)
    def switched(self: Model, *args: P.args, **kwargs: P.kwargs) -> None:
        regimes = cast("Mapping[RegimeName, Regime]", kwargs["regimes"])
        kwargs["regimes"] = {  # ty: ignore[invalid-assignment] - same key, same type
            name: dataclasses.replace(regime, solver=solver)
            if type(regime.solver) is GridSearch and (only is None or name in only)
            else regime
            for name, regime in regimes.items()
        }
        if execution_config is not None:
            kwargs["execution_config"] = execution_config  # ty: ignore[invalid-assignment] - a Model keyword
        if not enable_jit:
            kwargs["enable_jit"] = False  # ty: ignore[invalid-assignment] - a Model keyword
        init(self, *args, **kwargs)

    return switched


# The compiler's own functions, before any test replaces them.
_CANDIDATES = admission._candidates
_AUTO_SCHEDULES = admission.auto_schedules
_COMPILE_GROUP = program.compile_group


def _assert_agree(
    *,
    got: Mapping[tuple[int, RegimeName], npt.NDArray[np.floating]],
    expected: Mapping[tuple[int, RegimeName], npt.NDArray[np.floating]],
) -> None:
    """Assert the same infeasible cells and the finite values equal to rounding."""
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_array_equal(
            np.isfinite(got[key]), np.isfinite(value), err_msg=str(key)
        )
        finite = np.isfinite(value)
        if not finite.any():
            continue
        assert_agrees_to_ulp(
            got=got[key][finite],
            expected=value[finite],
            n_ulp=_N_ULP,
            operand_magnitude=float(np.max(np.abs(value[finite]))),
            err_msg=str(key),
        )


def _assert_simulations_agree(
    *, got: pd.DataFrame, expected: pd.DataFrame, values: bool = True
) -> None:
    """Assert the same states and choices, and with `values` the same values.

    A regime of one member simulates its value as `value`; one of several members
    simulates one `value_<member>` column per member.
    """
    columns = [c for c in expected.columns if c == "value" or c.startswith("value_")]
    pd.testing.assert_frame_equal(
        got.drop(columns=columns), expected.drop(columns=columns), check_exact=True
    )
    if not values:
        return
    for column in columns:
        value, expected_value = got[column].to_numpy(), expected[column].to_numpy()
        np.testing.assert_array_equal(np.isfinite(value), np.isfinite(expected_value))
        finite = np.isfinite(expected_value)
        if not finite.any():
            continue  # a member column no simulated agent fills
        assert_agrees_to_ulp(
            got=value[finite],
            expected=expected_value[finite],
            n_ulp=_N_ULP,
            operand_magnitude=float(np.max(np.abs(expected_value[finite]))),
            err_msg=column,
        )


@pytest.mark.parametrize("width", [None, 2, 3, 4])
def test_a_smoothed_max_over_an_unread_action_adds_scale_log_n(
    *, width: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the last period nothing reads `colour`: the value is the max plus 0.7·log 4.

    `GridSearch` cannot lower that period, so the reference is the closed form,
    `max_c log c + 0.1 · favourite + scale · log 4` over the affordable consumption
    (the target, `dead`, is worth zero). `width`: the max over `colour` streamed in
    blocks of that width, each block adding `scale · log` of its length and the fold
    the rest; width 3 leaves a last block of one.
    """
    streamed: list[CompiledGroup] = []
    if width is not None:
        streamed = _stream_unread_max(
            monkeypatch=monkeypatch, action="colour", width=width
        )
    with _factored_regimes():
        model, params = fm.unread_action_model()
    # the values' axes: favourite, wealth
    got = _values(model=model, params=params)[(2, "alive")].reshape(4, 8)
    assert len(streamed) == (width is not None)
    wealth = np.linspace(1.0, 10.0, 8)
    consumption = np.linspace(0.5, 10.0, 12)
    best = np.array([np.log(consumption[consumption <= w]).max() for w in wealth])
    favourite = 0.1 * np.arange(4.0)
    expected = favourite[:, None] + best + fm.UNREAD_ACTION_SCALE * np.log(4.0)
    assert_agrees_to_ulp(got=got, expected=expected.astype(got.dtype), n_ulp=_N_ULP)


def _stream_unread_max(
    *, monkeypatch: pytest.MonkeyPatch, action: VarName, width: int
) -> list[CompiledGroup]:
    """Force the max over `action` that no input reads to stream in `width` blocks.

    Returns the groups compiled with that schedule.
    """
    forced_groups: list[CompiledGroup] = []

    def streamed(
        *,
        ctx: ModelContext,
        regime: RegimeName,
        periods: tuple[int, ...],
        targets: tuple[RegimeName, ...],
        opts: PlanOptions,
        log: Callable[[str], None] | None = None,
    ) -> CompiledGroup:
        group = _COMPILE_GROUP(
            ctx=ctx, regime=regime, periods=periods, targets=targets, opts=opts, log=log
        )
        unread = [
            step.id
            for step in group.plan.steps
            if step.kind == "max" and step.reduces == (action,) and not step.inputs
        ]
        if not unread:
            return group
        forced = dataclasses.replace(
            opts, schedule=frozendict({regime: Schedule(stream=(unread[0], width))})
        )
        group = _COMPILE_GROUP(
            ctx=ctx,
            regime=regime,
            periods=periods,
            targets=targets,
            opts=forced,
            log=log,
        )
        assert group.plan.schedule.stream == (unread[0], width)
        forced_groups.append(group)
        return group

    monkeypatch.setattr(program, "compile_group", streamed)
    return forced_groups


def _record_admitted(monkeypatch: pytest.MonkeyPatch) -> list[CompiledGroup]:
    """Collect every group admission compiles from now on."""
    admitted: list[CompiledGroup] = []

    def recording(
        *,
        ctx: ModelContext,
        regime: RegimeName,
        periods: tuple[int, ...],
        targets: tuple[RegimeName, ...],
        opts: PlanOptions,
        log: Callable[[str], None] | None = None,
    ) -> CompiledGroup:
        group = _COMPILE_GROUP(
            ctx=ctx,
            regime=regime,
            periods=periods,
            targets=targets,
            opts=opts,
            log=log,
        )
        admitted.append(group)
        return group

    monkeypatch.setattr(program, "compile_group", recording)
    return admitted


def _looped(*, depth: LoopDepth) -> Callable[..., list[Schedule]]:
    """Return admission's schedules with only the widest or the deepest loop nest.

    A plan with no state to loop over keeps its schedules.
    """

    def schedules(
        *, plan: BellmanPlan, budget: int, store: tuple[StepId, ...] = ()
    ) -> list[Schedule]:
        every = list(_AUTO_SCHEDULES(plan=plan, budget=budget, store=store))
        looped = [s for s in every if s.loops]
        if not looped:
            return every
        return looped[:1] if depth == "widest" else looped[-1:]

    return schedules


def _rotated(
    *, rotation: int, sizes: list[int]
) -> Callable[..., tuple[tuple[BellmanPlan, ...], BellmanIR]]:
    """Return the candidate plans rotated, so candidate `rotation` comes first.

    Admission tries the candidates in order. `sizes` collects every list's length.
    """

    def candidates(
        *,
        ctx: ModelContext,
        regime: RegimeName,
        periods: tuple[int, ...],
        targets: tuple[RegimeName, ...],
        opts: PlanOptions,
    ) -> tuple[tuple[BellmanPlan, ...], BellmanIR]:
        plans, ir = _CANDIDATES(
            ctx=ctx, regime=regime, periods=periods, targets=targets, opts=opts
        )
        sizes.append(len(plans))
        first = rotation % len(plans)
        return (*plans[first:], *plans[:first]), ir

    return candidates


def _assert_switched(model: Model) -> None:
    solvers = {type(regime.solver) for regime in model.user_regimes.values()}
    assert FactoredGridSearch in solvers, "the model was not rebuilt with the solver"


def _values(
    *, model: Model, params: UserParams
) -> dict[tuple[int, RegimeName], npt.NDArray[np.floating]]:
    solution = model.solve(
        params=params, log_level="off", retention=ResultRetention.VALUES
    )
    return {
        (period, regime): np.asarray(jnp.asarray(value))
        for period, by_regime in solution.values.items()
        for regime, value in by_regime.items()
    }


def _initial_conditions(model: Model) -> dict[str, FloatND]:
    """Six agents in the first start regime, spread over every state's grid."""
    nodes = model.initial_nodes
    start = nodes.by_period if nodes.by_period is not None else nodes.by_age
    assert start is not None, "the model declares no start regime"
    regime_name = next(iter(start.values()))[0]
    n_agents = 6
    out = {}
    for name, grid in model.user_regimes[regime_name].states.items():
        assert isinstance(grid, Grid), f"state {name!r} has no grid to spread over"
        points = np.asarray(grid.to_jax())
        spread = np.linspace(0, len(points) - 1, n_agents).round().astype(int)
        out[name] = jnp.asarray(points[spread])
    if model.ages is None:
        out["period"] = jnp.zeros(n_agents, dtype=jnp.int32)
    else:
        out["age"] = jnp.full(n_agents, float(model.ages.values[0]))
    out["regime_id"] = jnp.full(n_agents, int(model.regime_names_to_ids[regime_name]))
    regime = model.user_regimes[regime_name]
    if regime.composition_action is not None and len(regime.members) > 1:
        # a member's route out of the couple depends on which member it is
        out["own_member"] = jnp.arange(n_agents) % len(regime.members)
    return out


def _simulate(
    *,
    model: Model,
    params: UserParams,
    initial_conditions: dict[str, FloatND],
    solution: SolutionResult | None = None,
) -> pd.DataFrame:
    result = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        solution=solution,
        log_level="off",
        seed=0,
        taste_shock_seed=1,
    )
    return result.to_dataframe().reset_index(drop=True)


def test_a_draw_whose_mixed_weight_underflows_still_reads_minus_inf() -> None:
    """A -inf node a draw reaches keeps the expectation at -inf, as in GridSearch.

    The draw has a tiny probability and lands as far off node 0, so its mixed weight
    on node 1 (the square of that) underflows to 0. GridSearch reads -inf there and
    keeps the draw in its scaled lottery, so the expectation is -inf.
    """
    # positive in the active float type, while its square underflows to 0
    tiny = float(jnp.finfo(jnp.asarray(0.0).dtype).tiny) ** 0.75
    values = tables.etable(v=jnp.array([0.0, -jnp.inf]), axes=("n",))
    draw = tables.Weight(w=jnp.array([1.0 - tiny, tiny]), axes=("d",))
    read = tables.Weight(
        w=None, axes=("d", "n"), interp=True, coord=jnp.array([0.0, tiny]), n=2
    )
    mixed = tables.mix_weights(weights=(draw, read), out_axes=("n",))
    assert mixed.dense()[1] == 0.0
    expectation = tables.finalize(
        tables.contract(weights=(mixed,), x=values, out_axes=())
    )
    assert expectation.value == -jnp.inf


@pytest.mark.parametrize("order", ["mix_first", "joint"])
@pytest.mark.parametrize(
    ("probabilities", "expected"),
    [((0.5, 0.5), math.nan), ((1.0, 0.0), 3.0)],
    ids=["possible", "impossible"],
)
def test_two_reads_of_a_draw_at_a_nan_coordinate_are_nan_only_if_possible(
    *, order: str, probabilities: tuple[float, float], expected: float
) -> None:
    """With two reads of the draw, one NaN, the expectation is NaN unless impossible.

    The possible draw reads V' = [[1, 2], [4, 5]] at (0.5, 0.5), the mean 3. Mixing
    two reads at once builds the mixed weights densely, not node by node.
    """
    values = tables.etable(v=jnp.array([[1.0, 2.0], [4.0, 5.0]]), axes=("n", "m"))
    draw = tables.Weight(w=jnp.array(probabilities), axes=("d",))
    first = tables.Weight(
        w=None, axes=("d", "n"), interp=True, coord=jnp.array([0.5, jnp.nan]), n=2
    )
    second = tables.Weight(
        w=None, axes=("d", "m"), interp=True, coord=jnp.array([0.5, 0.5]), n=2
    )
    weights = (draw, first, second)
    if order == "mix_first":
        mixed = tables.mix_weights(weights=weights, out_axes=("n", "m"))
        summed = tables.contract(weights=(mixed,), x=values, out_axes=())
    else:
        summed = tables.contract(weights=weights, x=values, out_axes=())
    value = tables.finalize(summed).value
    assert value is not None
    if math.isnan(expected):
        assert jnp.isnan(value)
    else:
        aaae(value, expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("order", ["read_first", "mix_first", "joint"])
@pytest.mark.parametrize(
    ("probabilities", "expected"),
    [((0.5, 0.5), math.nan), ((1.0, 0.0), 2.5)],
    ids=["possible", "impossible"],
)
def test_a_draw_read_at_a_nan_coordinate_is_nan_only_if_possible(
    *, order: str, probabilities: tuple[float, float], expected: float
) -> None:
    """A draw read at a NaN coordinate makes the expectation NaN, unless impossible.

    An entry off a process's nodes reads V' at a NaN coordinate. With positive
    probability, GridSearch's expectation is then NaN; with probability 0 the draw
    is ignored, and the other draw reads 2.5 between the values 1 and 4. Mixing the
    draw out of the weights before V' is read, or contracting both weights at once,
    must agree with reading first.
    """
    values = tables.etable(v=jnp.array([1.0, 4.0]), axes=("n",))
    draw = tables.Weight(w=jnp.array(probabilities), axes=("d",))
    read = tables.Weight(
        w=None, axes=("d", "n"), interp=True, coord=jnp.array([0.5, jnp.nan]), n=2
    )
    if order == "read_first":
        on_draw = tables.contract(weights=(read,), x=values, out_axes=("d",))
        summed = tables.contract(weights=(draw,), x=on_draw, out_axes=())
    elif order == "mix_first":
        mixed = tables.mix_weights(weights=(draw, read), out_axes=("n",))
        summed = tables.contract(weights=(mixed,), x=values, out_axes=())
    else:
        summed = tables.contract(weights=(draw, read), x=values, out_axes=())
    value = tables.finalize(summed).value
    assert value is not None
    if math.isnan(expected):
        assert jnp.isnan(value)
    else:
        aaae(value, expected, decimal=DECIMAL_PRECISION)


_TWO_DEVICE_SCRIPT = textwrap.dedent(
    """
    import sys

    import jax
    import numpy as np

    from tests.solution import test_factored_grid_search as t
    from tests.test_models import factored_grid_search_models as fm

    n_devices, out = int(sys.argv[1]), sys.argv[2]
    assert jax.device_count() == n_devices, jax.devices()
    with t._factored_regimes():
        model, params = fm.divorce_model("actions_stay")
    placed = {
        name: model._regimes[name].solution.submesh_device_ids
        for name in ("couple", "single_her")
    }
    if n_devices > 1:
        # The condition under test: `couple` reads the value of a regime on
        # another device.
        assert placed["couple"] != placed["single_her"], placed
    values = t._values(model=model, params=params)
    np.savez(out, **{f"{period}/{regime}": v for (period, regime), v in values.items()})
    print("PLACED-OK", placed)
    """
)


def _values_in_child(*, n_devices: int, out: Path) -> dict[str, np.ndarray]:
    env = {
        **os.environ,
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={n_devices}",
        "JAX_NUM_CPU_DEVICES": str(n_devices),
        "JAX_PLATFORMS": "cpu",
    }
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _TWO_DEVICE_SCRIPT, str(n_devices), str(out)],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:] + result.stdout[-2000:]
    assert "PLACED-OK" in result.stdout, result.stdout[-2000:]
    with np.load(out, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def test_a_read_of_a_value_on_another_device_matches_one_device(
    *, tmp_path: Path
) -> None:
    """A factored regime reads a target placed on another device, as on one device.

    On two devices the co-active `couple` and `single_her` take different devices,
    so the value `couple` reads reaches it through a planned transfer, and the
    solved values are bitwise those of one device.
    """
    reference = _values_in_child(n_devices=1, out=tmp_path / "one.npz")
    placed = _values_in_child(n_devices=2, out=tmp_path / "two.npz")
    assert placed.keys() == reference.keys()
    for key, expected in reference.items():
        np.testing.assert_array_equal(placed[key], expected, err_msg=key)


def _harmonic_mean(*, values: FloatND, weights: FloatND) -> FloatND:
    """Return the weighted harmonic mean, the power mean at risk aversion 2."""
    return jnp.sum(weights, axis=-1) / jnp.sum(weights / values, axis=-1)


def test_the_lottery_refuses_an_interpolation_weight() -> None:
    """Interpolation weights are no probabilities: the certainty equivalent refuses.

    Two nodes hold `V = (1, 4)` and are entered halfway. The value there is the
    interpolated `0.5 * 1 + 0.5 * 4 = 2.5`. Taken over the two weights as a lottery,
    the harmonic mean would be `1 / (0.5/1 + 0.5/4) = 1.6`.
    """
    values = tables.etable(v=jnp.array([1.0, 4.0]), axes=("n",))
    read = tables.Weight(w=None, axes=("n",), interp=True, coord=jnp.array(0.5), n=2)
    sure = tables.Weight(w=jnp.ones(()), axes=())
    with pytest.raises(tables.InterpolationInLotteryError, match="interpolation"):
        tables.lottery(
            blocks=(((values,), (read, sure), sure),),
            out_axes=(),
            order=("n",),
            aggregate_scaled=_harmonic_mean,
        )


# Lowers three regimes in a fresh process and prints what the lowering produces: the
# IR's scopes and notes, and every candidate plan's steps.
_LOWERING_RENDER = """
from _lcm.bellman_compiler.solver import admission
from lcm.solver_api import ResultRetention
from tests.solution import test_factored_grid_search as t

LINES = []
ORIGINAL = admission._candidates


def candidates(**kwargs):
    plans, ir = ORIGINAL(**kwargs)
    for plan in plans:
        LINES.append(repr((plan.ir.notes, plan.ir.exact_scopes)))
        LINES.append(repr(plan.ir.declared_scopes))
        LINES.append(repr(tuple((f.id, f.scope) for f in plan.ir.factors)))
        steps = tuple((s.id, s.kind, s.inputs, s.axes) for s in plan.steps)
        LINES.append(repr((plan.order, steps)))
    return plans, ir


admission._candidates = candidates
for case in ("divorce_actions_stay", "switching_cost", "two_targets"):
    with t._factored_regimes():
        model, params = t.CASES[case]()
    model.solve(params=params, log_level="off", retention=ResultRetention.VALUES)
print("\\n".join(LINES))
"""


def test_lowering_does_not_depend_on_the_hash_seed() -> None:
    """Processes with different string hashing lower to the same IR and plans.

    Python randomises str hashing per process, so an order taken from a set would
    differ between them.
    """
    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "JAX_ENABLE_X64": str(X64_ENABLED).lower(),
        "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root))),
    }
    children = [
        subprocess.Popen(  # noqa: S603 - this interpreter, a fixed script
            [sys.executable, "-c", _LOWERING_RENDER],
            cwd=root,
            env={**env, "PYTHONHASHSEED": seed},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for seed in ("0", "1", "2")
    ]
    outputs = [child.communicate(timeout=600) for child in children]
    for child, (out, err) in zip(children, outputs, strict=True):
        assert child.returncode == 0, err
        assert out
    renders = [out for out, _ in outputs]
    assert renders[1] == renders[0]
    assert renders[2] == renders[0]


@categorical(ordered=False)
class _SiblingRegimeId:
    source: ScalarInt
    target: ScalarInt
    other: ScalarInt


@categorical(ordered=True)
class _Bit:
    zero: ScalarInt
    one: ScalarInt


def _sibling_flow(*, a: DiscreteState, z: DiscreteState, w: DiscreteState) -> FloatND:
    return 1.0 + a + 2.0 * z + 4.0 * w


def _sibling_target(*, a: DiscreteState, z: DiscreteState, w: DiscreteState) -> FloatND:
    return 1.0 + 3.0 * a * (1 - z) + 2.0 * w


def _sibling_other(*, a: DiscreteState, z: DiscreteState, w: DiscreteState) -> FloatND:
    return 2.0 + a + 4.0 * z * w


def _pair_flow(*, a: DiscreteState, z: DiscreteState) -> FloatND:
    return 1.0 + a + 2.0 * z


def _pair_target(*, a: DiscreteState, z: DiscreteState) -> FloatND:
    return 1.0 + 3.0 * a * (1 - z)


def _complement_of_next_z(next_z: DiscreteState) -> DiscreteState:
    return 1 - next_z


def _fair_bit() -> FloatND:
    return jnp.asarray([0.5, 0.5])


def _sure() -> FloatND:
    return jnp.asarray(1.0)


def _half() -> FloatND:
    return jnp.asarray(0.5)


def _sibling_values(
    *,
    order: tuple[str, ...],
    solver: GridSearch | FactoredGridSearch,
    nonlinear: bool,
    targets: tuple[RegimeName, ...],
) -> npt.NDArray[np.floating]:
    """Solve a model whose law for `a` reads the draw `next_z` of its sibling `z`.

    `order` is the declared order of the target regimes' states; the source regime
    declares them as `(a, z, w)`, or `(a, z)` without `w`. Return the source regime's
    first-period values.
    """
    grids = {
        s: DiscreteGrid(category_class=_Bit) for s in ("a", "z", "w") if s in order
    }
    three = "w" in order
    laws = {
        "a": _complement_of_next_z,
        "z": StochasticTransition(func=_fair_bit),
        "w": StochasticTransition(func=_fair_bit),
    }
    source = Regime(
        states=grids,
        functions={"utility": _sibling_flow if three else _pair_flow},
        state_transitions={s: dict.fromkeys(targets, laws[s]) for s in grids},
        solver=solver,
        certainty_equivalent=PowerMean() if nonlinear else None,
    )
    states = {s: grids[s] for s in order}
    regime_weight = _half if len(targets) == 2 else _sure
    model = Model(
        n_periods=2,
        regimes={
            "source": source,
            "target": Regime(
                states=states,
                functions={"utility": _sibling_target if three else _pair_target},
            ),
            "other": Regime(
                states=states,
                functions={"utility": _sibling_other if three else _pair_target},
            ),
        },
        regime_id_class=_SiblingRegimeId,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={
            "source": Transition(
                targets={t: Periods(values=(0,)) for t in targets},
                law={t: StochasticTransition(func=regime_weight) for t in targets},
            )
        },
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )
    params: UserParamsNode = {"discount_factor": 0.5}
    if nonlinear:
        params = {**params, "certainty_equivalent": {"risk_aversion": 1.0}}
    return _values(model=model, params={"source": params})[(0, "source")]


@pytest.mark.parametrize(
    ("nonlinear", "expected"),
    [
        # a = 1 - z': V'(1, 0) = 4 and V'(0, 1) = 1, each with probability 1/2. Their
        # geometric mean is 2 and their mean 5/2, discounted by 1/2 onto 1 + a + 2z
        (True, [[2.0, 4.0], [3.0, 5.0]]),
        (False, [[2.25, 4.25], [3.25, 5.25]]),
    ],
    ids=["power_mean", "linear"],
)
@pytest.mark.parametrize("order", [("a", "z"), ("z", "a")], ids="".join)
def test_a_law_that_reads_a_later_sibling_draw_solves_in_either_order(
    *, nonlinear: bool, expected: list[list[float]], order: tuple[str, ...]
) -> None:
    """A law for `a` that reads the draw of `z` solves whether `z` comes first or not.

    The values are exact in both precisions, and main solves both orders to them.
    """
    values = _sibling_values(
        order=order,
        solver=FactoredGridSearch(),
        nonlinear=nonlinear,
        targets=("target",),
    )
    np.testing.assert_array_equal(
        values[..., 0], np.asarray(expected, dtype=values.dtype)
    )


@pytest.mark.parametrize("targets", [("target",), ("target", "other")], ids="+".join)
@pytest.mark.parametrize("nonlinear", [True, False], ids=["power_mean", "linear"])
def test_the_order_of_a_targets_states_does_not_change_the_values(
    *, nonlinear: bool, targets: tuple[RegimeName, ...]
) -> None:
    """Every order of three target states gives GridSearch's values, bitwise."""
    expected = _sibling_values(
        order=("a", "z", "w"), solver=GridSearch(), nonlinear=nonlinear, targets=targets
    )
    for order in itertools.permutations(("a", "z", "w")):
        values = _sibling_values(
            order=order,
            solver=FactoredGridSearch(),
            nonlinear=nonlinear,
            targets=targets,
        )
        np.testing.assert_array_equal(values, expected, err_msg="".join(order))


@dataclasses.dataclass(frozen=True, kw_only=True)
class _HarmonicExpectation(LinearExpectation):
    """A subclass of the linear expectation that states the harmonic mean."""

    def aggregate(
        self,
        *,
        values: FloatND,
        weights: FloatND,
        params: frozendict[str, FloatND],  # noqa: ARG002
    ) -> FloatND:
        return PowerMean().aggregate(
            values=values,
            weights=weights,
            params=frozendict({"risk_aversion": jnp.asarray(2.0)}),
        )

    def aggregate_scaled(
        self,
        *,
        values: FloatND,
        coefficients: FloatND,
        shifts: IntND,
        params: frozendict[str, FloatND],  # noqa: ARG002
    ) -> FloatND:
        return PowerMean().aggregate_scaled(
            values=values,
            coefficients=coefficients,
            shifts=shifts,
            params=frozendict({"risk_aversion": jnp.asarray(2.0)}),
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _InheritedExpectation(LinearExpectation):
    """A subclass of the linear expectation that overrides nothing."""


@categorical(ordered=False)
class _ForkRegimeId:
    source: ScalarInt
    left: ScalarInt
    right: ScalarInt


def _no_flow(x: ContinuousState) -> FloatND:
    return 0.0 * x


def _no_discounting() -> FloatND:
    return jnp.asarray(1.0)


def _halfway(x: ContinuousState) -> ContinuousState:
    return 0.5 * x


def _left_value(x: ContinuousState) -> FloatND:
    return 1.0 + 2.0 * x


def _right_value(x: ContinuousState) -> FloatND:
    return 3.0 + 2.0 * x


def _fork_values(
    *,
    solver: GridSearch | FactoredGridSearch,
    certainty_equivalent: LinearExpectation,
    on_model: bool,
) -> npt.NDArray[np.floating]:
    """Solve a regime that enters `left` or `right` with probability 1/2 each.

    The source grid [0, 2] lands halfway on [0, 1] in both targets, so at x = 1 the
    two continuations are 2 and 4. Return the source regime's first-period values.
    """
    grid = LinSpacedGrid(start=0.0, stop=1.0, n_points=2)
    source = Regime(
        states={"x": LinSpacedGrid(start=0.0, stop=2.0, n_points=3)},
        functions={"utility": _no_flow, "discount_factor": _no_discounting},
        state_transitions={"x": {"left": _halfway, "right": _halfway}},
        solver=solver,
        certainty_equivalent=None if on_model else certainty_equivalent,
    )
    model = Model(
        n_periods=2,
        regimes={
            "source": source,
            "left": Regime(states={"x": grid}, functions={"utility": _left_value}),
            "right": Regime(states={"x": grid}, functions={"utility": _right_value}),
        },
        regime_id_class=_ForkRegimeId,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={
            "source": Transition(
                targets={"left": Periods(values=(0,)), "right": Periods(values=(0,))},
                law={
                    "left": StochasticTransition(func=_half),
                    "right": StochasticTransition(func=_half),
                },
            )
        },
        certainty_equivalent=certainty_equivalent if on_model else LinearExpectation(),
    )
    return _values(model=model, params={})[(0, "source")][..., 0]


@pytest.mark.parametrize("on_model", [False, True], ids=["on_regime", "on_model"])
def test_a_subclass_that_restates_the_expectation_keeps_its_mean(
    *, on_model: bool
) -> None:
    """A `LinearExpectation` subclass with a harmonic mean is solved as GridSearch.

    At x = 0, 1, 2 the continuations are (1, 3), (2, 4) and (3, 5), whose harmonic
    means are 3/2, 8/3 and 15/4; the expectation would be 2, 3 and 4.
    """
    expected = _fork_values(
        solver=GridSearch(),
        certainty_equivalent=_HarmonicExpectation(),
        on_model=on_model,
    )
    np.testing.assert_allclose(
        expected, [1.5, 8 / 3, 3.75], rtol=4 * np.finfo(expected.dtype).eps
    )
    values = _fork_values(
        solver=FactoredGridSearch(),
        certainty_equivalent=_HarmonicExpectation(),
        on_model=on_model,
    )
    assert_agrees_to_ulp(got=values, expected=expected, n_ulp=4)


def test_a_subclass_that_overrides_nothing_is_solved_as_grid_search() -> None:
    """A subclass that keeps the linear mean gives the linear values, as GridSearch."""
    expected = _fork_values(
        solver=GridSearch(),
        certainty_equivalent=_InheritedExpectation(),
        on_model=False,
    )
    values = _fork_values(
        solver=FactoredGridSearch(),
        certainty_equivalent=_InheritedExpectation(),
        on_model=False,
    )
    np.testing.assert_array_equal(expected, [2.0, 3.0, 4.0])
    np.testing.assert_array_equal(values, expected)


def _plain_mean(*, values: FloatND, weights: FloatND) -> FloatND:
    return jnp.sum(weights * values, axis=-1) / jnp.sum(weights, axis=-1)


def _plain_scaled_mean(
    *, values: FloatND, coefficients: FloatND, shifts: IntND
) -> FloatND:
    mean, _ = scaled_lottery_mean(
        values=values, coefficients=coefficients, shifts=shifts
    )
    return mean


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ForwardExpectation(LinearExpectation):
    """Restates both reductions with the linear mean, through plain functions."""

    def aggregate(
        self,
        *,
        values: FloatND,
        weights: FloatND,
        params: frozendict[str, FloatND],  # noqa: ARG002
    ) -> FloatND:
        return _plain_mean(values=values, weights=weights)

    def aggregate_scaled(
        self,
        *,
        values: FloatND,
        coefficients: FloatND,
        shifts: IntND,
        params: frozendict[str, FloatND],  # noqa: ARG002
    ) -> FloatND:
        return _plain_scaled_mean(
            values=values, coefficients=coefficients, shifts=shifts
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DescendantExpectation(_ForwardExpectation):
    """Inherits the restated reductions."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class _HalfExpectation(LinearExpectation):
    """Half the linear mean, so that the subclass's own reduction is visible."""

    def aggregate(
        self,
        *,
        values: FloatND,
        weights: FloatND,
        params: frozendict[str, FloatND],  # noqa: ARG002
    ) -> FloatND:
        return 0.5 * _plain_mean(values=values, weights=weights)

    def aggregate_scaled(
        self,
        *,
        values: FloatND,
        coefficients: FloatND,
        shifts: IntND,
        params: frozendict[str, FloatND],  # noqa: ARG002
    ) -> FloatND:
        return 0.5 * _plain_scaled_mean(
            values=values, coefficients=coefficients, shifts=shifts
        )


@categorical(ordered=False)
class _RareRegimeId:
    source: ScalarInt
    rare: ScalarInt
    other: ScalarInt


@categorical(ordered=True)
class _Bit:
    zero: ScalarInt
    one: ScalarInt


def _nothing() -> FloatND:
    return jnp.asarray(0.0)


def _rare_node_values(
    *,
    solver: GridSearch | FactoredGridSearch,
    certainty_equivalent: LinearExpectation,
    on_model: bool,
    infeasible: bool,
    enable_jit: bool,
) -> tuple[npt.NDArray[np.floating], float]:
    """Solve a regime whose risky action reaches a node of probability `p**2`.

    The source enters `rare` with probability `p` and draws `z = 1` there with
    probability `p * action`, so the node `(rare, z = 1)` of the risky action has
    probability `p**2`, below the smallest positive float. With the prize
    `reward` at that node, `p**2 * reward = 2 c`: the values are `[1, 2]` in
    units of `c`. With `-inf` at that node the risky action is worth `-inf`, and
    the values are `[0, 1]`. Return the source regime's values and `c`.
    """
    if jax.config.jax_enable_x64:
        p, reward, c = 2.0**-540, 2.0**1000, 2.0**-81
    else:
        p, reward, c = 2.0**-80, 2.0**100, 2.0**-61
    if isinstance(certainty_equivalent, _HalfExpectation):
        c *= 0.5

    def flow(*, z: DiscreteState, action: DiscreteAction) -> FloatND:
        if infeasible:
            return 1.0 * z + action
        return c * (1.0 * z - action)

    def terminal(*, z: DiscreteState) -> FloatND:
        if infeasible:
            return jnp.where(z == 1, -jnp.inf, 0.0)
        return reward * z

    def draw(*, action: DiscreteAction) -> FloatND:
        chance = p * action
        return jnp.stack((1.0 - chance, chance))

    def rare_probability() -> FloatND:
        return jnp.asarray(p)

    def other_probability() -> FloatND:
        return jnp.asarray(1.0 - p)

    grid = DiscreteGrid(category_class=_Bit)
    source = Regime(
        states={"z": grid},
        actions={"action": DiscreteGrid(category_class=_Bit)},
        functions={"utility": flow, "discount_factor": _no_discounting},
        state_transitions={"z": {"rare": StochasticTransition(func=draw)}},
        solver=solver,
        certainty_equivalent=None if on_model else certainty_equivalent,
    )
    model = Model(
        n_periods=2,
        regimes={
            "source": source,
            "rare": Regime(states={"z": grid}, functions={"utility": terminal}),
            "other": Regime(functions={"utility": _nothing}),
        },
        regime_id_class=_RareRegimeId,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={
            "source": Transition(
                targets={"rare": Periods(values=(0,)), "other": Periods(values=(0,))},
                law={
                    "rare": StochasticTransition(func=rare_probability),
                    "other": StochasticTransition(func=other_probability),
                },
            )
        },
        certainty_equivalent=certainty_equivalent if on_model else LinearExpectation(),
        # `GridSearch`'s fast sum cannot hold the rare probability `p**2`.
        execution_config=ExecutionConfig(device_memory_bytes=None, arithmetic="exact"),
        enable_jit=enable_jit,
    )
    values = model.solve(
        params={}, log_level="off", retention=ResultRetention.VALUES
    ).values[0]["source"]
    return np.asarray(values).reshape(-1), c


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("on_model", [False, True], ids=["on_regime", "on_model"])
@pytest.mark.parametrize(
    "certainty_equivalent",
    [
        _InheritedExpectation(),
        _ForwardExpectation(),
        _DescendantExpectation(),
        _HalfExpectation(),
    ],
    ids=["inherited", "forward", "descendant", "half"],
)
@pytest.mark.parametrize("infeasible", [False, True], ids=["finite", "minus_inf"])
def test_a_subclass_lottery_keeps_a_node_below_the_smallest_float(
    *,
    certainty_equivalent: LinearExpectation,
    on_model: bool,
    infeasible: bool,
    enable_jit: bool,
) -> None:
    """A joint probability below the format still counts, as under GridSearch.

    The probability `p**2` underflows as a plain product; the weighted value
    `p**2 * reward` does not, and a `-inf` there makes the risky action worth
    `-inf` whatever its probability.
    """
    got, c = _rare_node_values(
        solver=FactoredGridSearch(),
        certainty_equivalent=certainty_equivalent,
        on_model=on_model,
        infeasible=infeasible,
        enable_jit=enable_jit,
    )
    expected, _ = _rare_node_values(
        solver=GridSearch(),
        certainty_equivalent=certainty_equivalent,
        on_model=on_model,
        infeasible=infeasible,
        enable_jit=enable_jit,
    )
    assert got.dtype == np.dtype("float64" if jax.config.jax_enable_x64 else "float32")
    if infeasible:
        np.testing.assert_array_equal(got, [0.0, 1.0])
    else:
        np.testing.assert_array_equal(got / c, [1.0, 2.0])
    assert got.tobytes() == expected.tobytes()


@dataclasses.dataclass(frozen=True, kw_only=True)
class _OrdinaryOverride(_InheritedExpectation):
    """Restates `aggregate` only, with the linear mean."""

    def aggregate(
        self,
        *,
        values: FloatND,
        weights: FloatND,
        params: frozendict[str, FloatND],
    ) -> FloatND:
        return super().aggregate(values=values, weights=weights, params=params)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ScaledOverride(_InheritedExpectation):
    """Restates `aggregate_scaled` only, with the linear mean."""

    def aggregate_scaled(
        self,
        *,
        values: FloatND,
        coefficients: FloatND,
        shifts: IntND,
        params: frozendict[str, FloatND],
    ) -> FloatND:
        return super().aggregate_scaled(
            values=values, coefficients=coefficients, shifts=shifts, params=params
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _HarmonicGrandchild(_HarmonicExpectation):
    """Overrides nothing, so it keeps its parent's harmonic mean."""


def _dispatch_context(certainty_equivalent: LinearExpectation | None) -> ModelContext:
    return ModelContext(
        regime="source",
        user=Regime(functions={"utility": _nothing}, solver=FactoredGridSearch()),
        functions=frozendict(),
        constraints=frozendict(),
        lottery_order=frozendict(),
        transitions=frozendict(),
        regime_transition_probs=None,
        current_plan=None,
        state_names=(),
        action_names=(),
        grids=frozendict(),
        fixed=frozendict(),
        terminal=False,
        targets=frozendict(),
        flat=frozendict(),
        ages=jnp.arange(2),
        aggregator=None,
        certainty_equivalent=certainty_equivalent,
    )


@pytest.mark.parametrize(
    ("certainty_equivalent", "needs_joint"),
    [
        (None, False),
        (LinearExpectation(), False),
        (_InheritedExpectation(), False),
        (_OrdinaryOverride(), True),
        (_ScaledOverride(), True),
        (_HarmonicExpectation(), True),
        (_HarmonicGrandchild(), True),
    ],
    ids=["none", "linear", "inherited", "ordinary", "scaled", "both", "grandchild"],
)
def test_the_joint_lottery_is_kept_exactly_for_a_restated_mean(
    *, certainty_equivalent: LinearExpectation | None, needs_joint: bool
) -> None:
    """A subclass that inherits both reductions keeps the linear plans.

    One that restates either reduction keeps its certainty equivalent, which
    takes the joint lottery and no split reads.
    """
    assert aggregates_nonlinearly(certainty_equivalent) is needs_joint
    _, effective = aggregation(_dispatch_context(certainty_equivalent))
    assert effective is (certainty_equivalent if needs_joint else None)
    variants = split_reads.alternatives(
        enabled=frozenset({split_reads.NAME}), certainty_equivalent=effective
    )
    assert variants == ((False,) if needs_joint else (True, False))


@categorical(ordered=False)
class _ShockRegimeId:
    alive: ScalarInt
    last: ScalarInt


def _shock_flow(*, wealth: ContinuousState, action: DiscreteAction) -> FloatND:
    return wealth + 2.0 * action


def _current_shock_flow(
    *, wealth: ContinuousState, action: DiscreteAction, eps: FloatND
) -> FloatND:
    return wealth + 2.0 * action + eps * (2 * action - 1)


def _land_at_action(*, action: DiscreteAction) -> ContinuousState:
    return 1.0 * action


def _last_value(*, wealth: ContinuousState) -> FloatND:
    return 1.0 + wealth


def _shock_values(
    *,
    mode: Literal["taste", "current", "plain"],
    on_model: bool,
    certainty_equivalent: LinearExpectation,
    jit: bool,
) -> npt.NDArray[np.floating]:
    """Solve a two-period regime whose action picks next period's wealth."""
    grid = LinSpacedGrid(start=0.0, stop=1.0, n_points=2)
    current = mode == "current"
    taste = mode == "taste"
    shocks = (
        {
            "innovation": lcm_shocks.ShockGroup(
                shocks={"eps": lcm_shocks.Normal(mu=0.0, sigma=1.0)},
                nodes=lcm_shocks.UserNodes(
                    nodes=np.array([[-1.0], [0.0], [1.0]]),
                    weights=np.array([0.25, 0.5, 0.25]),
                ),
            )
        }
        if current
        else {}
    )
    source = Regime(
        states={"wealth": grid},
        actions={"action": DiscreteGrid(category_class=_Bit)},
        functions={"utility": _current_shock_flow if current else _shock_flow},
        state_transitions={"wealth": _land_at_action},
        solver=FactoredGridSearch(),
        certainty_equivalent=None if on_model else certainty_equivalent,
        taste_shocks=ExtremeValueTasteShocks() if taste else None,
        shocks=("innovation",) if current else (),
    )
    model = Model(
        n_periods=2,
        regimes={
            "alive": source,
            "last": Regime(states={"wealth": grid}, functions={"utility": _last_value}),
        },
        regime_id_class=_ShockRegimeId,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={"alive": {"last": Periods(values=(0,))}},
        certainty_equivalent=certainty_equivalent if on_model else LinearExpectation(),
        execution_config=ExecutionConfig(device_memory_bytes=None),
        shocks=shocks,
        enable_jit=jit,
    )
    params: UserParams = {"discount_factor": 0.5}
    if taste:
        params = {**params, "alive": {"taste_shocks": {"scale": 1.0}}}
    return _values(model=model, params=params)[(0, "alive")][..., 0]


@pytest.mark.parametrize("mode", ["taste", "current", "plain"])
@pytest.mark.parametrize("on_model", [False, True], ids=["on_regime", "on_model"])
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_a_subclass_that_overrides_nothing_solves_with_shocks(
    *, mode: Literal["taste", "current", "plain"], on_model: bool, jit: bool
) -> None:
    """An inherited linear mean solves as `LinearExpectation`, shocks or not.

    For actions off and on, Q = wealth + (1/2 - eps, 3 + eps); the second wins at
    every current node, with mean wealth + 3. With taste shocks (scale 1) the
    value is the log-sum-exp.
    """
    expected = np.array([3.0, 4.0])
    if mode == "taste":
        expected += math.log1p(math.exp(-2.5))
    control = _shock_values(
        mode=mode, on_model=on_model, certainty_equivalent=LinearExpectation(), jit=jit
    )
    np.testing.assert_allclose(
        control, expected, rtol=8 * np.finfo(control.dtype).eps, atol=0
    )
    values = _shock_values(
        mode=mode,
        on_model=on_model,
        certainty_equivalent=_InheritedExpectation(),
        jit=jit,
    )
    np.testing.assert_array_equal(values, control)


@categorical(ordered=False)
class _RareRegimeId:
    source: ScalarInt
    rare: ScalarInt
    other: ScalarInt


def _rare_draw_values(
    *, certainty_equivalent: LinearExpectation, on_model: bool
) -> npt.NDArray[np.floating]:
    """Solve a regime whose action buys a rare draw of a large, finite prize.

    The probability is near the underflow floor, so its square, which a joint
    lottery of the two draws forms, vanishes.
    """
    p, payoff, cost = (
        (2.0**-540, 2.0**1000, 2.0**-81)
        if X64_ENABLED
        else (2.0**-80, 2.0**100, 2.0**-61)
    )

    def flow(*, z: DiscreteState, action: DiscreteAction) -> FloatND:
        return cost * (1.0 * z - action)

    def prize(*, z: DiscreteState) -> FloatND:
        return payoff * z

    def draw(*, action: DiscreteAction) -> FloatND:
        chance = p * action
        return jnp.stack((1.0 - chance, chance))

    def rare_probability() -> FloatND:
        return jnp.asarray(p)

    def other_probability() -> FloatND:
        return jnp.asarray(1.0 - p)

    grid = DiscreteGrid(category_class=_Bit)
    source = Regime(
        states={"z": grid},
        actions={"action": DiscreteGrid(category_class=_Bit)},
        functions={"utility": flow, "discount_factor": _no_discounting},
        state_transitions={"z": {"rare": StochasticTransition(func=draw)}},
        solver=FactoredGridSearch(),
        certainty_equivalent=None if on_model else certainty_equivalent,
    )
    model = Model(
        n_periods=2,
        regimes={
            "source": source,
            "rare": Regime(states={"z": grid}, functions={"utility": prize}),
            "other": Regime(functions={"utility": _nothing}),
        },
        regime_id_class=_RareRegimeId,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={
            "source": Transition(
                targets={"rare": Periods(values=(0,)), "other": Periods(values=(0,))},
                law={
                    "rare": StochasticTransition(func=rare_probability),
                    "other": StochasticTransition(func=other_probability),
                },
            )
        },
        certainty_equivalent=certainty_equivalent if on_model else LinearExpectation(),
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )
    values = _values(model=model, params={})[(0, "source")][..., 0]
    return values / cost


@pytest.mark.parametrize("on_model", [False, True], ids=["on_regime", "on_model"])
def test_a_subclass_that_overrides_nothing_keeps_a_rare_draw(*, on_model: bool) -> None:
    """p * (p * payoff) = 2 * cost, so action on strictly wins in both states.

    The source values are [1, 2] in cost units; a joint lottery gives [0, 1].
    """
    for certainty_equivalent in (LinearExpectation(), _InheritedExpectation()):
        values = _rare_draw_values(
            certainty_equivalent=certainty_equivalent, on_model=on_model
        )
        np.testing.assert_array_equal(
            values, [1.0, 2.0], err_msg=type(certainty_equivalent).__name__
        )


@categorical(ordered=False)
class _EntryRegimeId:
    source: ScalarInt
    left: ScalarInt
    right: ScalarInt


def _nothing() -> FloatND:
    return jnp.asarray(0.0)


def _for_sure() -> FloatND:
    return jnp.asarray([1.0])


def _sixteenths_and_never() -> FloatND:
    return jnp.asarray([1.0 / 16] * 16 + [0.0])


def _enter_at(match: FloatND) -> FloatND:
    return match


def _assets_from(next_income: FloatND) -> FloatND:
    return 1.0 + next_income


def _left_payoff(income: ContinuousState) -> FloatND:
    return 2.5 + 1.5 * income


def _left_payoff_with_assets(
    *, income: ContinuousState, assets: ContinuousState
) -> FloatND:
    return 2.5 + 1.5 * income + assets**2


def _right_payoff(income: ContinuousState) -> FloatND:
    return 0.5 * income**2


@categorical(ordered=True)
class _Employed:
    no: ScalarInt
    yes: ScalarInt


def _employed_at(match: IntND) -> IntND:
    return match


def _income_of(next_employed: IntND) -> FloatND:
    return jnp.asarray([-0.5, 0.5])[next_employed]


def _employed_payoff(*, income: ContinuousState, employed: DiscreteState) -> FloatND:
    return 2.5 + 1.5 * income + employed


_LINEAR_ENTRY_PARAMS: UserParams = {
    "source": {"koopmans_aggregator": {"discount_factor": 1.0}}
}

_ENTRY_PARAMS: UserParams = {
    "source": {
        "koopmans_aggregator": {"discount_factor": 1.0},
        "certainty_equivalent": {"risk_aversion": 2.0},
    }
}


def _entry_model(
    *,
    solver: GridSearch | FactoredGridSearch,
    mixed: bool,
    at: float = 0.0,
    with_assets: bool = False,
    income_process: bool = True,
    with_employed: bool = False,
    rare_outside: bool = False,
) -> Model:
    """A regime enters `left` at income `at`, given, between its process nodes ±1.

    With `mixed`, it enters `left` or `right` with probability 1/2 each; `right`
    draws its income from its own process, with nodes ±2. With `with_assets`, the
    entry also sets `assets = 1 + income` on `left`'s grid 0, 1, 2. Without
    `income_process`, `left`'s income is a plain grid on the same nodes ±1. With
    `with_employed`, the entry sets `employed` to `yes` instead and income to
    `[-0.5, 0.5][employed]`, on the plain grid; `at` is then unused. With
    `rare_outside`, the entry draws income from 16 equally likely values between the
    nodes and from 2.0, off them, with probability 0, under a linear expectation.
    """
    outputs = {"income": _enter_at}
    left_states: dict[str, Grid] = {
        "income": NormalIIDProcess(n_points=2, mu=0.0, sigma=1.0, gauss_hermite=True)
        if income_process
        else LinSpacedGrid(start=-1.0, stop=1.0, n_points=2)
    }
    left_payoff = _left_payoff
    if with_assets:
        outputs["assets"] = _assets_from
        left_states["assets"] = LinSpacedGrid(start=0.0, stop=2.0, n_points=3)
        left_payoff = _left_payoff_with_assets
    support = jnp.asarray([at])
    if with_employed:
        outputs = {"employed": _employed_at, "income": _income_of}
        left_states = {
            "employed": DiscreteGrid(category_class=_Employed),
            "income": LinSpacedGrid(start=-1.0, stop=1.0, n_points=2),
        }
        left_payoff = _employed_payoff
        support = jnp.asarray([_Employed.yes], dtype=jnp.int32)
    probabilities = _for_sure
    if rare_outside:
        support = jnp.asarray([*(i / 16 for i in range(-15, 16, 2)), 2.0])
        probabilities = _sixteenths_and_never
    source = Regime(
        functions={"utility": _nothing},
        solver=solver,
        certainty_equivalent=None if rare_outside else PowerMean(),
        joint_transitions={
            "left": {
                "match": JointTransition(
                    support_size=len(support),
                    support=support,
                    probabilities=probabilities,
                    outputs=outputs,
                    output_order=tuple(outputs),
                )
            }
        },
    )
    regimes = {
        "source": source,
        "left": Regime(states=left_states, functions={"utility": left_payoff}),
        "right": Regime(
            states={
                "income": NormalIIDProcess(
                    n_points=2, mu=0.0, sigma=2.0, gauss_hermite=True
                )
            },
            functions={"utility": _right_payoff},
        ),
    }
    targets = ("left", "right") if mixed else ("left",)
    return Model(
        regimes=regimes,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_EntryRegimeId,
        initial_nodes={0: "source"},
        edges={
            "source": Transition(
                targets=dict.fromkeys(targets, 0),
                law={
                    t: StochasticTransition(func=_half if mixed else _sure)
                    for t in targets
                },
            )
        },
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )


def _entry_value(
    *,
    mixed: bool,
    at: float = 0.0,
    with_assets: bool = False,
    income_process: bool = True,
    with_employed: bool = False,
    rare_outside: bool = False,
) -> dict[str, float]:
    """The source's value under each solver."""
    return {
        type(solver).__name__: _values(
            model=_entry_model(
                solver=solver,
                mixed=mixed,
                at=at,
                with_assets=with_assets,
                income_process=income_process,
                with_employed=with_employed,
                rare_outside=rare_outside,
            ),
            params=_LINEAR_ENTRY_PARAMS if rare_outside else _ENTRY_PARAMS,
        )[(0, "source")].item()
        for solver in (GridSearch(), FactoredGridSearch())
    }


def _harmonic(*, left: float, right: float | None) -> float:
    """The power mean with exponent -1 of `left`, or of `left` and `right` at 1/2."""
    if right is None:
        return left
    return 1.0 / (0.5 / left + 0.5 / right)


def _next_after(*, x: float, toward: float) -> float:
    """The working precision's neighbour of `x` toward `toward`."""
    dtype = np.float64 if X64_ENABLED else np.float32
    return float(np.nextafter(dtype(x), dtype(toward)))


@pytest.mark.parametrize(
    ("mixed", "expected"),
    [(False, 2.5), (True, 20 / 9)],
    ids=["alone", "mixed"],
)
def test_an_entry_between_process_nodes_is_interpolated_before_the_ce(
    *, mixed: bool, expected: float
) -> None:
    """An entry at income 0 reads `left`'s value 2.5 interpolated between its nodes.

    The interpolation weights are no lottery: in `mixed` the power mean is
    1 / (0.5 / 2.5 + 0.5 / 2) = 20/9, the genuine draw only in `right`.
    """
    got = _entry_value(mixed=mixed)
    aaae(got["FactoredGridSearch"], expected, decimal=DECIMAL_PRECISION)
    aaae(got["FactoredGridSearch"], got["GridSearch"], decimal=DECIMAL_PRECISION)


def _outer_node(*, side: str) -> float:
    """`left`'s outer income node on `side`, as the working precision holds it.

    Gauss-Hermite nodes are ±1 only up to rounding: at float32 they are
    ±0.99999994, so a literal ±1 lies outside them.
    """
    nodes = NormalIIDProcess(n_points=2, mu=0.0, sigma=1.0, gauss_hermite=True).to_jax()
    return float(nodes[-1] if side == "upper" else nodes[0])


@pytest.mark.parametrize("mixed", [False, True], ids=["alone", "mixed"])
@pytest.mark.parametrize("x", [-0.75, -0.25, 0.25, 0.875])
def test_an_entry_between_the_process_nodes_reads_the_linear_interpolant(
    *, mixed: bool, x: float
) -> None:
    """`left`'s value at an interior entry is 2.5 + 1.5 * income."""
    expected = _harmonic(left=2.5 + 1.5 * x, right=2.0 if mixed else None)
    got = _entry_value(mixed=mixed, at=x)
    aaae(got["FactoredGridSearch"], expected, decimal=DECIMAL_PRECISION)
    aaae(got["FactoredGridSearch"], got["GridSearch"], decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("mixed", [False, True], ids=["alone", "mixed"])
@pytest.mark.parametrize("side", ["lower", "upper"])
@pytest.mark.parametrize("inside", [False, True], ids=["at", "inside"])
def test_an_entry_at_or_inside_an_outer_node_reads_the_linear_interpolant(
    *, mixed: bool, side: str, inside: bool
) -> None:
    """At an outer node and one representable step inside it, V is 2.5 + 1.5 * x."""
    node = _outer_node(side=side)
    at = _next_after(x=node, toward=0.0) if inside else node
    expected = _harmonic(left=2.5 + 1.5 * at, right=2.0 if mixed else None)
    got = _entry_value(mixed=mixed, at=at)
    aaae(got["FactoredGridSearch"], expected, decimal=DECIMAL_PRECISION)
    aaae(got["FactoredGridSearch"], got["GridSearch"], decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("mixed", [False, True], ids=["alone", "mixed"])
@pytest.mark.parametrize("side", ["lower", "upper"])
def test_an_entry_outside_the_process_nodes_has_no_value(
    *, mixed: bool, side: str
) -> None:
    """One representable step beyond an outer node, the continuation is NaN."""
    node = _outer_node(side=side)
    at = _next_after(x=node, toward=2.0 * node)
    for solver in (GridSearch(), FactoredGridSearch()):
        model = _entry_model(solver=solver, mixed=mixed, at=at)
        with pytest.raises(InvalidValueFunctionError, match="all values are NaN"):
            model.solve(params=_ENTRY_PARAMS, log_level="off")


def test_an_entry_off_the_process_nodes_with_probability_zero_is_ignored() -> None:
    """An impossible income off the nodes leaves the expectation 2.5, as GridSearch.

    16 equally likely incomes between the nodes average to 0, and `left` is
    2.5 + 1.5 * income; income 2.0, off the nodes, has probability 0.
    """
    got = _entry_value(mixed=False, rare_outside=True)
    aaae(got["FactoredGridSearch"], 2.5, decimal=DECIMAL_PRECISION)
    aaae(got["FactoredGridSearch"], got["GridSearch"], decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("income_process", [True, False], ids=["process", "grid"])
@pytest.mark.parametrize(
    ("mixed", "at", "expected"),
    [(False, 0.0, 3.5), (True, 0.5, 92 / 31)],
    ids=["alone", "mixed"],
)
def test_a_law_that_reads_another_law_of_its_target_reads_its_value(
    *, mixed: bool, at: float, expected: float, income_process: bool
) -> None:
    """`assets = 1 + income` reads the entered income, not a node or another draw.

    At income 0.5, `left` is 2.5 + 0.75 + 2.5 (assets 1.5 interpolated on 0, 1, 4),
    and the power mean with `right`'s 2 is 92/31. `right`'s income draw is not
    `left`'s income.
    """
    got = _entry_value(
        mixed=mixed, at=at, with_assets=True, income_process=income_process
    )
    aaae(got["FactoredGridSearch"], expected, decimal=DECIMAL_PRECISION)
    aaae(got["FactoredGridSearch"], got["GridSearch"], decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("x", [-0.5, 0.25])
def test_the_mixed_value_has_the_slope_of_the_harmonic_continuation(
    *, x: float
) -> None:
    """dV/d(at) = 0.75 * V**2 / L**2 at an interior entry, L = 2.5 + 1.5 * at.

    V = 1 / (0.5 / L + 0.5 / 2) is the power mean of the interpolated `left` and the
    drawn `right`. A central difference of the published value, with the step at
    the cube root of the working precision's epsilon, carries an error of order
    eps**(2/3); the interpolation is linear between the nodes ±1, so both
    evaluation points lie on one piece.
    """
    dtype = np.float64 if X64_ENABLED else np.float32
    eps = float(np.finfo(dtype).eps)
    step = float(dtype(eps ** (1 / 3)))
    lo, hi = float(dtype(x - step)), float(dtype(x + step))
    low, high = _entry_value(mixed=True, at=lo), _entry_value(mixed=True, at=hi)
    left = 2.5 + 1.5 * x
    value = _harmonic(left=left, right=2.0)
    expected = 0.75 * value**2 / left**2
    rtol = 50 * eps ** (2 / 3)
    for solver in ("FactoredGridSearch", "GridSearch"):
        slope = (high[solver] - low[solver]) / (hi - lo)
        np.testing.assert_allclose(slope, expected, rtol=rtol, err_msg=solver)


@pytest.mark.parametrize(
    ("mixed", "expected"), [(False, 4.25), (True, 2.72)], ids=["alone", "mixed"]
)
def test_a_law_that_reads_a_discrete_law_of_its_target_reads_its_code(
    *, mixed: bool, expected: float
) -> None:
    """`income = [-0.5, 0.5][employed]` indexes with the entered code `yes`.

    `left` is 2.5 + 0.75 + 1 = 4.25; its power mean with `right`'s 2 is 2.72.
    """
    got = _entry_value(mixed=mixed, with_employed=True)
    aaae(got["FactoredGridSearch"], expected, decimal=DECIMAL_PRECISION)
    aaae(got["FactoredGridSearch"], got["GridSearch"], decimal=DECIMAL_PRECISION)


def _income_ignoring_the_shock(
    *, income: ContinuousState, shock: FloatND
) -> ContinuousState:
    del shock
    return 0.9 * income


def _saving_and_shock(*, saving: ContinuousAction, shock: FloatND) -> ContinuousState:
    return saving + shock


def _saving_ignoring_the_shock(
    *, saving: ContinuousAction, shock: FloatND
) -> ContinuousState:
    del shock
    return saving


def _saving_ignoring_income(
    *, saving: ContinuousAction, next_income: ContinuousState
) -> ContinuousState:
    del next_income
    return saving


def _shock_probabilities() -> FloatND:
    return jnp.array([0.25, 0.75])


def _squared_loss(
    *, wealth: ContinuousState, income: ContinuousState, saving: ContinuousAction
) -> FloatND:
    return -((wealth + income - saving) ** 2)


def _wealth_and_income(*, wealth: ContinuousState, income: ContinuousState) -> FloatND:
    return wealth + income


def _saver(
    *,
    solver: Solver,
    income: Grid,
    state_transitions: Mapping[str, Callable[..., ContinuousState]],
    outputs: Mapping[str, Callable[..., ContinuousState]],
) -> Model:
    """Two periods of saving out of wealth and income, then a final value.

    `outputs` are the laws of a joint draw of `shock`; `state_transitions` the others.
    """
    grid = LinSpacedGrid(start=0.0, stop=1.0, n_points=4)
    states = {"wealth": grid, "income": income}
    draws = (
        {
            "shock": JointTransition(
                support_size=2,
                support=jnp.array([0.0, 0.1]),
                probabilities=_shock_probabilities,
                outputs=outputs,
                output_order=tuple(outputs),
            )
        }
        if outputs
        else {}
    )
    return Model(
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_ShockRegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"alive": (0,), "last": (1,)}},
        regimes={
            "alive": Regime(
                solver=solver,
                states=states,
                state_transitions=state_transitions,
                actions={"saving": grid},
                functions={"utility": _squared_loss},
                joint_transitions={"alive": draws, "last": draws} if draws else {},
            ),
            "last": Regime(
                solver=solver, states=states, functions={"utility": _wealth_and_income}
            ),
        },
    )


@pytest.mark.parametrize(
    ("income", "state_transitions", "outputs"),
    [
        (
            LinSpacedGrid(start=0.0, stop=1.0, n_points=4),
            {},
            {"wealth": _saving_and_shock, "income": _income_ignoring_the_shock},
        ),
        (
            LinSpacedGrid(start=0.0, stop=1.0, n_points=4),
            {},
            {
                "wealth": _saving_ignoring_the_shock,
                "income": _income_ignoring_the_shock,
            },
        ),
        (
            NormalIIDProcess(n_points=3, mu=0.5, sigma=0.2, gauss_hermite=True),
            {"wealth": _saving_ignoring_income},
            {},
        ),
    ],
    ids=["one-law-of-two", "every-law", "a-drawn-state"],
)
def test_a_law_may_take_a_draw_and_ignore_it(
    *,
    income: Grid,
    state_transitions: Mapping[str, Callable[..., ContinuousState]],
    outputs: Mapping[str, Callable[..., ContinuousState]],
) -> None:
    """A draw no law depends on changes no value, however many laws take it."""
    got, expected = (
        _values(
            model=_saver(
                solver=solver,
                income=income,
                state_transitions=state_transitions,
                outputs=outputs,
            ),
            params={"discount_factor": 0.9},
        )
        for solver in (FactoredGridSearch(), GridSearch())
    )
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        aaae(got[key], value, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("limit", [100, 20, 5, 4])
def test_a_table_beyond_the_index_limit_is_read_at_the_same_entries(
    *, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    """A table too large for one int32 index is read by a row and a column index.

    The limit is lowered instead of allocating more than 2^31 entries.
    """
    values = jnp.asarray(np.random.default_rng(0).normal(size=(3, 4, 5)))
    read = {
        "values": values,
        "axes": ("a", "b", "c"),
        "coords": frozendict(
            {
                0: (jnp.asarray([0.5, 1.75]), ("m",)),
                2: (jnp.asarray([3.25, 0.0]), ("m",)),
            }
        ),
        "out_axes": ("b", "m"),
        "pinned": (),
    }
    expected = tables.read_linear(**read)
    monkeypatch.setattr(tables, "_MAX_FLAT_INDEX", limit)

    np.testing.assert_array_equal(tables.read_linear(**read), expected)


def test_a_joint_choice_among_more_combinations_than_int32_counts_is_refused() -> None:
    """Choices are numbered in int32, so a larger product has no valid numbering."""

    def choose(values: FloatND) -> FloatND:
        table = tables.Table(value=values, axes=("a", "b", "member"))
        best, _ = tables.collective_max(
            t=table, axes_out=("member",), member="member", weights=(0.5, 0.5)
        )
        return tables.masked(best)

    values = jax.ShapeDtypeStruct((70_000, 35_000, 2), jnp.float32)
    with pytest.raises(ExecutionPlanningError, match="2,450,000,000"):
        jax.eval_shape(choose, values)


@pytest.mark.parametrize(
    ("variant", "discounted"),
    [
        (variant, not variant.startswith(("curved", "floored")))
        for variant in fm.AGGREGATORS
        if not variant.startswith("decoupled")
    ]
    + [("decoupled", True), ("decoupled_phased", True), ("decoupled_curved", False)],
)
def test_a_discounted_sum_is_recognised_from_the_aggregators_body(
    *, variant: str, discounted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`utility + weight * CE` is planned as expected utility, whatever its name.

    Any other function of the two is evaluated before the first maximum.
    """
    irs = _term_irs(case=f"aggregator_{variant}", monkeypatch=monkeypatch, disabled=())
    ir = next(ir for (regime, _), (_, ir) in irs.items() if regime == "alive")

    assert (ir.aggregator is None) is discounted
    assert any(f.kind == "discount" for f in ir.factors) is discounted


def _action_values(seed: int) -> tuple[FloatND, FloatND, BoolND]:
    """Two profiles over 40 cells and 3 x 4 actions: ties, NaN, -inf, infeasible."""
    rng = np.random.default_rng(seed)
    objective = rng.integers(0, 3, size=(40, 3, 4)).astype(float)
    stored = rng.integers(0, 5, size=(40, 3, 4)).astype(float)
    feasible = rng.random((40, 3, 4)) < 0.7
    feasible[0] = False
    objective[1, 2, 1] = stored[2, 0, 3] = np.nan
    feasible[1, 2, 1] = feasible[2, 0, 3] = True
    objective[3, 1, 1], feasible[3, 1, 1] = np.nan, False
    objective[4] = stored[4] = -np.inf
    stored[5] = -np.inf
    return jnp.asarray(objective), jnp.asarray(stored), jnp.asarray(feasible)


@pytest.mark.parametrize("orders", [(("a", "b"),), (("a",), ("b",)), (("b",), ("a",))])
def test_a_decoupled_max_agrees_with_grid_search_in_any_order(
    orders: tuple[tuple[VarName, ...], ...],
) -> None:
    """The stored value at the objective's choice, ties to the larger stored value."""
    objective, stored, feasible = _action_values(seed=0)
    _, expected = jax.vmap(
        lambda o, s, f: household_argmax_and_readout(
            selection=o[..., None], readout=s[..., None], where=f, weights=jnp.ones(1)
        )
    )(objective, stored, feasible)

    table = tables.Table(
        jnp.stack([objective, stored], axis=-1),
        ("x", "a", "b", "profile"),
        jnp.stack([feasible, feasible], axis=-1),
    )
    for gone in orders:
        table = tables.decoupled_max(
            t=table,
            axes_out=tuple(a for a in table.axes if a not in gone),
            profile="profile",
        )

    got = tables.masked(tables.stored_value(t=table, profile="profile"))
    np.testing.assert_array_equal(got, expected[..., 0])


@pytest.mark.parametrize("orders", [(("a",), ("b",)), (("b",), ("a",))])
def test_a_decoupled_smoothed_max_may_reduce_one_action_after_another(
    orders: tuple[tuple[VarName, ...], ...],
) -> None:
    """Two smoothed choices in turn have the value of the joint smoothed choice."""
    objective, stored, feasible = _action_values(seed=1)
    joint = tables.Table(
        jnp.stack([objective, stored], axis=-1),
        ("x", "a", "b", "profile"),
        jnp.stack([feasible, feasible], axis=-1),
    )
    expected = tables.decoupled_logsumexp(
        t=joint, axes_out=("x", "profile"), profile="profile", scale=0.5
    )
    got = joint
    for gone in orders:
        got = tables.decoupled_logsumexp(
            t=got,
            axes_out=tuple(a for a in got.axes if a not in gone),
            profile="profile",
            scale=0.5,
        )

    np.testing.assert_allclose(
        tables.masked(got),
        tables.masked(expected),
        rtol=1e-12 if X64_ENABLED else 1e-5,
        atol=1e-12 if X64_ENABLED else 1e-5,
    )


@categorical(ordered=False)
class _StructuredAggregatorRegimeId:
    source: ScalarInt
    target: ScalarInt


@categorical(ordered=False)
class _StructuredAggregatorChoice:
    first: ScalarInt
    second: ScalarInt


def _structured_aggregator_flow(*, choice: DiscreteAction) -> FloatND:
    return 7.0 + choice


def _structured_aggregator_terminal(*, outcome: DiscreteState) -> FloatND:
    return 11.0 * (1 - outcome)


def _structured_aggregator_outcome(*, choice: DiscreteAction) -> DiscreteState:
    return choice


def _structured_aggregator_bundle() -> tuple[FloatND, FloatND]:
    return jnp.asarray(2.0), jnp.asarray(3.0)


def _structured_aggregator_mapping() -> frozendict[str, FloatND]:
    return frozendict({"first": jnp.asarray(2.0), "second": jnp.asarray(3.0)})


def _structured_aggregator_mixed() -> tuple[IntND, FloatND]:
    return jnp.asarray(1, dtype=jnp.int32), jnp.asarray([2.0, 3.0])


def _structured_aggregator_fee() -> FloatND:
    return jnp.asarray(5.0)


def _structured_generic_leading(
    *, bundle: tuple[FloatND, FloatND], fee: FloatND, utility: FloatND, CE: FloatND
) -> FloatND:
    del CE
    return fee + bundle[0] * utility


def _structured_generic_trailing(
    *, utility: FloatND, CE: FloatND, bundle: tuple[FloatND, FloatND], fee: FloatND
) -> FloatND:
    del CE
    return fee + bundle[0] * utility


def _structured_generic_mapping_leading(
    *, bundle: frozendict[str, FloatND], fee: FloatND, utility: FloatND, CE: FloatND
) -> FloatND:
    del CE
    return fee + bundle["first"] * utility


def _structured_generic_mapping_trailing(
    *, utility: FloatND, CE: FloatND, bundle: frozendict[str, FloatND], fee: FloatND
) -> FloatND:
    del CE
    return fee + bundle["first"] * utility


def _structured_generic_mixed(
    *, bundle: tuple[IntND, FloatND], fee: FloatND, utility: FloatND, CE: FloatND
) -> FloatND:
    del CE
    return fee + bundle[1][bundle[0]] * utility


def _structured_undiscounted(*, utility: FloatND, CE: FloatND) -> FloatND:
    return utility + CE


def _structured_discounted_tuple_leading(
    *, bundle: tuple[FloatND, FloatND], utility: FloatND, CE: FloatND
) -> FloatND:
    return utility + bundle[0] * CE


def _structured_discounted_tuple_trailing(
    *, utility: FloatND, CE: FloatND, bundle: tuple[FloatND, FloatND]
) -> FloatND:
    return utility + bundle[0] * CE


def _structured_discounted_mapping_leading(
    *, bundle: frozendict[str, FloatND], utility: FloatND, CE: FloatND
) -> FloatND:
    return utility + bundle["first"] * CE


def _structured_discounted_mapping_trailing(
    *, utility: FloatND, CE: FloatND, bundle: frozendict[str, FloatND]
) -> FloatND:
    return utility + bundle["first"] * CE


def _structured_aggregator_model(
    *,
    solver: GridSearch | FactoredGridSearch,
    aggregator: (
        Callable[..., FloatND]
        | Phased[Callable[..., FloatND], Callable[..., FloatND]]
        | Decoupled
    ),
    mapping: bool = False,
    mixed: bool = False,
    fee: bool = True,
    taste_shocks: bool = False,
) -> Model:
    """Two actions have (utility, continuation) equal to (7, 11) and (8, 0)."""
    grid = DiscreteGrid(category_class=_StructuredAggregatorChoice)
    return Model(
        n_periods=2,
        regimes={
            "source": Regime(
                actions={"choice": grid},
                state_transitions={"outcome": _structured_aggregator_outcome},
                functions={
                    "utility": _structured_aggregator_flow,
                    "bundle": _structured_aggregator_mixed
                    if mixed
                    else (
                        _structured_aggregator_mapping
                        if mapping
                        else _structured_aggregator_bundle
                    ),
                    **({"fee": _structured_aggregator_fee} if fee else {}),
                },
                koopmans_aggregator=aggregator,
                taste_shocks=ExtremeValueTasteShocks() if taste_shocks else None,
                solver=solver,
            ),
            "target": Regime(
                states={"outcome": grid},
                functions={"utility": _structured_aggregator_terminal},
            ),
        },
        regime_id_class=_StructuredAggregatorRegimeId,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={"source": {"target": Periods(values=(0,))}},
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )


@pytest.mark.parametrize("solver", [GridSearch(), FactoredGridSearch()])
@pytest.mark.parametrize("mapping", [False, True], ids=["tuple", "mapping"])
@pytest.mark.parametrize("leading", [False, True])
def test_structured_aggregator_arguments_keep_their_named_roles(
    *, solver: GridSearch | FactoredGridSearch, mapping: bool, leading: bool
) -> None:
    """The declared values 5 + 2 * [7, 8] select the second action, worth 21."""
    if mapping:
        aggregator = (
            _structured_generic_mapping_leading
            if leading
            else _structured_generic_mapping_trailing
        )
    else:
        aggregator = (
            _structured_generic_leading if leading else _structured_generic_trailing
        )
    model = _structured_aggregator_model(
        solver=solver,
        aggregator=aggregator,
        mapping=mapping,
    )
    values = _values(model=model, params={})[(0, "source")]
    aaae(values, 21.0, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("solver", [GridSearch(), FactoredGridSearch()])
def test_structured_aggregator_preserves_each_leafs_dtype_and_shape(
    *, solver: GridSearch | FactoredGridSearch
) -> None:
    """An integer selector reads a vector coefficient and gives values [26, 29]."""
    model = _structured_aggregator_model(
        solver=solver, aggregator=_structured_generic_mixed, mixed=True
    )
    values = _values(model=model, params={})[(0, "source")]
    aaae(values, 29.0, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("solver", [GridSearch(), FactoredGridSearch()])
@pytest.mark.parametrize("phased", [False, True])
def test_decoupled_structured_objective_chooses_by_its_declared_body(
    *, solver: GridSearch | FactoredGridSearch, phased: bool
) -> None:
    """Objectives [19, 21] choose the second action and read its stored value 8."""
    objective = (
        Phased(solve=_structured_generic_leading, simulate=_structured_generic_trailing)
        if phased
        else _structured_generic_leading
    )
    model = _structured_aggregator_model(
        solver=solver,
        aggregator=Decoupled(objective=objective, value=_structured_undiscounted),
    )
    values = _values(model=model, params={})[(0, "source")]
    aaae(values, 8.0, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("solver", [GridSearch(), FactoredGridSearch()])
@pytest.mark.parametrize("mapping", [False, True], ids=["tuple", "mapping"])
@pytest.mark.parametrize("leading", [False, True])
def test_structured_discounted_sum_keeps_its_taste_shock_support(
    *, solver: GridSearch | FactoredGridSearch, mapping: bool, leading: bool
) -> None:
    """A structured coefficient gives action values [29, 8] before EV1 reduction."""
    if mapping:
        aggregator = (
            _structured_discounted_mapping_leading
            if leading
            else _structured_discounted_mapping_trailing
        )
    else:
        aggregator = (
            _structured_discounted_tuple_leading
            if leading
            else _structured_discounted_tuple_trailing
        )
    model = _structured_aggregator_model(
        solver=solver,
        aggregator=aggregator,
        mapping=mapping,
        fee=False,
        taste_shocks=True,
    )
    scale = 4.0
    values = _values(
        model=model, params={"source": {"taste_shocks": {"scale": scale}}}
    )[(0, "source")]
    expected = 29.0 + scale * math.log1p(math.exp((8.0 - 29.0) / scale))
    aaae(values, expected, decimal=DECIMAL_PRECISION)


def _discounted(
    *, bundle: ArgumentTree, fee: FloatND, utility: FloatND, CE: FloatND
) -> FloatND:
    del fee
    leaves = jax.tree.leaves(bundle)
    coefficient = leaves[0] if leaves else jnp.asarray(2.0)
    return utility + coefficient * CE


def _generic(
    *, bundle: ArgumentTree, fee: FloatND, utility: FloatND, CE: FloatND
) -> FloatND:
    del CE
    leaves = jax.tree.leaves(bundle)
    coefficient = leaves[0] if leaves else jnp.asarray(2.0)
    return fee + coefficient * utility


@pytest.mark.parametrize(
    "signature", tuple(itertools.permutations(("bundle", "fee", "utility", "CE")))
)
@pytest.mark.parametrize("width", [0, 1, 2, 3])
@pytest.mark.parametrize("mapping", [False, True])
def test_discount_recognition_tracks_whole_argument_leaf_spans(
    *, signature: tuple[ReferenceName, ...], width: int, mapping: bool
) -> None:
    values = tuple(jnp.asarray(i + 2.0) for i in range(width))
    example = (
        frozendict({f"leaf{i}": values[i] for i in range(width)}) if mapping else values
    )
    leaves, treedef = jax.tree.flatten(example)
    shape = facts.NodeShape(
        treedef=treedef,
        leaves=tuple(
            jax.ShapeDtypeStruct(value.shape, value.dtype) for value in leaves
        ),
    )
    dtypes = frozendict(
        {
            name: shape if name == "bundle" else jnp.result_type(float)
            for name in signature
        }
    )
    for function, expected in ((_discounted, True), (_generic, False)):
        aggregator: Bound[ArgumentTree] = Bound(
            fn=function,
            name="koopmans_aggregator",
            consts=frozendict(),
            runtime=frozendict(),
            free=signature,
        )
        assert (
            is_discounted_sum(
                aggregator=aggregator, dtypes=dtypes, params=Params(flat=frozendict())
            )
            is expected
        )


type Bundle = tuple[IntND, FloatND] | frozendict[str, ValueND]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Bundle:
    mapping: bool

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return (("source", "shift"),)

    def __call__(
        self, *, values: VarValues, period: Period, params: Params
    ) -> ArgumentTree:
        del period
        point = values.get("state", jnp.asarray(0, jnp.int32))
        selector = jnp.asarray(point % 2, jnp.int32)
        shift = cast("FloatND", params.get(regime="source", key="shift"))
        weights = jnp.asarray([2.0, 3.0]) + point + shift
        return (
            frozendict({"selector": selector, "weights": weights})
            if self.mapping
            else (selector, weights)
        )


def _use_bundle(*, utility: FloatND, CE: FloatND, bundle: Bundle) -> FloatND:
    if isinstance(bundle, tuple):
        selector, weights = bundle
    else:
        selector, weights = bundle["selector"], bundle["weights"]
    assert selector.dtype == jnp.int32
    assert selector.shape == ()
    assert weights.shape == (2,)
    return weights[selector] * utility + CE**2


def _params(*, shift: float) -> Params:
    return Params(
        flat=frozendict({"source": frozendict({"shift": jnp.asarray(shift)})})
    )


def _argument_ir(
    *, mapping: bool, n_points: int, scope: tuple[VarName, ...]
) -> tuple[BellmanIR, Step]:
    function = _Bundle(mapping=mapping)
    example = function(values=frozendict(), period=0, params=_params(shift=0.0))
    factor = Factor(
        id="k0",
        kind="agg_arg",
        source="bundle",
        scope=scope,
        fn=function,
        cell=tuple(
            jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
            for leaf in jax.tree.leaves(example)
        ),
    )
    aggregator = Bound(
        fn=_use_bundle,
        name="koopmans_aggregator",
        consts=frozendict(),
        runtime=frozendict(),
        free=("utility", "CE", "bundle"),
    )
    ir = BellmanIR(
        regime="source",
        periods=(0,),
        vars=frozendict(
            {
                "state": Var(
                    name="state",
                    kind="state",
                    discrete=True,
                    values=read_only_grid(np.arange(n_points, dtype=np.int32)),
                )
            }
        ),
        factors=(factor,),
        states=scope,
        actions=(),
        axis_order=scope,
        target_order=(),
        blocks=frozendict(),
        aggregator=Aggregator(
            fns=(aggregator,),
            args=(("bundle", "k0"),),
        ),
    )
    return ir, Step(id="k0", kind="build", inputs=(), axes=scope, detail=factor)


def _context(*, ir: BellmanIR, grids: env.Grids, params: Params) -> EvalContext:
    return EvalContext(
        ir=ir,
        order=ir.axis_order,
        grids=grids,
        blocks=frozendict(),
        period=0,
        v_next=frozendict(),
        schedule=Schedule(),
        params=params,
    )


@pytest.mark.parametrize("mapping", [False, True])
@pytest.mark.parametrize("scope", [(), ("state",)])
@pytest.mark.parametrize("chunked", [False, True])
def test_an_aggregators_argument_keeps_its_structure_dtypes_and_parameters(
    *,
    monkeypatch: pytest.MonkeyPatch,
    mapping: bool,
    scope: tuple[VarName, ...],
    chunked: bool,
) -> None:
    if chunked:
        monkeypatch.setattr(env, "EVAL_CHUNK", 4)
        monkeypatch.setattr(build, "EVAL_CHUNK", 4)
    ir, build_step = _argument_ir(mapping=mapping, n_points=6, scope=scope)
    factor = build_step.factor
    assert factor is not None
    grid = jnp.arange(6, dtype=jnp.int32)
    for shift in (0.0, 5.0):
        ctx = _context(
            ir=ir, grids=frozendict({"state": grid}), params=_params(shift=shift)
        )
        table = build.PRIMITIVE.impl(ctx=ctx, step=build_step, env=frozendict())
        leaves = jax.tree.leaves(env.as_cells(table).value)
        for leaf, one in zip(leaves, factor.cell, strict=True):
            assert leaf.dtype == one.dtype
            assert leaf.shape == ((6,) if scope else ()) + one.shape
        assert build.PRIMITIVE.table_bytes(ir=ir, step=build_step) == sum(
            leaf.size * leaf.dtype.itemsize for leaf in leaves
        )
        point = grid if scope else jnp.asarray(0, jnp.int32)
        inputs = frozendict(
            {
                "k0": table,
                "u": tables.Table(jnp.asarray(7.0) + point, scope),
                "ce": tables.Table(jnp.full(point.shape, 11.0), scope),
            }
        )
        step = Step(
            id="w",
            kind="koopmans",
            inputs=("u", "ce", "k0"),
            axes=scope,
            detail=Koopmans(
                utility=("u",),
                continuation="ce",
                args=frozendict({"bundle": "k0"}),
            ),
        )
        result = env.value_of(
            env.as_table(koopmans.PRIMITIVE.impl(ctx=ctx, step=step, env=inputs))
        )
        expected = (2.0 + point + shift + point % 2) * (7.0 + point) + 121.0
        np.testing.assert_array_equal(result, expected)
        if scope:
            sliced = frozendict(
                {
                    key: env.slice_table(
                        obj=value, blocks=frozendict({"state": (2, 2)})
                    )
                    for key, value in inputs.items()
                }
            )
            sliced_result = env.value_of(
                env.as_table(koopmans.PRIMITIVE.impl(ctx=ctx, step=step, env=sliced))
            )
            np.testing.assert_array_equal(sliced_result, expected[2:4])


def test_a_chunked_argument_fills_all_its_leaves_in_one_loop(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The function runs once per point, however many leaves it returns."""
    monkeypatch.setattr(env, "EVAL_CHUNK", 4)

    def cells(grid: IntND) -> ArgumentTree:
        return env.evaluate_cells(
            fn=_Bundle(mapping=True),
            scope=("state",),
            grids=frozendict({"state": grid}),
            period=0,
            params=_params(shift=0.0),
        ).value

    program = jax.make_jaxpr(cells)(jnp.arange(6, dtype=jnp.int32))

    loops = [eqn for eqn in program.jaxpr.eqns if eqn.primitive.name == "scan"]
    assert len(loops) == 1


def _use_nested_bundle(
    *, utility: FloatND, CE: FloatND, bundle: ArgumentTree
) -> FloatND:
    assert isinstance(bundle, tuple)
    assert len(bundle) == 2
    assert bundle[0] == ()
    assert isinstance(bundle[1], frozendict)
    assert isinstance(bundle[1]["payload"], tuple)
    leaves = jax.tree.leaves(bundle)
    return utility**2 + CE + (leaves[0] if leaves else 0.0)


@pytest.mark.parametrize("width", [0, 1])
@pytest.mark.parametrize("scope", [(), ("state",)])
def test_generic_aggregation_restores_empty_and_single_leaf_nested_containers(
    *, width: int, scope: tuple[VarName, ...]
) -> None:
    point = jnp.arange(3, dtype=float) if scope else jnp.asarray(0.0)
    payload = (jnp.full(point.shape, 3.0),) if width else ()
    ir, _ = _argument_ir(mapping=False, n_points=3, scope=scope)
    ir = dataclasses.replace(
        ir,
        aggregator=Aggregator(
            fns=(
                Bound(
                    fn=_use_nested_bundle,
                    name="koopmans_aggregator",
                    consts=frozendict(),
                    runtime=frozendict(),
                    free=("utility", "CE", "bundle"),
                ),
            ),
            args=(("bundle", "k0"),),
        ),
    )
    inputs = frozendict(
        {
            "u": tables.Table(7.0 + point, scope),
            "ce": tables.Table(jnp.full(point.shape, 11.0), scope),
            "k0": tables.Cells(((), frozendict({"payload": payload})), scope),
        }
    )
    step = Step(
        id="w",
        kind="koopmans",
        inputs=("u", "ce", "k0"),
        axes=scope,
        detail=Koopmans(
            utility=("u",), continuation="ce", args=frozendict({"bundle": "k0"})
        ),
    )
    ctx = _context(ir=ir, grids=frozendict({"state": point}), params=_params(shift=0.0))
    actual = env.value_of(
        env.as_table(koopmans.PRIMITIVE.impl(ctx=ctx, step=step, env=inputs))
    )
    np.testing.assert_array_equal(actual, (7.0 + point) ** 2 + 11.0 + 3.0 * width)


@pytest.mark.parametrize("event_width", [1, 10_000])
@pytest.mark.parametrize("dtype", ["int32", "float32"])
def test_argument_memory_accounts_event_axes_without_changing_chunk_threshold(
    *,
    monkeypatch: pytest.MonkeyPatch,
    event_width: int,
    dtype: Literal["int32", "float32"],
) -> None:
    monkeypatch.setattr(build, "EVAL_CHUNK", 4)
    for points in (3, 5):
        ir, _ = _argument_ir(mapping=False, n_points=points, scope=("state",))
        factor = Factor(
            id="arg",
            kind="agg_arg",
            source="arg",
            scope=("state",),
            cell=(
                jax.ShapeDtypeStruct((event_width,), dtype),
                jax.ShapeDtypeStruct((), "int32"),
            ),
        )
        step = Step(id="arg", kind="build", inputs=(), axes=("state",), detail=factor)
        cell_bytes = event_width * np.dtype(dtype).itemsize + 4
        assert build.PRIMITIVE.table_bytes(ir=ir, step=step) == points * cell_bytes
        expected_temp = 2 * points * cell_bytes if points == 3 else 8 * cell_bytes + 100
        assert (
            build.PRIMITIVE.temp_bytes(ir=ir, step=step, inputs=(), workspace=100)
            == expected_temp
        )
