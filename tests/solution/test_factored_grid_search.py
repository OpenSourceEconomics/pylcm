"""`FactoredGridSearch` agrees with `GridSearch` and refuses what it cannot solve.

Every model is built twice: once as declared, with `GridSearch`, and once with every
regime that declares `GridSearch` switched to `FactoredGridSearch`. Both are solved by
`model.solve()`, and every period's values must agree.
"""

import contextlib
import dataclasses
import functools
import pickle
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

from _lcm.bellman_compiler import rules
from _lcm.bellman_compiler.backend import codegen
from _lcm.bellman_compiler.backend.planner import BellmanPlan, Schedule, StepId
from _lcm.bellman_compiler.frontend.binding import bind, regime_probabilities
from _lcm.bellman_compiler.frontend.context import ModelContext, NotRepresentable
from _lcm.bellman_compiler.ir import facts
from _lcm.bellman_compiler.ir import params as ir_params
from _lcm.bellman_compiler.ir.graph import BellmanIR, Period, VarName
from _lcm.bellman_compiler.ir.params import FlatParamsView
from _lcm.bellman_compiler.primitives import tables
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
from _lcm.grids import Grid
from _lcm.regime_building.age_normalization import PeriodizedEconFunction
from _lcm.solution.contract import SolverBuildContext
from _lcm.time import ModelTime
from _lcm.typing import ArgumentTree, EconFunctionArg
from lcm import ExecutionConfig, LinSpacedGrid, Model, Regime
from lcm import shocks as lcm_shocks
from lcm.composition_actions import (
    CompositionAction,
    MutualConsent,
    PCOnWeight,
    Transfer,
)
from lcm.exceptions import (
    InvalidRegimeTransitionProbabilitiesError,
    ShockDeclarationError,
    UnsupportedModelError,
)
from lcm.persistence import load_solution, save_solution
from lcm.shocks import MonteCarlo
from lcm.solver_api import ResultRetention, SolutionResult
from lcm.solvers import FactoredGridSearch, GridSearch
from lcm.typing import ContinuousAction, FloatND, RegimeName, UserParams, ValueND
from tests.conftest import X64_ENABLED, assert_agrees_to_ulp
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
        with ir_params.runtime(context.flat):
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
        precautionary_savings_health,
        stochastic_volatility,
        tiny,
    )

    return {
        # composition actions under `Consent` (the singles' formation, with a
        # counterparty) and `PCOnActions` (the couple's divorce)
        "collective_household": lambda: (
            collective_household.get_model(
                n_periods=4, wealth_n_points=8, consumption_n_points=6
            ),
            collective_household.get_params(divorce_cost=0.5),
        ),
        "tiny": lambda: (tiny.get_model(), tiny.get_params()),
        "mortality": lambda: (
            mortality.get_model(n_periods=4),
            mortality.get_params(n_periods=4),
        ),
        "iskhakov_et_al_2017": lambda: (
            iskhakov_et_al_2017.get_model.__wrapped__(n_periods=6),
            iskhakov_et_al_2017.get_params(n_periods=6),
        ),
        "precautionary_savings_health": lambda: (
            precautionary_savings_health.get_model(),
            precautionary_savings_health.get_params(),
        ),
        "stochastic_volatility": lambda: (
            stochastic_volatility.get_model.__wrapped__(),
            stochastic_volatility.get_params(),
        ),
        "epstein_zin_power_mean": lambda: (
            epstein_zin.get_model(certainty_equivalent=PowerMean()),
            epstein_zin.get_params(risk_aversion=2.0),
        ),
        "epstein_zin_expected_utility": lambda: (
            epstein_zin.get_model(certainty_equivalent=None),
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
        | _review_models()
        | {"term_indexed": fm.indexed_term_model}
    )


def _review_models() -> dict[str, Callable[[], ModelAndParams]]:
    """Models whose values once differed from `GridSearch`, or that failed to solve."""
    cases: dict[str, Callable[[], ModelAndParams]] = {
        "shock_in_a_split_term": fm.shock_term_model,
        "regime_law_reads_a_function": fm.law_reads_function_model,
        "eight_actions": fm.eight_actions_model,
        "couple_action_only_a_constraint_reads": lambda: fm.couple_model(effort=True),
    }
    for variant in (
        "constant_summand",
        "leisure_product",
        "negated",
        "integer_cast",
        "loop",
        "mapping_leaf",
        "age",
        "array_function",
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
        for variant in ("fixed_rate", "age_bonus", "runtime_points", "discrete_state")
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
    "collective_household",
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
    "off_grid_clip_state",
    "phased_law",
    "stochastic",
    "switching_cost",
    "taste_shocks_toy",
    "tiny",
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
    "taste_shocks_toy": ("taste_shocks_toy", ()),
    "two_targets": ("two_targets", ()),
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
                n_periods=4, shock_type="rouwenhorst"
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
        (
            {"rule": PCOnWeight(state="weight", increasing_favours="her")},
            "Pareto-weight state",
        ),
        ({"nodes": MonteCarlo(n=4, seed=0)}, "`nodes`"),
    ],
)
def test_a_composition_action_beyond_the_lowered_rules_is_refused(
    *, change: Mapping[str, MutualConsent | PCOnWeight | MonteCarlo], match: str
) -> None:
    """Mutual consent, a Pareto-weight state and sampled outside options are refused."""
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


def test_pareto_weights_that_read_a_state_are_refused() -> None:
    """Only constant Pareto weights are lowered: a weight over wealth is refused."""
    with _factored_regimes():
        model, params = fm.couple_model(weights={"her": fm.wealth_weight, "him": 0.5})
    with pytest.raises(UnsupportedModelError, match="Pareto weights that read"):
        model.solve(params=params, log_level="off")


# Bytes per device at which the mortality model's plans need loops over wealth.
def test_runtime_checks_validate_the_regime_transition_probabilities() -> None:
    """pylcm's runtime checks run under the factored solver as under `GridSearch`."""
    from lcm_examples import mortality  # noqa: PLC0415

    with _factored_regimes():
        model = mortality.get_model(n_periods=4)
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

    # keyword-only-exempt: primary-argument=self
    def nested(
        self: program.LazyGroupProgram,
        *,
        period: Period,
        age: ValueND,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        flat_params: FlatParamsView,
        **grids: ValueND,
    ) -> FloatND:
        lowered_nested.append(self.group is None and self.composition is None)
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


def _shared_shock(build: SolverBuildContext) -> SolverBuildContext:
    regimes = dict(build.user_regimes)
    for name in ("couple", "single_her"):
        regimes[name] = dataclasses.replace(regimes[name], shocks=("risk",))
    return dataclasses.replace(build, user_regimes=frozendict(regimes))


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
        (_shared_shock, "shares the shock group"),
        (_gated_destination, "edges are gated"),
    ],
    ids=["sharded_states", "action_partitions", "shared_shock", "gated_destination"],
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
        values = [sign * jnp.asarray(p(**point)) for sign, p in pieces]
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
        with ir_params.runtime(_random_params(flat=flat, seed=len(key[1]))):
            for _ in range(5):
                values = frozendict(
                    {
                        name: jnp.asarray(var.values)[rng.integers(var.size)]
                        for name, var in variables.items()
                    }
                )
                period = jnp.asarray(key[1][0], jnp.int32)
                split_terms = _terms(ir=ir_split, values=values, period=period)
                whole_terms = _terms(ir=ir_whole, values=values, period=period)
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
    {"switching_cost", "switching_cost_changed", "switching_cost_function"}
)


def _n_terms(ir: BellmanIR) -> int:
    return sum(f.kind == "term" for f in ir.factors)


def _terms(
    *, ir: BellmanIR, values: frozendict[VarName, ValueND], period: Period
) -> list[ValueND]:
    """Return the IR's term factors at `values`."""
    return [
        jnp.asarray(f.fn(values=values, period=period))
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

    # keyword-only-exempt: primary-argument=self
    def refuse_factored(
        self: admission._Admission,
        *,
        plan: BellmanPlan,
        schedules: tuple[Schedule, ...],
    ) -> BellmanPlan | None:
        if set(self.opts.disable_rules) != set(rules.ALL_RULES):
            return None
        return admit(self, plan=plan, schedules=schedules)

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

    # keyword-only-exempt: primary-argument=self
    def counted(
        self: program.LazyGroupProgram, *, flat_params: program.FlatParamsShapes
    ) -> None:
        if self.composes:
            lowered.append(self.periods)
        compile_group_program(self, flat_params=flat_params)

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
            if group.regime == "alive" and group.plan.ir.hooks is not None
            for workspace in group.plan.ir.hooks.chunk_workspace.values()
        )
    assert workspaces["sorting"] > workspaces["log"]


def test_lottery_contraction_in_the_examples_keeps_a_factored_regime() -> None:
    """The examples' lottery-contraction switch changes only `GridSearch` regimes."""
    from lcm_examples import with_lottery_contraction  # noqa: PLC0415

    regimes = {
        "last": Regime(
            functions={"utility": _constant_utility}, solver=FactoredGridSearch()
        )
    }
    contracted = with_lottery_contraction(regimes=regimes, lottery_contraction=True)
    assert type(contracted["last"].solver) is FactoredGridSearch


def _constant_utility() -> FloatND:
    return jnp.asarray(0.0)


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
    assert model.ages is not None, "the model has no age grid"
    regime_name = next(iter(start.values()))[0]
    n_agents = 6
    out = {}
    for name, grid in model.user_regimes[regime_name].states.items():
        assert isinstance(grid, Grid), f"state {name!r} has no grid to spread over"
        points = np.asarray(grid.to_jax())
        spread = np.linspace(0, len(points) - 1, n_agents).round().astype(int)
        out[name] = jnp.asarray(points[spread])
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
