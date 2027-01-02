"""Small models exercising the building blocks `FactoredGridSearch` lowers.

Each builder returns a fresh `(model, params)` pair, so a test can build the same model
once per solver. The models are deliberately small: two regimes (`alive`, `dead`) over
four periods, a wealth state and a consumption action, plus the building block the
model is about.
"""

import dataclasses
from collections.abc import Callable, Mapping
from typing import cast

import jax
import jax.numpy as jnp
from beartype import beartype

import lcm
from lcm import (
    AgeGrid,
    ConditionalAction,
    DiscreteGrid,
    GridBreakpoint,
    IrregSpacedGrid,
    JointTransition,
    LinSpacedGrid,
    Model,
    NormalMixtureIIDProcess,
    PiecewiseLinSpacedGrid,
    PiecewiseLogSpacedGrid,
    Regime,
    TauchenNormalMixtureAR1Process,
    Transition,
    categorical,
)
from lcm import shocks as lcm_shocks
from lcm.params import UserMappingLeaf, as_leaf
from lcm.regime import StateEntry
from lcm.solvers import GridSearch
from lcm.transition import ModelEdges, StochasticTransition
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    IntND,
    OffGrid,
    Period,
    ScalarInt,
    UserParams,
    UserParamsNode,
)


@categorical(ordered=False)
class RegimeId:
    alive: ScalarInt
    dead: ScalarInt


@categorical(ordered=True)
class Health:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class Occupation:
    office: ScalarInt
    field: ScalarInt
    home: ScalarInt


@categorical(ordered=False)
class CoupleRegimeId:
    couple: ScalarInt
    retired: ScalarInt


@categorical(ordered=False)
class GatedRegimeId:
    alive: ScalarInt
    retired: ScalarInt
    fallback: ScalarInt


@categorical(ordered=False)
class DivorceRegimeId:
    couple: ScalarInt
    retired: ScalarInt
    single_her: ScalarInt
    single_him: ScalarInt
    dead: ScalarInt


@categorical(ordered=False)
class FormationRegimeId:
    single_her: ScalarInt
    single_him: ScalarInt
    couple: ScalarInt
    apart_her: ScalarInt
    apart_him: ScalarInt
    retired: ScalarInt
    dead: ScalarInt


@categorical(ordered=True)
class Work:
    no: ScalarInt
    yes: ScalarInt


@categorical(ordered=True)
class HerShare:
    lowest: ScalarInt
    low: ScalarInt
    even: ScalarInt
    high: ScalarInt
    highest: ScalarInt


@categorical(ordered=True)
class Windfall:
    none: ScalarInt
    some: ScalarInt


AGES = AgeGrid(start=0, inclusive_stop=3, step="Y")
ALIVE_EDGES = {"alive": {"alive": (0, 1), "dead": (2,)}}
CONSUMPTION = LinSpacedGrid(start=0.5, stop=10.0, n_points=12)
PERIOD_EDGES = {
    "alive": {"alive": lcm.Periods(values=(0, 1)), "dead": lcm.Periods(values=(2,))}
}

type ModelAndParams = tuple[Model, UserParams]


@categorical(ordered=True)
class Children:
    none: ScalarInt
    one: ScalarInt
    two: ScalarInt


@categorical(ordered=False)
class Conceive:
    no: ScalarInt
    yes: ScalarInt


@categorical(ordered=False)
class Colour:
    red: ScalarInt
    green: ScalarInt
    blue: ScalarInt
    yellow: ScalarInt


UNREAD_ACTION_SCALE = 0.7


def unread_action_model() -> ModelAndParams:
    """Taste shocks over an action `colour` that only `favourite`'s law reads.

    In the last period the only target, `dead`, has no states, so nothing reads
    `colour`: the smoothed max over its four options is the value plus
    `scale * log(4)`. The utility reads the state `favourite`, not the action.
    """
    from lcm.taste_shocks import ExtremeValueTasteShocks  # noqa: PLC0415

    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8),
            "favourite": DiscreteGrid(category_class=Colour),
        },
        state_transitions={"wealth": _next_wealth, "favourite": _next_favourite},
        actions={
            "consumption": CONSUMPTION,
            "colour": DiscreteGrid(category_class=Colour),
        },
        functions={"utility": _utility_favourite},
        constraints={"affordable": _affordable},
        taste_shocks=ExtremeValueTasteShocks(),
    )
    return _model(alive=alive), _interest_params(
        alive={"taste_shocks": {"scale": UNREAD_ACTION_SCALE}}
    )


def _next_favourite(*, colour: DiscreteAction) -> DiscreteState:
    return colour


def _utility_favourite(
    *, consumption: ContinuousAction, favourite: DiscreteState
) -> FloatND:
    return jnp.log(consumption) + 0.1 * favourite


def piecewise_grid_model(kind: str) -> ModelAndParams:
    """Wealth on a piecewise linear (`"lin"`) or log (`"log"`) spaced grid."""
    grid_class = PiecewiseLinSpacedGrid if kind == "lin" else PiecewiseLogSpacedGrid
    grid = grid_class(
        start=1.0,
        stop=10.0,
        breakpoints=(GridBreakpoint(value=4.0),),
        points_per_segment=(5, 6),
    )
    return _model(alive=_alive(wealth=grid)), _interest_params()


def mixture_process_model(kind: str) -> ModelAndParams:
    """Income from a normal-mixture IID (`"iid"`) or AR(1) (`"ar1"`) process."""
    if kind == "iid":
        income = NormalMixtureIIDProcess(
            n_points=5, n_std=3.0, p1=0.9, mu1=0.0, sigma1=0.1, mu2=-0.5, sigma2=0.3
        )
    else:
        income = TauchenNormalMixtureAR1Process(
            n_points=5,
            rho=0.9,
            mu=0.0,
            n_std=3.0,
            p1=0.7,
            mu1=0.0,
            sigma1=0.2,
            mu2=0.1,
            sigma2=0.3,
        )
    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8),
            "income": income,
        },
        state_transitions={"wealth": _next_wealth_income},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility},
        constraints={"affordable": _affordable},
    )
    return _model(alive=alive), _interest_params()


def temporal_model(edges: str) -> ModelAndParams:
    """A time-varying wage, with the `alive -> dead` edges declared in one of four ways.

    `edges` is `"periods"`, `"period_range"`, `"age_range"` or `"by_period"`.
    """
    alive = Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8)},
        state_transitions={"wealth": _next_wealth_wage},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility, "wage_income": _wage_income},
        constraints={"affordable": _affordable},
    )
    if edges == "age_range":
        declared = {
            "alive": {
                "alive": lcm.AgeRange(start=0, exclusive_stop=2),
                "dead": lcm.AgeRange(start=2, exclusive_stop=3),
            }
        }
        return _model(alive=alive, edges=declared), _wage_params(label="ages")
    declared = {
        "periods": PERIOD_EDGES,
        "period_range": {
            "alive": {
                "alive": lcm.PeriodRange(start=0, exclusive_stop=2),
                "dead": lcm.PeriodRange(start=2, exclusive_stop=3),
            }
        },
        "by_period": {
            "alive": Transition(
                law=lcm.ByPeriod(cases={0: "alive", 1: "alive", 2: "dead"})
            )
        },
    }[edges]
    return _period_model(alive=alive, edges=declared), _wage_params(label="periods")


def function_model(law: str) -> ModelAndParams:
    """Decorated functions, pylcm's helper functions and decorated laws of motion.

    `law` picks the liquid-wealth law: `"resources"` or `"savings"`.
    """
    functions: dict[str, Callable[..., FloatND]] = {
        "utility": _utility,
        "tax": _tax,
        "floored": _floor,
        "cash_on_hand": lcm.cash_on_hand_with_subsidy,
        "resources": _resources,
        "income": _income,
    }
    if law == "resources":
        liquid_law = lcm.liquid_law_from_resources
    else:
        liquid_law = lcm.liquid_law_from_savings
        functions["savings"] = _savings
    alive = Regime(
        states={
            "liquid": LinSpacedGrid(start=1.0, stop=10.0, n_points=8),
            "health": DiscreteGrid(category_class=Health),
            "flag": DiscreteGrid(category_class=Health),
        },
        state_transitions={
            "liquid": liquid_law,
            "health": _next_health,
            "flag": _next_flag,
        },
        actions={"consumption": CONSUMPTION},
        functions=functions,
        constraints={"affordable": _affordable_resources},
    )
    params = {
        "discount_factor": 0.95,
        "alive": {
            "tax": {"rate": 0.2, "bracket": 5.0},
            "cash_on_hand": {"subsidy": 0.3},
            "next_liquid": {"return_liquid": 0.03},
            "next_health": {"effort_probs": jnp.array([[0.7, 0.3], [0.2, 0.8]])},
        },
    }
    return _model(alive=alive), params


def phased_model() -> ModelAndParams:
    """A law of motion that differs between the solve and the simulation."""
    law = lcm.Phased(solve=_next_wealth, simulate=_next_wealth_double)
    return _model(alive=_alive(law=law)), _interest_params()


def utility_model(utility: Callable[..., FloatND]) -> ModelAndParams:
    """The plain consumption-savings model with `utility` as the alive regime's utility.

    `utility` reads only `consumption`.
    """
    alive = dataclasses.replace(_alive(), functions={"utility": utility})
    return _model(alive=alive), _interest_params()


def indexed_term_model() -> ModelAndParams:
    """The plain model, with a utility term read out of an array.

    The utility is `log(c) + (c[..., None] * arange(3))[..., 0]`: a `squeeze` follows
    the slice that holds the second term, so that slice has one axis more than the sum.
    """
    return utility_model(_indexed_term_utility)


def _indexed_term_utility(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption) + (consumption[..., None] * jnp.arange(3))[..., 0]


def gated_edge_model() -> ModelAndParams:
    """A regime whose edge into `retired` is gated, with `fallback` as the alternative.

    The gate is open at every age, so `alive` lands in `retired` with probability one.
    """
    routes = {
        "only": lcm.MemberRoute(
            fallback=lcm.ProjectedRegimeValue(regime="fallback", projection={})
        )
    }
    alive = Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=4)},
        state_transitions={"wealth": _identity_wealth},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={"utility": _utility_working},
    )
    model = Model(
        regimes={
            "alive": alive,
            "retired": Regime(functions={"utility": _dead_utility}),
            "fallback": Regime(functions={"utility": _dead_utility}),
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=GatedRegimeId,
        initial_nodes={0: "alive"},
        edges={
            "alive": Transition(
                targets={"retired": 0, "fallback": 0},
                law=lcm.ByAge(
                    cases={0: {"retired": lcm.StochasticTransition(func=_certain)}}
                ),
                gates={
                    "retired": lcm.Gate(predicate=_open_at_every_age, routes=routes)
                },
            )
        },
    )
    return model, {"alive": {"koopmans_aggregator": {"discount_factor": 0.95}}}


def off_grid_model(mode: OffGrid) -> ModelAndParams:
    """A wealth grid that clips off-grid values (`"clip_lookup"` or `"clip_state"`)."""
    grid = LinSpacedGrid(start=1.0, stop=6.0, n_points=6, off_grid=mode)
    return _model(alive=_alive(wealth=grid)), _interest_params()


def runtime_points_model() -> ModelAndParams:
    """A wealth grid whose points come from the parameters, read by its own regime."""
    alive = _alive(wealth=lcm.IrregSpacedGrid(n_points=6))
    points = jnp.asarray([1.0, 1.5, 2.5, 3.5, 5.0, 7.0])
    return _model(alive=alive), _interest_params(alive={"wealth": {"points": points}})


def specialized_model(kind: str) -> ModelAndParams:
    """Wealth bounds and a bonus that change over time, by `"age"` or `"period"`."""
    if kind == "age":
        grid = lcm.AgeSpecializedGrid(build=_wealth_grid_at, signature=None)
        bonus = lcm.AgeSpecializedFunction(build=_bonus_at_age, signature=_identity)
    else:
        grid = lcm.PeriodSpecializedGrid(build=_wealth_grid_at, signature=None)
        bonus = lcm.PeriodSpecializedFunction(build=_bonus_at, signature=int)
    alive = Regime(
        states={"wealth": grid},
        state_transitions={"wealth": _next_wealth_bonus},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility, "bonus": bonus},
        constraints={"affordable": _affordable},
    )
    if kind == "age":
        return _model(alive=alive), {"discount_factor": 0.95}
    return _period_model(alive=alive, edges=PERIOD_EDGES), {"discount_factor": 0.95}


def switching_cost_model(through: str = "body") -> ModelAndParams:
    """An occupation chosen every period, at a cost when it differs from the last one.

    The penalty is a function of its own, `where(occupation != last_occupation, cost,
    0)`, over an action and a state on the same grid: the stay/switch split of the
    max reads a select fact from a whole function body. `through` moves part of it
    into another regime function:
    - `"body"` ⇒ the penalty compares the occupations itself;
    - `"changed"` ⇒ a function `changed` compares them, the penalty reads it;
    - `"cost_function"` ⇒ the cost comes from a function `cost` of the parameter.
    """
    functions, params = {
        "body": (
            {"switching_penalty": _switching_penalty},
            {"switching_penalty": {"switching_cost": 0.3}},
        ),
        "changed": (
            {"switching_penalty": _penalty_if_changed, "changed": _changed},
            {"switching_penalty": {"switching_cost": 0.3}},
        ),
        "cost_function": (
            {"switching_penalty": _penalty_of_cost, "cost": _cost},
            {"cost": {"switching_cost": 0.3}},
        ),
    }[through]
    occupations = DiscreteGrid(category_class=Occupation)
    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8),
            "last_occupation": occupations,
        },
        state_transitions={
            "wealth": _next_wealth_occupation,
            "last_occupation": _next_last_occupation,
        },
        actions={"consumption": CONSUMPTION, "occupation": occupations},
        functions={"utility": _utility_switching, **functions},
        constraints={"affordable": _affordable},
    )
    return _model(alive=alive), _interest_params(alive=params)


def two_target_model() -> ModelAndParams:
    """`precautionary_savings_health` on coarse grids: two targets, one expectation.

    Working life reaches working life and retirement over the same wealth and health
    reads, so the targets can be mixed before their shared expectation. The grids are
    small enough to solve every candidate plan.
    """
    from lcm_examples import precautionary_savings_health as psh  # noqa: PLC0415

    states = {
        "wealth": LinSpacedGrid(start=1, stop=100, n_points=12, off_grid="extrapolate"),
        "health": LinSpacedGrid(start=0, stop=1, n_points=6, off_grid="extrapolate"),
    }
    working_life = dataclasses.replace(
        psh.working_life,
        solver=GridSearch(),
        states=states,
        actions={
            "labor_supply": DiscreteGrid(category_class=psh.LaborSupply),
            "consumption": LinSpacedGrid(start=1, stop=100, n_points=12),
            "exercise": LinSpacedGrid(start=0, stop=1, n_points=5),
        },
    )
    retirement = dataclasses.replace(psh.retirement, solver=GridSearch(), states=states)
    retirement_age = 21
    ages = AgeGrid(start=18, inclusive_stop=retirement_age, step="Y")
    model = Model(
        edges={
            "working_life": Transition(
                targets={
                    "retirement": tuple(range(18, retirement_age)),
                    "working_life": tuple(range(18, retirement_age - 1)),
                },
                law=lcm.DeterministicTransition(func=psh.next_regime),
            )
        },
        regimes={"working_life": working_life, "retirement": retirement},
        ages=ages,
        regime_id_class=psh.RegimeId,
        initial_nodes={18: "working_life"},
    )
    return model, psh.get_params(retirement_age=retirement_age)


def _decoupled_divorce_params(*, married: Mapping[str, UserParamsNode]) -> UserParams:
    """Every regime's aggregator parameters: pylcm takes a slot from all or none."""
    interest = {"next_wealth": {"interest_rate": 0.03}}
    weight = {"koopmans_aggregator": {"weight": 0.95}}
    cost = {"utility_adjustment": {"divorce_cost": 0.1}}
    return {
        "couple": {
            **interest,
            **weight,
            "utility_her": married,
            "utility_him": married,
            "composition_action": {"destinations": {"her": cost, "him": cost}},
        },
        "single_her": {
            **interest,
            "koopmans_aggregator": AGGREGATORS["decoupled"][1],
        },
        "single_him": {**interest, **weight},
    }


def aggregator_model(variant: str) -> ModelAndParams:
    """The occupation choice with a Koopmans aggregator of the user's own.

    `variant` is a key of `AGGREGATORS`: the regime's `koopmans_aggregator` and the
    aggregator's parameters. The regime also has two functions an aggregator can read:
    `patience`, a weight by the last occupation, and `tier`, an integer code.
    """
    aggregator, params = AGGREGATORS[variant]
    model, _ = switching_cost_model()
    alive = model.user_regimes["alive"]
    alive = dataclasses.replace(
        alive,
        functions={**alive.functions, **AGGREGATOR_FUNCTIONS.get(variant, {})},
        koopmans_aggregator=aggregator,
    )
    fixed = variant == "fixed_param"
    given = {"koopmans_aggregator": params} if params else {}
    model = _model(alive=alive, fixed_params={"alive": given} if fixed else None)
    return model, {
        "alive": {
            "next_wealth": {"interest_rate": 0.03},
            "switching_penalty": {"switching_cost": 0.3},
            **({} if fixed else given),
        }
    }


def aggregator_shock_model(variant: str) -> ModelAndParams:
    """Current-period income shocks with an aggregator of `AGGREGATORS`."""
    aggregator, params = AGGREGATORS[variant]
    model, _ = shock_model("lognormal")
    group, _ = _shock_groups()["lognormal"]
    alive = dataclasses.replace(
        model.user_regimes["alive"], koopmans_aggregator=aggregator
    )
    return _model(alive=alive, shocks={"risk": group}), {
        "alive": {"koopmans_aggregator": params}
    }


def aggregator_taste_shock_model(variant: str) -> ModelAndParams:
    """The taste-shock toy with an aggregator of `AGGREGATORS` and a second choice.

    The colour only shifts utility, so the smoothed maximum over it is separate from
    the one over work.
    """
    from tests.test_models import taste_shocks_toy as toy  # noqa: PLC0415

    aggregator, aggregator_params = AGGREGATORS[variant]
    model = Model(
        edges={"alive": {"done": 40}},
        regimes={
            "alive": dataclasses.replace(
                toy.alive,
                action_order=(*toy.alive.action_order, "colour"),
                actions={
                    **toy.alive.actions,
                    "colour": DiscreteGrid(category_class=Colour),
                },
                functions={"utility": _utility_work_colour},
                koopmans_aggregator=aggregator,
            ),
            "done": toy.done,
        },
        ages=AgeGrid(start=40, inclusive_stop=41, step="Y"),
        regime_id_class=toy.ToyRegimeId,
        initial_nodes={40: "alive"},
    )
    return model, {
        "alive": {
            "taste_shocks": {"scale": 0.5},
            "utility": {"kappa": toy.KAPPA},
            "next_wealth": {"wage": toy.WAGE},
            "koopmans_aggregator": aggregator_params,
        }
    }


def aggregator_couple_model(variant: str) -> ModelAndParams:
    """The couple, whose members share an aggregator of `AGGREGATORS`."""
    aggregator, aggregator_params = AGGREGATORS[variant]
    return couple_with(aggregator=aggregator), {
        "couple": {
            "next_wealth": {"interest_rate": 0.03},
            "koopmans_aggregator": aggregator_params,
        }
    }


def couple_with(
    *,
    aggregator: Callable[..., FloatND]
    | lcm.Phased
    | lcm.Decoupled
    | Mapping[str, Callable[..., FloatND]],
) -> Model:
    """The couple's model with the couple's Koopmans aggregator declared."""
    model, _ = couple_model(weights={"her": 0.6, "him": 0.4})
    regimes = dict(model.user_regimes)
    regimes["couple"] = dataclasses.replace(
        regimes["couple"], koopmans_aggregator=aggregator
    )
    return Model(
        regimes=regimes,
        ages=AGES,
        regime_id_class=CoupleRegimeId,
        initial_nodes={AGES.exact_values[0]: "couple"},
        edges={"couple": {"couple": (0, 1), "retired": (2,)}},
    )


def aggregator_certainty_equivalent_model(variant: str) -> ModelAndParams:
    """An entropic certainty equivalent with an aggregator of `AGGREGATORS`."""
    from lcm_examples import epstein_zin  # noqa: PLC0415

    aggregator, aggregator_params = AGGREGATORS[variant]
    model, params = certainty_equivalent_model("entropic")
    regimes = dict(model.user_regimes)
    regimes["alive"] = dataclasses.replace(
        regimes["alive"], koopmans_aggregator=aggregator
    )
    model = Model(
        regimes=regimes,
        ages=AgeGrid(start=25, inclusive_stop=28, step="Y"),
        regime_id_class=epstein_zin.EZRegimeId,
        initial_nodes={25: "alive"},
        edges={
            "alive": Transition(
                targets={"alive": (25, 26), "dead": (25, 26, 27)},
                law=StochasticTransition(func=epstein_zin.next_regime),
            )
        },
    )
    alive = cast("Mapping[str, UserParamsNode]", params["alive"])
    return model, {
        **params,
        "alive": {**alive, "koopmans_aggregator": aggregator_params},
    }


def couple_model(
    *,
    weights: Mapping[str, float | Callable[..., FloatND]] | None = None,
    effort: bool = False,
) -> ModelAndParams:
    """Two members, her and him, who choose consumption and work together.

    Each member has an own utility; they maximize the Pareto-weighted sum of their
    action values and each member's value is the own one at that common choice. The
    income process puts the member values through an expectation, and the retired
    regime, with the same members, is the terminal continuation. With `effort`, the
    couple also chooses an effort that only a constraint reads.
    """
    objective = None if weights is None else lcm.ParetoObjective(weights=weights)
    couple = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8),
            "income": lcm.RouwenhorstAR1Process(n_points=3, rho=0.8, sigma=0.2, mu=0.0),
        },
        state_transitions={"wealth": _next_wealth_couple},
        actions={
            "consumption": CONSUMPTION,
            "work": DiscreteGrid(category_class=Work),
        },
        functions={
            "utility": lcm.CollectiveUtility(
                utilities={"her": _utility_her, "him": _utility_him},
                tie_order=("her", "him"),
                objective=objective,
            )
        },
        constraints={"affordable": _affordable},
    )
    if effort:
        couple = dataclasses.replace(
            couple,
            action_order=(*couple.action_order, "effort"),
            constraint_order=(*couple.constraint_order, "capped"),
            actions={**couple.actions, "effort": DiscreteGrid(category_class=Work)},
            constraints={**couple.constraints, "capped": _capped_by_effort},
        )
    retired = Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8)},
        functions={
            "utility": lcm.CollectiveUtility(
                utilities={"her": _bequest_her, "him": _bequest_him},
                tie_order=("her", "him"),
            )
        },
    )
    model = Model(
        regimes={"couple": couple, "retired": retired},
        ages=AGES,
        regime_id_class=CoupleRegimeId,
        initial_nodes={AGES.exact_values[0]: "couple"},
        edges={"couple": {"couple": (0, 1), "retired": (2,)}},
    )
    return model, {
        "discount_factor": 0.95,
        "couple": {"next_wealth": {"interest_rate": 0.03}},
    }


def couple_weight_parameter_model() -> ModelAndParams:
    """The couple with a Pareto weight that is a parameter."""
    model, params = couple_model(weights={"her": _weight_her, "him": _weight_him})
    couple = cast("Mapping[str, UserParamsNode]", params["couple"])
    return model, {
        **params,
        "couple": {**couple, "pareto_objective": {"pareto_weight": 0.35}},
    }


def joint_transition_couple_model() -> ModelAndParams:
    """The couple's wealth law as a windfall lottery whose odds depend on their work."""
    model, _ = couple_model(weights={"her": 0.6, "him": 0.4})
    regimes = dict(model.user_regimes)
    regimes["couple"] = dataclasses.replace(
        regimes["couple"],
        state_transitions={"wealth": {"retired": _next_wealth_couple}},
        joint_transitions={
            "couple": {
                "windfall": JointTransition(
                    support_size=2,
                    support={"gift": jnp.asarray([0.0, 1.5])},
                    probabilities=_windfall_probabilities,
                    outputs={"wealth": _next_wealth_couple_windfall},
                )
            }
        },
    )
    model = Model(
        regimes=regimes,
        ages=AGES,
        regime_id_class=CoupleRegimeId,
        initial_nodes={AGES.exact_values[0]: "couple"},
        edges={"couple": {"couple": (0, 1), "retired": (2,)}},
    )
    interest = {"next_wealth": {"interest_rate": 0.03}}
    return model, {
        "couple": {
            "koopmans_aggregator": {"discount_factor": 0.95},
            "retired": interest,
            "couple": interest,
        }
    }


def divorce_model(rule: str) -> ModelAndParams:
    """A couple that may divorce into two singles, under one composition rule.

    `rule` is `"actions_stay"` or `"actions_leave"` (`PCOnActions` with that `tie`), or
    `"weight_stay"` or `"weight_leave"` (`PCOnWeight` without a state). Each partner
    lands single at 0.4 of the couple's wealth, minus a divorce cost: the poorest
    couple's outside options have no affordable consumption, so there a partner's
    outside option is undefined.
    """
    return _divorce_model(rule=rule, single_her="plain", divorce_cost=0.1)


def divorce_variant_model(variant: str) -> ModelAndParams:
    """The `"actions_stay"` divorce model, varied in her destination or in the cost.

    `variant` is one of:
    - `"fixed_rate"` ⇒ her single regime's interest rate is a fixed parameter of
      0.10, while the couple's and his are runtime parameters of 0.03 under the same
      name
    - `"age_bonus"` ⇒ her single utility adds an age-specialized bonus, so her problem
      differs between the couple's periods while the couple's own functions do not
    - `"decoupled"` ⇒ her single regime chooses with one aggregator and stores another
    - `"free_divorce"` ⇒ divorce costs nothing, so in some cells a member's
      participation decides between the couple's actions
    - `"runtime_points"` ⇒ the couple's wealth grid takes its points from the
      parameters
    - `"discrete_state"` ⇒ the couple carries a discrete health state, which the
      projection onto her and his wealth reads
    """
    if variant == "free_divorce":
        return _divorce_model(rule="actions_stay", single_her="plain", divorce_cost=0.0)
    if variant in ("runtime_points", "discrete_state"):
        return _divorce_model(
            rule="actions_stay", single_her="plain", divorce_cost=0.1, couple=variant
        )
    return _divorce_model(rule="actions_stay", single_her=variant, divorce_cost=0.1)


def _divorce_model(
    *, rule: str, single_her: str, divorce_cost: float, couple: str = "plain"
) -> ModelAndParams:
    declared = {
        "actions_stay": lcm.PCOnActions(tie="stay"),
        "actions_leave": lcm.PCOnActions(tie="leave"),
        "weight_stay": lcm.PCOnWeight(tie="stay"),
        "weight_leave": lcm.PCOnWeight(tie="leave"),
    }[rule]
    couple_states: dict[str, StateEntry] = {
        "wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8),
        "income": lcm.RouwenhorstAR1Process(n_points=3, rho=0.8, sigma=0.2, mu=0.0),
    }
    couple_laws: dict[str, Callable[..., ContinuousState | DiscreteState]] = {
        "wealth": _next_wealth_couple
    }
    projection: Callable[..., ContinuousState] = _share_of_wealth
    if couple == "runtime_points":
        couple_states["wealth"] = IrregSpacedGrid(n_points=8)
    if couple == "discrete_state":
        couple_states["health"] = DiscreteGrid(category_class=Health)
        couple_laws["health"] = _same_health
        projection = _share_of_wealth_by_health
    couple_regime = Regime(
        states=couple_states,
        state_transitions=couple_laws,
        actions={
            "consumption": CONSUMPTION,
            "work": DiscreteGrid(category_class=Work),
        },
        constraints={"affordable": _affordable},
        functions={
            "utility": lcm.CollectiveUtility(
                utilities={"her": _married_her, "him": _married_him},
                tie_order=("her", "him"),
                objective=lcm.ParetoObjective(weights={"her": 0.6, "him": 0.4}),
            )
        },
        composition_action=lcm.CompositionAction(
            destinations={
                member: lcm.Destination(
                    regime=f"single_{member}",
                    projection={"wealth": projection},
                    utility_adjustment=_divorce_cost,
                )
                for member in ("her", "him")
            },
            rule=declared,
        ),
    )
    singles = {
        f"single_{member}": Regime(
            states={"wealth": LinSpacedGrid(start=0.4, stop=10.0, n_points=8)},
            state_transitions={"wealth": _next_wealth},
            actions={"consumption": CONSUMPTION},
            functions={"utility": utility},
            constraints={"affordable": _affordable},
        )
        for member, utility in (("her", _single_her), ("him", _single_him))
    }
    if single_her == "age_bonus":
        singles["single_her"] = dataclasses.replace(
            singles["single_her"],
            functions={
                "utility": _single_her_with_bonus,
                "bonus": lcm.AgeSpecializedFunction(
                    build=_bonus_at_age, signature=_identity
                ),
            },
        )
    if single_her == "decoupled":
        singles["single_her"] = dataclasses.replace(
            singles["single_her"], koopmans_aggregator=AGGREGATORS["decoupled"][0]
        )
        singles["single_him"] = dataclasses.replace(
            singles["single_him"], koopmans_aggregator=weighted
        )
        couple_regime = dataclasses.replace(couple_regime, koopmans_aggregator=weighted)
    model = Model(
        regimes={
            "couple": couple_regime,
            "retired": Regime(
                states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8)},
                functions={
                    "utility": lcm.CollectiveUtility(
                        utilities={"her": _bequest_her, "him": _bequest_him},
                        tie_order=("her", "him"),
                    )
                },
            ),
            **singles,
            "dead": _dead(),
        },
        ages=AGES,
        regime_id_class=DivorceRegimeId,
        initial_nodes={AGES.exact_values[0]: "couple"},
        edges={
            "couple": {"couple": (0, 1), "retired": (2,)},
            "single_her": {"single_her": (0, 1), "dead": (2,)},
            "single_him": {"single_him": (0, 1), "dead": (2,)},
        },
        fixed_params=(
            {"single_her": {"next_wealth": {"interest_rate": 0.10}}}
            if single_her == "fixed_rate"
            else {}
        ),
    )
    married = {"premium": -0.4}
    if single_her == "decoupled":
        return model, _decoupled_divorce_params(married=married)
    return model, {
        "discount_factor": 0.95,
        "couple": {
            "next_wealth": {"interest_rate": 0.03},
            **(
                {"wealth": {"points": jnp.linspace(1.0, 10.0, 8)}}
                if couple == "runtime_points"
                else {}
            ),
            "utility_her": married,
            "utility_him": married,
            "composition_action": {
                "destinations": {
                    member: {"utility_adjustment": {"divorce_cost": divorce_cost}}
                    for member in ("her", "him")
                }
            },
        },
        **(
            {}
            if single_her == "fixed_rate"
            else {"single_her": {"next_wealth": {"interest_rate": 0.03}}}
        ),
        "single_him": {"next_wealth": {"interest_rate": 0.03}},
    }


def observed_divorce_model(variant: str) -> ModelAndParams:
    """The divorce model whose couple observes shocks that the singles draw.

    `mood` scales the marginal utility of a single's consumption and `luck` adds to
    it. `variant` is one of:
    - `"one"` ⇒ she draws `mood`
    - `"both"` ⇒ she and he draw `mood`, one draw for both
    - `"two"` ⇒ she draws `mood` and he draws `luck`, both observed
    - `"weight"` ⇒ as `"two"`, compared at the optimum (`PCOnWeight`)
    - `"hidden"` ⇒ she draws both and the couple observes `mood` only
    - `"own"` ⇒ she draws `mood`, and the couple draws `luck` itself
    - `"shared"` ⇒ she draws `luck`, which the couple draws and reads, and he draws
      `mood`, which the couple draws and nothing in it reads
    """
    rule = "weight_stay" if variant == "weight" else "actions_stay"
    base, params = divorce_model(rule)
    regimes = dict(base.user_regimes)
    her = {"hidden": ("mood", "luck"), "shared": ("luck",)}.get(variant, ("mood",))
    him = {
        "both": ("mood",),
        "shared": ("mood",),
        "two": ("luck",),
        "weight": ("luck",),
    }.get(variant, ())
    for name, groups in (("single_her", her), ("single_him", him)):
        regimes[name] = dataclasses.replace(
            regimes[name], shocks=groups, functions={"utility": _MOODY[groups]}
        )
    couple = regimes["couple"]
    action = couple.composition_action
    assert action is not None
    observes = {"two": ("mood", "luck"), "weight": ("mood", "luck"), "shared": ()}.get(
        variant, ("mood",)
    )
    couple = dataclasses.replace(
        couple, composition_action=dataclasses.replace(action, observes=observes)
    )
    if variant in ("own", "shared"):
        couple = dataclasses.replace(
            couple,
            shocks=("luck",) if variant == "own" else ("mood", "luck"),
            functions={
                "utility": lcm.CollectiveUtility(
                    utilities={"her": _married_her_lucky, "him": _married_him},
                    tie_order=("her", "him"),
                    objective=lcm.ParetoObjective(weights={"her": 0.6, "him": 0.4}),
                )
            },
        )
    model = Model(
        regimes=regimes | {"couple": couple},
        ages=AGES,
        regime_id_class=DivorceRegimeId,
        initial_nodes={AGES.exact_values[0]: "couple"},
        edges={
            "couple": {"couple": (0, 1), "retired": (2,)},
            "single_her": {"single_her": (0, 1), "dead": (2,)},
            "single_him": {"single_him": (0, 1), "dead": (2,)},
        },
        shocks={
            name: group
            for name, group in _mood_and_luck().items()
            if name in {*her, *him, *couple.shocks}
        },
    )
    return model, params


def observed_formation_model(variant: str) -> ModelAndParams:
    """A formation by consent that observes shocks of the couple and the counterparty.

    She observes `mood`, which the couple draws, and `luck`, which the man she meets
    draws. Where the couple may divorce, its rule reads its own `mood`. `variant` is
    one of:
    - `"plain"` ⇒ the couple cannot divorce
    - `"divorce"` ⇒ the couple may divorce, and a divorced woman draws no shock
    - `"shared"` ⇒ the couple observes `mood`, which a divorced woman draws too
    - `"utility_reads"`, `"helper_reads"` ⇒ as `"shared"`, but the couple does not
      declare that it observes `mood`: her utility reads it, or only the option to
      divorce does, through a function
    - `"all_draw"` ⇒ as `"shared"`, and she draws `mood` while single too
    - `"couple_lacks"` ⇒ as `"all_draw"`, but the couple does not draw `mood`
    """
    wealth = LinSpacedGrid(start=1.0, stop=10.0, n_points=8)
    shared = variant not in ("plain", "divorce")
    helper = variant == "helper_reads"
    lacks = variant == "couple_lacks"

    def single(
        *,
        groups: tuple[str, ...] = (),
        composition_action: lcm.CompositionAction | None = None,
    ) -> Regime:
        return Regime(
            states={"wealth": wealth},
            state_transitions={"wealth": _next_wealth},
            actions={"consumption": CONSUMPTION},
            functions={"utility": _MOODY[groups]},
            constraints={"affordable": _affordable},
            shocks=groups,
            composition_action=composition_action,
        )

    formation = lcm.CompositionAction(
        destinations={
            "self": lcm.Destination(
                regime="couple", role="her", projection={"wealth": _identity_wealth}
            )
        },
        rule=lcm.Consent(
            counterparty=lcm.Counterparty(
                regime="single_him", role="him", projection={"wealth": _identity_wealth}
            )
        ),
        observes=("mood", "luck"),
    )
    divorce = lcm.CompositionAction(
        destinations={
            member: lcm.Destination(
                regime=f"apart_{member}",
                projection={"wealth": _identity_wealth},
                utility_adjustment=None if helper or lacks else _divorce_cost_by_mood,
            )
            for member in ("her", "him")
        },
        rule=lcm.PCOnActions(),
        available=(
            None if lacks else _open_if_cheerful if helper else _open_in_a_good_mood
        ),
        observes=("mood",) if variant in ("shared", "all_draw", "couple_lacks") else (),
    )
    singles = ("single_her", "single_him", "apart_her", "apart_him")
    model = Model(
        regimes={
            "single_her": single(
                groups=("mood",) if variant in ("all_draw", "couple_lacks") else (),
                composition_action=formation,
            ),
            "single_him": single(groups=("luck",)),
            "couple": Regime(
                states={"wealth": wealth},
                state_transitions={"wealth": _next_wealth},
                actions={"consumption": CONSUMPTION},
                constraints={"affordable": _affordable},
                functions={
                    "utility": lcm.CollectiveUtility(
                        utilities={
                            "her": _calm
                            if helper or lacks
                            else _content
                            if shared
                            else _moody,
                            "him": _married_him_alone,
                        },
                        tie_order=("her", "him"),
                    ),
                    **({"cheerful": _cheerful} if helper else {}),
                },
                shocks=() if lacks else ("mood",),
                composition_action=None if variant == "plain" else divorce,
            ),
            "apart_her": single(groups=("mood",) if shared else ()),
            "apart_him": single(),
            "retired": Regime(
                states={"wealth": wealth},
                functions={
                    "utility": lcm.CollectiveUtility(
                        utilities={"her": _bequest_her, "him": _bequest_him},
                        tie_order=("her", "him"),
                    )
                },
            ),
            "dead": _dead(),
        },
        ages=AGES,
        regime_id_class=FormationRegimeId,
        initial_nodes={AGES.exact_values[0]: ("single_her", "single_him")},
        edges={
            **{name: {name: (0, 1), "dead": (2,)} for name in singles},
            "couple": {"couple": (0, 1), "retired": (2,)},
        },
        shocks=_mood_and_luck(),
    )
    return model, {
        "discount_factor": 0.95,
        **{
            name: {"next_wealth": {"interest_rate": 0.03}}
            for name in ("couple", *singles[: 2 if variant == "plain" else 4])
        },
    }


def weight_state_model(*, variant: str, moves: bool = True) -> ModelAndParams:
    """A couple whose Pareto weight is a state, `her_share`, and may move.

    The couple splits its consumption, so the weight decides who consumes. Before a
    member leaves, the weight moves toward that member (`PCOnWeight` with a state).
    `variant` is one of:
    - `"stay"`, `"leave"` ⇒ the rule's `tie`
    - `"his_share"` ⇒ increasing nodes favour him
    - `"no_rule"` ⇒ the members cannot separate; the weights are `"weight_params"`'s
    - `"on_actions"` ⇒ `PCOnActions`: the weight is a state, which never moves
    - `"available"` ⇒ where they may separate, and her cost of it, read the weight
    - `"weight_params"` ⇒ the weights read wealth and a parameter besides
    - `"own_shock"` ⇒ the couple draws `luck`, which her utility reads
    - `"observed"` ⇒ the couple observes a shock that she draws when single

    Without `moves`, the members separate where the weight would move.
    """
    base, base_params = divorce_model("weight_stay")
    regimes = dict(base.user_regimes)
    couple = regimes["couple"]
    action = couple.composition_action
    assert action is not None
    luck = variant == "own_shock"
    rule = lcm.PCOnWeight(
        state="her_share",
        increasing_favours="him" if variant == "his_share" else "her",
        tie="leave" if variant == "leave" else "stay",
    )
    if not moves:
        rule = lcm.PCOnWeight(tie=rule.tie)
    her, him = (
        (_rest_by_node, _share_by_node)
        if variant == "his_share"
        else (_share_by_node_and_wealth, _rest_by_node)
        if variant in ("weight_params", "no_rule")
        else (_share_by_node, _rest_by_node)
    )
    if variant == "available":
        action = dataclasses.replace(
            action,
            available=_open_to_the_unequal,
            destinations={
                **action.destinations,
                "her": dataclasses.replace(
                    action.destinations["her"], utility_adjustment=_cost_by_share
                ),
            },
        )
    action = dataclasses.replace(
        action,
        rule=lcm.PCOnActions() if variant == "on_actions" else rule,
        observes=("mood",) if variant == "observed" else (),
    )
    regimes["couple"] = dataclasses.replace(
        couple,
        states={**couple.states, "her_share": DiscreteGrid(category_class=HerShare)},
        state_order=(*couple.state_order, "her_share"),
        state_transitions={
            **couple.state_transitions,
            "her_share": lcm.fixed_transition("her_share"),
        },
        actions={
            **couple.actions,
            "split": LinSpacedGrid(start=0.2, stop=0.8, n_points=5),
        },
        action_order=(*couple.action_order, "split"),
        functions={
            "utility": lcm.CollectiveUtility(
                utilities={
                    "her": _her_part_lucky if luck else _her_part,
                    "him": _his_part,
                },
                tie_order=("her", "him"),
                objective=lcm.ParetoObjective(weights={"her": her, "him": him}),
            )
        },
        shocks=("luck",) if luck else (),
        composition_action=None if variant == "no_rule" else action,
    )
    if variant == "observed":
        regimes["single_her"] = dataclasses.replace(
            regimes["single_her"], shocks=("mood",), functions={"utility": _moody}
        )
    groups = {"own_shock": ("luck",), "observed": ("mood",)}.get(variant, ())
    model = Model(
        regimes=regimes,
        ages=AGES,
        regime_id_class=DivorceRegimeId,
        initial_nodes={AGES.exact_values[0]: "couple"},
        edges={
            "couple": {"couple": (0, 1), "retired": (2,)},
            "single_her": {"single_her": (0, 1), "dead": (2,)},
            "single_him": {"single_him": (0, 1), "dead": (2,)},
        },
        shocks={k: group for k, group in _mood_and_luck().items() if k in groups},
    )
    interest = {"next_wealth": {"interest_rate": 0.03}}
    cost = {"utility_adjustment": {"divorce_cost": 0.1}}
    premium = {"premium": -0.5}
    costs = {"him": cost} if variant == "available" else {"her": cost, "him": cost}
    return model, {
        "discount_factor": base_params["discount_factor"],
        "couple": {
            **interest,
            "utility_her": premium,
            "utility_him": premium,
            **(
                {"pareto_objective": {"tilt": 0.05}}
                if variant in ("weight_params", "no_rule")
                else {}
            ),
            **(
                {}
                if variant == "no_rule"
                else {"composition_action": {"destinations": costs}}
            ),
        },
        **(
            {}
            if variant == "no_rule"
            else {"single_her": interest, "single_him": interest}
        ),
    }


def weight_state_formation_model(*, variant: str, moves: bool = True) -> ModelAndParams:
    """A formation by consent of a couple whose Pareto weight is a state.

    Her wealth sets the node the couple starts from; before the two would not stay
    together, the weight moves. She observes `mood` and `luck`, as in
    `observed_formation_model`. `variant` is `"shared"` or `"all_draw"`. Without
    `moves`, the couple cannot stay together where the weight would move.
    """
    base, params = observed_formation_model(variant)
    regimes = dict(base.user_regimes)
    couple, single = regimes["couple"], regimes["single_her"]
    divorce, formation = couple.composition_action, single.composition_action
    assert divorce is not None
    assert formation is not None
    destination = formation.destinations["self"]
    regimes["couple"] = dataclasses.replace(
        couple,
        states={**couple.states, "her_share": DiscreteGrid(category_class=HerShare)},
        state_order=(*couple.state_order, "her_share"),
        state_transitions={
            **couple.state_transitions,
            "her_share": lcm.fixed_transition("her_share"),
        },
        actions={
            **couple.actions,
            "split": LinSpacedGrid(start=0.2, stop=0.8, n_points=5),
        },
        action_order=(*couple.action_order, "split"),
        functions={
            "utility": lcm.CollectiveUtility(
                utilities={"her": _her_moody_part, "him": _his_part_alone},
                tie_order=("her", "him"),
                objective=lcm.ParetoObjective(
                    weights={"her": _share_by_node, "him": _rest_by_node}
                ),
            )
        },
        composition_action=dataclasses.replace(
            divorce,
            rule=lcm.PCOnWeight(state="her_share", increasing_favours="her")
            if moves
            else lcm.PCOnWeight(),
        ),
    )
    regimes["single_her"] = dataclasses.replace(
        single,
        composition_action=dataclasses.replace(
            formation,
            destinations={
                "self": dataclasses.replace(
                    destination,
                    projection={
                        "wealth": _identity_wealth,
                        "her_share": _first_share,
                    },
                )
            },
        ),
    )
    singles = ("single_her", "single_him", "apart_her", "apart_him")
    model = Model(
        regimes=regimes,
        ages=AGES,
        regime_id_class=FormationRegimeId,
        initial_nodes={AGES.exact_values[0]: ("single_her", "single_him")},
        edges={
            **{name: {name: (0, 1), "dead": (2,)} for name in singles},
            "couple": {"couple": (0, 1), "retired": (2,)},
        },
        shocks=_mood_and_luck(),
    )
    return model, params


def utility_variant_model(variant: str) -> ModelAndParams:
    """`alive` with a work choice, and a utility that tests one fact of the split.

    `variant` picks the utility:
    - `"constant_summand"` ⇒ a parameter added to it, a summand on no grid axis
    - `"leisure_product"` ⇒ `leisure * (1 - work)`, a constant times a sum
    - `"negated"` ⇒ a Boolean `~(work == 1)`, a new value, not its operand
    - `"integer_cast"` ⇒ wealth cast to an integer, no identity
    - `"loop"` ⇒ a `fori_loop` swapping two values, its body run more than once
    - `"mapping_leaf"` ⇒ a `MappingLeaf` parameter read inside a split term
    - `"age"` ⇒ the age, an integer on whole-year ages
    - `"array_function"` ⇒ a regime function returning an array, indexed by work
    - `"tuple_function"` ⇒ a regime function returning two arrays
    - `"one_entry_tuple"` ⇒ a regime function returning a tuple of one array, a sum
    - `"mapping_function"` ⇒ a regime function returning a mapping of two arrays
    - `"one_entry_mapping"` ⇒ a regime function returning a mapping of one array
    - `"weight_named"` ⇒ a function whose name starts with `weight_`
    """
    utility, params, functions = _UTILITY_VARIANTS[variant]
    alive = _alive().replace(
        actions={"consumption": CONSUMPTION, "work": DiscreteGrid(category_class=Work)},
        functions={"utility": utility, **functions},
    )
    return _model(alive=alive), _interest_params(alive=params)


def fixed_params_model(variant: str) -> ModelAndParams:
    """Fixed params, which pylcm binds into the functions at `Model(...)`.

    `variant` is `"discount_factor"`, `"interest_rate"`, `"grid_points"` or
    `"taste_shock_scale"`.
    """
    if variant == "taste_shock_scale":
        from tests.test_models import taste_shocks_toy as toy  # noqa: PLC0415

        params = toy.get_params(scale=0.5)
        alive_params = dict(cast("Mapping[str, UserParamsNode]", params["alive"]))
        fixed_scale = {"alive": {"taste_shocks": alive_params.pop("taste_shocks")}}
        model = Model(
            edges={"alive": {"done": 40}},
            regimes={"alive": toy.alive, "done": toy.done},
            ages=AgeGrid(start=40, inclusive_stop=41, step="Y"),
            regime_id_class=toy.ToyRegimeId,
            initial_nodes={40: "alive"},
            fixed_params=fixed_scale,
        )
        return model, {**params, "alive": alive_params}
    if variant == "grid_points":
        alive = _alive(wealth=IrregSpacedGrid(n_points=6))
        fixed: UserParams = {
            "alive": {"wealth": {"points": jnp.asarray([1.0, 1.5, 2.5, 3.5, 5.0, 7.0])}}
        }
        return _model(alive=alive, fixed_params=fixed), _interest_params()
    params = dict(_interest_params())
    if variant == "discount_factor":
        fixed = {"discount_factor": params.pop("discount_factor")}
    else:
        fixed = {"alive": params.pop("alive")}
    return _model(alive=_alive(), fixed_params=fixed), params


def eight_actions_model() -> ModelAndParams:
    """Consumption and eight binary choices, each with its own cost.

    Above five actions the planner offers greedy elimination orders instead of every
    permutation, which would take factorially long to plan.
    """
    alive = _alive().replace(
        actions={
            "consumption": CONSUMPTION,
            **{f"a{i}": DiscreteGrid(category_class=Work) for i in range(8)},
        },
        functions={"utility": _u_eight_actions},
    )
    return _model(alive=alive), _interest_params()


def taste_shocks_six_actions_model() -> ModelAndParams:
    """Taste shocks over four binary choices, with two continuous actions.

    The best value of each continuous action depends on the binary choices, so the
    smoothed max over the choices and the max over the continuous actions do not
    commute. Six actions are more than the planner tries every order of.
    """
    from lcm.taste_shocks import ExtremeValueTasteShocks  # noqa: PLC0415

    effort = LinSpacedGrid(start=0.0, stop=2.0, n_points=3)
    alive = Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=4)},
        state_transitions={"wealth": _next_wealth_effort},
        actions={
            **{f"d{i}": DiscreteGrid(category_class=Work) for i in range(1, 5)},
            "c1": effort,
            "c2": effort,
        },
        functions={"utility": _u_six_actions},
        taste_shocks=ExtremeValueTasteShocks(),
    )
    return _model(alive=alive), {
        "discount_factor": 0.95,
        "alive": {"taste_shocks": {"scale": 1.0}},
    }


def conditional_action_model(variant: str) -> ModelAndParams:
    """Hours that are chosen only when working and pay a wage whatever `work` is.

    Without the pin that `ConditionalAction` declares, an agent who does not work
    would take the longest hours at no cost. `variant` is one of:
    - `"plain"` ⇒ zero hours when not working
    - `"interior"` ⇒ one hour when not working, a node inside a piecewise grid
    - `"two_conditions"` ⇒ hours also need one of two shifts, whose grid lists values
    - `"two_actions"` ⇒ an effort is conditional on working as well
    - `"unread"` ⇒ as `"plain"`, with a conditional action that nothing else reads
    - `"taste_shocks"` ⇒ taste shocks on `work`
    - `"current_shocks"` ⇒ a current-period shock to wealth
    - `"decoupled"` ⇒ one aggregator chooses and another is stored
    """
    actions: dict[str, DiscreteGrid | lcm.grids.ContinuousGrid] = {
        "work": DiscreteGrid(category_class=Work),
        "hours": _hours_when_working(),
        "consumption": CONSUMPTION,
    }
    alive = dataclasses.replace(
        _alive(law=_next_wealth_hours),
        functions={"utility": _utility_hours},
        actions=actions,
        action_order=tuple(actions),
    )
    params = _interest_params()
    shocks = None
    if variant == "interior":
        actions["hours"] = ConditionalAction(
            grid=PiecewiseLinSpacedGrid(
                start=0.0,
                stop=3.0,
                breakpoints=(GridBreakpoint(value=1.0, owner="left"),),
                points_per_segment=(3, 3),
            ),
            active_when={"work": Work.yes},
            inactive_value=1.0,
        )
    if variant == "two_conditions":
        actions["shift"] = DiscreteGrid(values=jnp.array([0, 8, 12]))
        actions["hours"] = ConditionalAction(
            grid=LinSpacedGrid(start=0.0, stop=3.0, n_points=4),
            active_when={"work": Work.yes, "shift": (8, 12)},
            inactive_value=0.0,
        )
        alive = dataclasses.replace(alive, functions={"utility": _utility_shift})
    if variant == "two_actions":
        actions["effort"] = _hours_when_working()
        alive = dataclasses.replace(alive, functions={"utility": _utility_hours_effort})
    if variant == "unread":
        actions["effort"] = _hours_when_working()
    if variant == "taste_shocks":
        alive = dataclasses.replace(alive, taste_shocks=lcm.ExtremeValueTasteShocks())
        params = _interest_params(alive={"taste_shocks": {"scale": 0.5}})
    if variant == "current_shocks":
        group, _ = _shock_groups()["lognormal"]
        shocks = {"risk": group}
        alive = dataclasses.replace(
            alive,
            shocks=("risk",),
            state_transitions={"wealth": _next_wealth_hours_shock},
        )
    if variant == "decoupled":
        aggregator, aggregator_params = AGGREGATORS["decoupled"]
        alive = dataclasses.replace(alive, koopmans_aggregator=aggregator)
        params = {
            "alive": {
                "next_wealth": {"interest_rate": 0.03},
                "koopmans_aggregator": aggregator_params,
            }
        }
    alive = dataclasses.replace(alive, actions=actions, action_order=tuple(actions))
    return _model(alive=alive, shocks=shocks), params


def conditional_action_divorce_model() -> ModelAndParams:
    """The divorce model whose couple and singles choose hours only when working."""
    base, params = divorce_model("actions_stay")
    regimes = dict(base.user_regimes)
    regimes["couple"] = dataclasses.replace(
        regimes["couple"],
        actions={**regimes["couple"].actions, "hours": _hours_when_working()},
        action_order=(*regimes["couple"].action_order, "hours"),
        state_transitions={"wealth": _next_wealth_couple_hours},
    )
    for name in ("single_her", "single_him"):
        regimes[name] = dataclasses.replace(
            regimes[name],
            actions={
                "work": DiscreteGrid(category_class=Work),
                "hours": _hours_when_working(),
                "consumption": CONSUMPTION,
            },
            action_order=("work", "hours", "consumption"),
            state_transitions={"wealth": _next_wealth_hours},
            functions={"utility": _utility_hours},
        )
    model = Model(
        regimes=regimes,
        ages=AGES,
        regime_id_class=DivorceRegimeId,
        initial_nodes={AGES.exact_values[0]: "couple"},
        edges={
            "couple": {"couple": (0, 1), "retired": (2,)},
            "single_her": {"single_her": (0, 1), "dead": (2,)},
            "single_him": {"single_him": (0, 1), "dead": (2,)},
        },
    )
    return model, params


def _hours_when_working() -> ConditionalAction:
    return ConditionalAction(
        grid=LinSpacedGrid(start=0.0, stop=3.0, n_points=4),
        active_when={"work": Work.yes},
        inactive_value=0.0,
    )


def _next_wealth_hours(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    hours: ContinuousAction,
    interest_rate: float,
) -> ContinuousState:
    return (1 + interest_rate) * (wealth - consumption) + 0.5 + 0.6 * hours


def _next_wealth_hours_shock(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    hours: ContinuousAction,
    income: FloatND,
    interest_rate: float,
) -> ContinuousState:
    return (1 + interest_rate) * (wealth - consumption) + 0.5 + income * (1 + hours)


def _next_wealth_couple_hours(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    hours: ContinuousAction,
    income: ContinuousState,
    interest_rate: float,
) -> ContinuousState:
    earnings = jnp.exp(income) * (0.5 + 0.6 * hours)
    return (1 + interest_rate) * (wealth - consumption) + earnings


def _utility_hours(
    *, consumption: ContinuousAction, work: DiscreteAction, hours: ContinuousAction
) -> FloatND:
    return jnp.log(consumption) - work * (0.1 + 0.05 * hours**2)


def _utility_shift(
    *,
    consumption: ContinuousAction,
    work: DiscreteAction,
    hours: ContinuousAction,
    shift: DiscreteAction,
) -> FloatND:
    return jnp.log(consumption) - work * (0.1 + 0.05 * hours**2) - 0.02 * shift * hours


def _utility_hours_effort(
    *,
    consumption: ContinuousAction,
    work: DiscreteAction,
    hours: ContinuousAction,
    effort: ContinuousAction,
) -> FloatND:
    return (
        jnp.log(consumption)
        + 0.1 * effort
        - work * (0.1 + 0.05 * hours**2 + 0.04 * effort**2)
    )


def _next_wealth_effort(
    *, wealth: ContinuousState, c1: ContinuousAction
) -> ContinuousState:
    return 0.5 * wealth + c1 + 1.0


def _u_six_actions(
    *,
    d1: DiscreteAction,
    d2: DiscreteAction,
    d3: DiscreteAction,
    d4: DiscreteAction,
    c1: ContinuousAction,
    c2: ContinuousAction,
    wealth: ContinuousState,
) -> FloatND:
    return -((c1 - d1 - d2) ** 2) - (c2 - d3 - d4) ** 2 + 0.1 * wealth


def shock_term_model() -> ModelAndParams:
    """A current-period shock read inside one summand of a split utility."""
    group, law = _shock_groups()["lognormal"]
    alive = Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8)},
        state_transitions={"wealth": law},
        actions={"consumption": CONSUMPTION, "work": DiscreteGrid(category_class=Work)},
        functions={"utility": _utility_shock_term},
        constraints={"affordable": _affordable},
        shocks=("risk",),
    )
    return _model(alive=alive, shocks={"risk": group}), {"discount_factor": 0.95}


def law_reads_function_model() -> ModelAndParams:
    """A regime transition law reading a regime function with a parameter of its own."""
    alive = dataclasses.replace(
        _alive(), functions={"utility": _utility, "hazard": _hazard}
    )
    edges = {
        "alive": Transition(
            targets={"alive": (0, 1), "dead": (0, 1, 2)},
            law=StochasticTransition(func=_next_regime_by_hazard),
        )
    }
    return _model(alive=alive, edges=edges), _interest_params(
        alive={"hazard": {"slope": 0.5}}
    )


def shock_model(variant: str) -> ModelAndParams:
    """Current-period shocks: one shock law and node rule per variant.

    `variant` is `"lognormal"`, `"uniform"`, `"mixture"`, `"qmc"`, `"two"`, `"user"`
    or `"discrete"`.
    """
    group, law = _shock_groups()[variant]
    alive = Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8)},
        state_transitions={"wealth": law},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility},
        constraints={"affordable": _affordable},
        shocks=("risk",),
    )
    return _model(alive=alive, shocks={"risk": group}), {"discount_factor": 0.95}


def certainty_equivalent_model(kind: str) -> ModelAndParams:
    """The Epstein-Zin example with a CARA quasi-arithmetic mean or a user's own CE.

    `kind` is `"cara"` or `"entropic"`.
    """
    from lcm_examples import epstein_zin  # noqa: PLC0415

    if kind == "cara":
        certainty_equivalent = lcm.QuasiArithmeticMean(
            transform=_cara, inverse=_cara_inverse
        )
        ce_params = {"cara": 0.7}
    else:
        certainty_equivalent = EntropicRisk()
        ce_params = {"theta": 1.5}
    params = epstein_zin.get_params(
        risk_aversion=None, health_cost=0.3, income=1.0, bequest_scale=0.5
    )
    alive = cast("Mapping[str, UserParamsNode]", params["alive"])
    params = {**params, "alive": {**alive, "certainty_equivalent": ce_params}}
    model = epstein_zin.get_model(
        certainty_equivalent=certainty_equivalent, solver=GridSearch()
    )
    return model, params


def joint_transition_model(support: str) -> ModelAndParams:
    """A birth lottery shared by the child count and the youngest child's age.

    A birth resets the age to zero and adds a child; without one the age moves on.
    `support` is `"literal"` (a fixed support), `"callable"` (a support function of
    the parameters, whose gift also moves wealth) or `"phased"` (the simulation
    perceives another conception rate than the solve).
    """
    outputs: dict[str, Callable[..., ContinuousState | DiscreteState]] = {
        "n_children": _next_n_children,
        "age_youngest": _next_age_youngest,
    }
    laws: dict[str, Callable[..., ContinuousState]] = {"wealth": _next_wealth_kids}
    kernel_params: dict[str, UserParamsNode] = {
        "probabilities": {"conception_rate": 0.4}
    }
    birth: JointTransition | lcm.Phased
    if support == "callable":
        outputs["wealth"] = _next_wealth_gift
        laws = {}
        birth = JointTransition(
            support_size=2,
            support=_birth_support,
            probabilities=_birth_probabilities,
            outputs=outputs,
            output_order=("n_children", "age_youngest", "wealth"),
        )
        kernel_params["support"] = {"gift": 0.8}
    else:
        birth = JointTransition(
            support_size=2,
            support={"born": jnp.asarray([0, 1])},
            probabilities=_birth_probabilities,
            outputs=outputs,
            output_order=("n_children", "age_youngest"),
        )
        if support == "phased":
            birth = lcm.Phased(
                solve=birth,
                simulate=dataclasses.replace(
                    birth, probabilities=_birth_probabilities_perceived
                ),
            )
    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8),
            "n_children": DiscreteGrid(category_class=Children),
            "age_youngest": IrregSpacedGrid(
                points=jnp.asarray([0.0, 1.0, 3.0, 6.0, 9.0])
            ),
        },
        state_transitions=laws,
        joint_transitions={"alive": {"birth": birth}},
        actions={
            "consumption": CONSUMPTION,
            "conceive": DiscreteGrid(category_class=Conceive),
        },
        functions={"utility": _utility_kids},
        constraints={"affordable": _affordable},
    )
    params = {"discount_factor": 0.95, "alive": {"alive": {"birth": kernel_params}}}
    return _model(alive=alive), params


@dataclasses.dataclass(frozen=True)
class EntropicRisk(lcm.CertaintyEquivalent):
    """A user's own certainty equivalent: `-log(E[exp(-theta V')]) / theta`."""

    @property
    def param_names(self) -> frozenset[str]:
        """Return the runtime parameter's name."""
        return frozenset({"theta"})

    def aggregate(
        self, *, values: FloatND, weights: FloatND, params: Mapping[str, FloatND]
    ) -> FloatND:
        """Return the entropic certainty equivalent of the weighted lottery."""
        theta = params["theta"]
        lse = jax.scipy.special.logsumexp(-theta * values, b=weights, axis=-1)
        return -(lse - jnp.log(jnp.sum(weights, axis=-1))) / theta

    def aggregate_scaled(
        self,
        *,
        values: FloatND,
        coefficients: FloatND,
        shifts: FloatND,
        params: Mapping[str, FloatND],
    ) -> FloatND:
        """Return the certainty equivalent of the lottery with power-of-two weights."""
        weights = jnp.ldexp(coefficients, -jnp.asarray(shifts))
        return self.aggregate(values=values, weights=weights, params=params)


def _model(
    *,
    alive: Regime,
    edges: ModelEdges | None = None,
    shocks: Mapping[str, lcm_shocks.ShockGroup] | None = None,
    fixed_params: UserParams | None = None,
) -> Model:
    return Model(
        regimes={"alive": alive, "dead": _dead()},
        ages=AGES,
        regime_id_class=RegimeId,
        initial_nodes={AGES.exact_values[0]: "alive"},
        edges=edges if edges is not None else ALIVE_EDGES,
        shocks=shocks or {},
        fixed_params=fixed_params or {},
    )


def _period_model(*, alive: Regime, edges: ModelEdges) -> Model:
    return Model(
        regimes={"alive": alive, "dead": _dead()},
        n_periods=4,
        regime_id_class=RegimeId,
        initial_nodes=lcm.InitialNodes(by_period={0: "alive"}),
        edges=edges,
    )


def _alive(
    *,
    wealth: lcm.grids.ContinuousGrid | None = None,
    law: Callable[..., ContinuousState] | lcm.Phased | None = None,
) -> Regime:
    return Regime(
        states={
            "wealth": wealth
            if wealth is not None
            else LinSpacedGrid(start=1.0, stop=10.0, n_points=8)
        },
        state_transitions={"wealth": law if law is not None else _next_wealth},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility},
        constraints={"affordable": _affordable},
    )


def _dead() -> Regime:
    return Regime(functions={"utility": _dead_utility})


def _interest_params(
    *, alive: Mapping[str, UserParamsNode] | None = None
) -> UserParams:
    """Return the discount factor and interest rate, plus `alive`'s other params."""
    return {
        "discount_factor": 0.95,
        "alive": {"next_wealth": {"interest_rate": 0.03}, **(alive or {})},
    }


def _wage_params(*, label: str) -> UserParams:
    return {
        "discount_factor": 0.95,
        "wage": lcm.TimeVarying(
            values=jnp.array([1.0, 1.5, 0.5]), **{label: (0, 1, 2)}
        ),
    }


def _shock_groups() -> dict[
    str, tuple[lcm_shocks.ShockGroup, Callable[..., ContinuousState]]
]:
    return {
        "lognormal": (
            lcm_shocks.ShockGroup(
                shocks={"income": lcm_shocks.LogNormal(mu=-1.0, sigma=0.3)},
                nodes=lcm_shocks.Product(income=lcm_shocks.EqualSpaced(n=5, n_std=3.0)),
            ),
            _next_wealth_shock,
        ),
        "uniform": (
            lcm_shocks.ShockGroup(
                shocks={"income": lcm_shocks.Uniform(start=-0.5, stop=0.5)},
                nodes=lcm_shocks.Product(income=lcm_shocks.EqualSpacedUniform(n=5)),
            ),
            _next_wealth_shock,
        ),
        "mixture": (
            lcm_shocks.ShockGroup(
                shocks={
                    "income": lcm_shocks.NormalMixture(
                        p1=0.8, mu1=0.0, sigma1=0.2, mu2=-0.5, sigma2=0.4
                    )
                },
                nodes=lcm_shocks.MonteCarlo(n=8, seed=0),
            ),
            _next_wealth_shock,
        ),
        "qmc": (
            lcm_shocks.ShockGroup(
                shocks={"income": lcm_shocks.Normal(mu=0.0, sigma=0.3)},
                nodes=lcm_shocks.QuasiMonteCarlo(n=8, seed=0),
            ),
            _next_wealth_shock,
        ),
        "two": (
            lcm_shocks.ShockGroup(
                shocks={
                    "gift": lcm_shocks.Uniform(start=0.0, stop=1.0),
                    "income": lcm_shocks.Normal(mu=0.0, sigma=0.3),
                },
                order=("income", "gift"),
                nodes=lcm_shocks.Product(
                    income=lcm_shocks.GaussHermite(n=4),
                    gift=lcm_shocks.EqualSpacedUniform(n=3),
                ),
            ),
            _next_wealth_two,
        ),
        "user": (
            lcm_shocks.ShockGroup(
                shocks={"income": lcm_shocks.Normal(mu=0.0, sigma=0.3)},
                nodes=lcm_shocks.UserNodes(
                    nodes=jnp.array([[-1.0], [0.0], [1.0]]),
                    weights=jnp.array([0.25, 0.5, 0.25]),
                ),
            ),
            _next_wealth_shock,
        ),
        "discrete": (
            lcm_shocks.ShockGroup(
                shocks={
                    "windfall": lcm_shocks.Discrete(
                        categories=Windfall, probs=jnp.array([0.7, 0.3])
                    )
                }
            ),
            _next_wealth_windfall,
        ),
    }


def _utility(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _utility_switching(
    *, consumption: ContinuousAction, switching_penalty: FloatND
) -> FloatND:
    return jnp.log(consumption) - switching_penalty


def _switching_penalty(
    *,
    occupation: DiscreteAction,
    last_occupation: DiscreteState,
    switching_cost: float,
) -> FloatND:
    return jnp.where(occupation != last_occupation, switching_cost, 0.0)


def _changed(*, occupation: DiscreteAction, last_occupation: DiscreteState) -> BoolND:
    return occupation != last_occupation


def _penalty_if_changed(*, changed: BoolND, switching_cost: float) -> FloatND:
    return jnp.where(changed, switching_cost, 0.0)


def _cost(*, switching_cost: float) -> FloatND:
    return jnp.asarray(switching_cost)


def _penalty_of_cost(
    *, occupation: DiscreteAction, last_occupation: DiscreteState, cost: FloatND
) -> FloatND:
    return jnp.where(occupation != last_occupation, cost, 0.0)


def _utility_her(*, consumption: ContinuousAction, work: DiscreteAction) -> FloatND:
    return jnp.log(consumption / 2) - 0.4 * work


def _utility_him(*, consumption: ContinuousAction, work: DiscreteAction) -> FloatND:
    return jnp.sqrt(consumption / 2) - 0.1 * work


def _married_her(
    *, consumption: ContinuousAction, work: DiscreteAction, premium: float
) -> FloatND:
    return jnp.log(consumption / 2) - 0.4 * work + premium


def _married_him(
    *, consumption: ContinuousAction, work: DiscreteAction, premium: float
) -> FloatND:
    return jnp.sqrt(consumption / 2) - 0.1 * work + premium


def _single_her(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _single_him(*, consumption: ContinuousAction) -> FloatND:
    return jnp.sqrt(consumption)


def _mood_and_luck() -> dict[str, lcm_shocks.ShockGroup]:
    return {
        "mood": lcm_shocks.ShockGroup(
            shocks={"mood": lcm_shocks.Normal(mu=0.0, sigma=0.4)},
            nodes=lcm_shocks.Product(mood=lcm_shocks.GaussHermite(n=3)),
        ),
        "luck": lcm_shocks.ShockGroup(
            shocks={
                "luck": lcm_shocks.Discrete(
                    categories=Windfall, probs=jnp.array([0.7, 0.3])
                )
            }
        ),
    }


def _calm(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _moody(*, consumption: ContinuousAction, mood: FloatND) -> FloatND:
    return jnp.log(consumption) * (1.0 + mood) + mood


def _content(*, consumption: ContinuousAction, mood: FloatND) -> FloatND:
    return jnp.log(consumption) + 0.2 + 0.1 * mood


def _lucky(*, consumption: ContinuousAction, luck: DiscreteState) -> FloatND:
    return jnp.log(consumption) + 0.5 * luck


def _moody_and_lucky(
    *, consumption: ContinuousAction, mood: FloatND, luck: DiscreteState
) -> FloatND:
    return jnp.log(consumption + luck) * (1.0 + mood) + mood


# a single's utility, by the shock groups it draws
_MOODY = {
    (): _calm,
    ("mood",): _moody,
    ("luck",): _lucky,
    ("mood", "luck"): _moody_and_lucky,
}


def _married_him_alone(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(0.9 * consumption) + 0.2


def _married_her_lucky(
    *,
    consumption: ContinuousAction,
    work: DiscreteAction,
    premium: float,
    luck: DiscreteState,
) -> FloatND:
    return _married_her(consumption=consumption, work=work, premium=premium) + luck


def _open_in_a_good_mood(*, mood: FloatND, wealth: ContinuousState) -> BoolND:
    return (mood > -0.1) & (wealth > 2.0)


def _cheerful(*, mood: FloatND) -> BoolND:
    return mood > -0.1


def _open_if_cheerful(*, cheerful: BoolND) -> BoolND:
    return cheerful


def _divorce_cost_by_mood(*, mood: FloatND) -> FloatND:
    return -0.1 * (1.0 + mood)


def _single_her_with_bonus(*, consumption: ContinuousAction, bonus: FloatND) -> FloatND:
    return jnp.log(consumption) + bonus


def _share_of_wealth(*, wealth: ContinuousState) -> ContinuousState:
    return 0.4 * wealth


def _share_of_wealth_by_health(
    *, wealth: ContinuousState, health: DiscreteState
) -> ContinuousState:
    return (0.35 + 0.1 * health) * wealth


def _same_health(*, health: DiscreteState) -> DiscreteState:
    return health


def half() -> FloatND:
    """A divorce transfer's default: half to each partner."""
    return jnp.asarray(0.5)


def _divorce_cost(*, divorce_cost: float) -> FloatND:
    return jnp.asarray(-divorce_cost)


def wealth_weight(*, wealth: ContinuousState) -> FloatND:
    """A Pareto weight that grows with the couple's wealth."""
    return wealth / 10


def _weight_her(*, pareto_weight: float) -> FloatND:
    return jnp.asarray(pareto_weight)


def _weight_him(*, pareto_weight: float) -> FloatND:
    return jnp.asarray(1.0 - pareto_weight)


def weight_by_age(*, age: float, wealth: ContinuousState) -> FloatND:
    """A Pareto weight that grows with age and with the couple's wealth."""
    return 0.2 + 0.3 * age + wealth / 20


def weight_by_period(*, period: Period) -> FloatND:
    """A Pareto weight that falls over the periods."""
    return 1.0 / (1.0 + period)


def _share_by_node(*, her_share: DiscreteState) -> FloatND:
    return 0.1 + 0.2 * her_share


def _rest_by_node(*, her_share: DiscreteState) -> FloatND:
    return 0.9 - 0.2 * her_share


def _share_by_node_and_wealth(
    *, her_share: DiscreteState, wealth: ContinuousState, tilt: float
) -> FloatND:
    return 0.1 + 0.2 * her_share + tilt * wealth


def _first_share(*, wealth: ContinuousState) -> DiscreteState:
    return jnp.where(wealth < 4.0, 0, jnp.where(wealth < 8.0, 2, 4)).astype(jnp.int32)


def _open_to_the_unequal(
    *, her_share: DiscreteState, wealth: ContinuousState
) -> BoolND:
    return (her_share != 2) | (wealth > 5.0)


def _cost_by_share(*, her_share: DiscreteState) -> FloatND:
    return -0.1 * her_share


def _her_part(
    *,
    consumption: ContinuousAction,
    split: ContinuousAction,
    work: DiscreteAction,
    premium: float,
) -> FloatND:
    return jnp.log(split * consumption) - 0.3 * work + premium


def _her_part_lucky(
    *,
    consumption: ContinuousAction,
    split: ContinuousAction,
    work: DiscreteAction,
    premium: float,
    luck: DiscreteState,
) -> FloatND:
    return jnp.log(split * consumption) * (1.0 + luck) - 0.3 * work + premium


def _his_part(
    *,
    consumption: ContinuousAction,
    split: ContinuousAction,
    work: DiscreteAction,
    premium: float,
) -> FloatND:
    return jnp.sqrt((1.0 - split) * consumption) - 0.1 * work + premium


def _her_moody_part(
    *, consumption: ContinuousAction, split: ContinuousAction, mood: FloatND
) -> FloatND:
    return jnp.log(split * consumption) + 0.8 + 0.5 * mood


def _his_part_alone(
    *, consumption: ContinuousAction, split: ContinuousAction
) -> FloatND:
    return jnp.log((1.0 - split) * consumption) + 0.8


def _bequest_her(*, wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def _bequest_him(*, wealth: ContinuousState) -> FloatND:
    return 0.5 * jnp.log(wealth)


def _next_wealth_couple(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    work: DiscreteAction,
    income: ContinuousState,
    interest_rate: float,
) -> ContinuousState:
    earnings = jnp.exp(income) * (0.5 + work)
    return (1 + interest_rate) * (wealth - consumption) + earnings


def _identity_wealth(*, wealth: ContinuousState) -> ContinuousState:
    return wealth


def _utility_working(*, wealth: ContinuousState, work: DiscreteAction) -> FloatND:
    return jnp.log(wealth) - 0.1 * work


def _certain(*, age: FloatND) -> FloatND:
    return jnp.ones_like(age, dtype=float)


def _open_at_every_age(*, age: FloatND) -> BoolND:
    return age >= 0


def _dead_utility() -> FloatND:
    return jnp.asarray(0.0)


def _affordable(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def _affordable_resources(
    *, consumption: ContinuousAction, resources: FloatND
) -> BoolND:
    return consumption <= resources


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction, interest_rate: float
) -> ContinuousState:
    return (1 + interest_rate) * (wealth - consumption) + 1.0


def _next_wealth_double(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    interest_rate: float,  # noqa: ARG001
) -> ContinuousState:
    return 2.0 * (wealth - consumption)


def _next_wealth_income(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    income: ContinuousState,
    interest_rate: float,
) -> ContinuousState:
    return (1 + interest_rate) * (wealth - consumption) + jnp.exp(income)


@lcm.time_varying_params("wage")
def _wage_income(*, wage: FloatND) -> FloatND:
    return wage


def _next_wealth_wage(
    *, wealth: ContinuousState, consumption: ContinuousAction, wage_income: FloatND
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + wage_income


@lcm.piecewise_affine(
    output="tax",
    variable="liquid",
    breakpoints=(lcm.affine_breakpoint(threshold="bracket"),),
)
def _tax(*, liquid: ContinuousState, rate: float, bracket: float) -> FloatND:
    return rate * jnp.maximum(liquid - bracket, 0.0)


@lcm.smooth_helper
def _floor(*, cash_on_hand: FloatND) -> FloatND:
    return jnp.maximum(cash_on_hand, 0.1)


def _resources(*, floored: FloatND, tax: FloatND) -> FloatND:
    return floored - tax


def _income() -> FloatND:
    return jnp.asarray(1.0)


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


@lcm.stochastic_transition()
def _next_health(*, health: DiscreteState, effort_probs: FloatND) -> FloatND:
    return effort_probs[health]


@lcm.deterministic_transition()
def _next_wealth_occupation(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    occupation: DiscreteAction,
    interest_rate: float,
) -> ContinuousState:
    wage = jnp.array([1.0, 1.5, 0.5])[occupation]
    return (1 + interest_rate) * (wealth - consumption) + wage


def _next_last_occupation(*, occupation: DiscreteAction) -> DiscreteState:
    return occupation


def _next_flag(*, flag: DiscreteState) -> DiscreteState:
    return flag


def _wealth_grid_at(coordinate: float) -> LinSpacedGrid:
    return LinSpacedGrid(start=1.0, stop=8.0 + 2.0 * float(coordinate), n_points=8)


def _identity(age: float) -> float:
    return age


def _bonus_at_age(age: float) -> Callable[[], FloatND]:
    return _bonus_at(int(age))


def _bonus_at(period: int) -> Callable[[], FloatND]:
    def bonus() -> FloatND:
        return jnp.asarray(0.5 * period)

    return bonus


def _next_wealth_bonus(
    *, wealth: ContinuousState, consumption: ContinuousAction, bonus: FloatND
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + 1.0 + bonus


def _next_wealth_shock(
    *, wealth: ContinuousState, consumption: ContinuousAction, income: ContinuousState
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + jnp.exp(income)


def _next_wealth_two(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    income: ContinuousState,
    gift: ContinuousState,
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + jnp.exp(income) + gift


def _next_wealth_windfall(
    *, wealth: ContinuousState, consumption: ContinuousAction, windfall: DiscreteState
) -> ContinuousState:
    return (
        1.03 * (wealth - consumption)
        + 1.0
        + jnp.where(windfall == Windfall.some, 1.0, 0.0)
    )


def _cara(*, value: FloatND, cara: float) -> FloatND:
    return -jnp.exp(-cara * value)


def _cara_inverse(*, value: FloatND, cara: float) -> FloatND:
    return -jnp.log(-value) / cara


def _utility_kids(
    *,
    consumption: ContinuousAction,
    n_children: DiscreteState,
    age_youngest: ContinuousState,
    conceive: DiscreteAction,
) -> FloatND:
    joy = jnp.where(n_children > 0, 0.3 * n_children - 0.05 * age_youngest, 0.0)
    return jnp.log(consumption) + joy - 0.1 * conceive


def _birth_probabilities(
    *, conceive: DiscreteAction, n_children: DiscreteState, conception_rate: float
) -> FloatND:
    p = conception_rate * conceive * (n_children < Children.two)
    return jnp.stack([1.0 - p, p], axis=-1)


def _birth_probabilities_perceived(
    *, conceive: DiscreteAction, n_children: DiscreteState, conception_rate: float
) -> FloatND:
    p = 0.5 * conception_rate * conceive * (n_children < Children.two)
    return jnp.stack([1.0 - p, p], axis=-1)


def _birth_support(*, gift: float) -> frozendict[str, FloatND]:
    return frozendict({"born": jnp.asarray([0, 1]), "gift": jnp.asarray([0.0, gift])})


def _next_n_children(
    *, n_children: DiscreteState, birth: frozendict[str, FloatND]
) -> DiscreteState:
    return jnp.minimum(n_children + birth["born"], Children.two)


def _next_age_youngest(
    *, age_youngest: ContinuousState, birth: frozendict[str, FloatND]
) -> ContinuousState:
    return jnp.where(birth["born"] > 0, 0.0, jnp.minimum(age_youngest + 1.0, 9.0))


def _next_wealth_kids(
    *, wealth: ContinuousState, consumption: ContinuousAction, n_children: DiscreteState
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + 1.0 - 0.2 * n_children


def _next_wealth_gift(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    n_children: DiscreteState,
    birth: frozendict[str, FloatND],
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + 1.0 - 0.2 * n_children + birth["gift"]


def _windfall_probabilities(*, work: DiscreteAction) -> FloatND:
    p = 0.2 + 0.3 * work
    return jnp.stack([1.0 - p, p], axis=-1)


def _next_wealth_couple_windfall(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    work: DiscreteAction,
    income: ContinuousState,
    windfall: frozendict[str, FloatND],
    interest_rate: float,
) -> ContinuousState:
    return (
        _next_wealth_couple(
            wealth=wealth,
            consumption=consumption,
            work=work,
            income=income,
            interest_rate=interest_rate,
        )
        + windfall["gift"]
    )


def _capped_by_effort(
    *, consumption: ContinuousAction, effort: DiscreteAction, wealth: ContinuousState
) -> BoolND:
    return consumption <= wealth + 0.5 * effort


def _utility_shock_term(
    *, consumption: ContinuousAction, work: DiscreteAction, income: ContinuousState
) -> FloatND:
    return jnp.log(consumption) - 0.4 * work + 2.0 * income * work


def _hazard(*, wealth: ContinuousState, age: FloatND, slope: float) -> FloatND:
    return jnp.clip(0.05 + slope * 0.01 * age + 0.0 * wealth, 0.0, 1.0)


def _next_regime_by_hazard(*, hazard: FloatND, age: FloatND) -> FloatND:
    # certain death at the last age, where `alive` is no target
    h = jnp.where(age >= 2, 1.0, hazard)
    return jnp.array([1.0 - h, h])


def _u_constant_summand(
    *, consumption: ContinuousAction, work: DiscreteAction, bonus: float
) -> FloatND:
    return jnp.log(consumption) - 0.4 * work + bonus


def _u_leisure_product(
    *, consumption: ContinuousAction, work: DiscreteAction, leisure: float
) -> FloatND:
    return jnp.log(consumption) + leisure * (1 - work)


def _u_negated(
    *, consumption: ContinuousAction, work: DiscreteAction, leisure: float
) -> FloatND:
    return jnp.log(consumption) - 0.1 * work + leisure * ~(work == 1)


def _u_integer_cast(
    *, consumption: ContinuousAction, work: DiscreteAction, wealth: ContinuousState
) -> FloatND:
    return jnp.log(consumption) - 0.4 * work + 0.1 * wealth.astype(jnp.int32)


def _u_loop(
    *, consumption: ContinuousAction, work: DiscreteAction, wealth: ContinuousState
) -> FloatND:
    a, b = jax.lax.fori_loop(0, 2, lambda _, ab: (ab[1], ab[0]), (consumption, wealth))
    return jnp.log(a) - 0.4 * work + 0.1 * b


def _u_mapping_leaf(
    *, consumption: ContinuousAction, work: DiscreteAction, w: UserMappingLeaf
) -> FloatND:
    return jnp.log(consumption) - jnp.asarray(w.data["a"])[work]


def _u_age(
    *, consumption: ContinuousAction, work: DiscreteAction, age: FloatND
) -> FloatND:
    return jnp.log(consumption) - 0.01 * age * work


def _by_wealth(*, wealth: ContinuousState) -> FloatND:
    return jnp.stack([0.1 * wealth, 0.2 * wealth])


def _u_array_function(
    *, consumption: ContinuousAction, work: DiscreteAction, by_wealth: FloatND
) -> FloatND:
    return jnp.log(consumption) - 0.1 * by_wealth[work]


def _consumption_and_cost(
    *, consumption: ContinuousAction, work: DiscreteAction
) -> tuple[FloatND, FloatND]:
    return consumption * (1.0 + 0.1 * work), 0.3 * work


def _u_tuple_function(
    *, wealth: ContinuousState, consumption_and_cost: tuple[FloatND, FloatND]
) -> FloatND:
    consumed, cost = consumption_and_cost
    return jnp.log(consumed) - cost + 0.01 * wealth


def _one_entry(
    *, consumption: ContinuousAction, work: DiscreteAction
) -> tuple[FloatND]:
    return (jnp.log(consumption) - 0.3 * work,)


def _u_one_entry_tuple(
    *, wealth: ContinuousState, one_entry: tuple[FloatND]
) -> FloatND:
    return one_entry[0] + 0.01 * wealth


def _budget(
    *, consumption: ContinuousAction, work: DiscreteAction
) -> frozendict[str, FloatND]:
    return frozendict(
        {"consumed": consumption * (1.0 + 0.1 * work), "cost": 0.3 * work}
    )


def _u_mapping_function(
    *, wealth: ContinuousState, budget: frozendict[str, FloatND]
) -> FloatND:
    return jnp.log(budget["consumed"]) - budget["cost"] + 0.01 * wealth


def _one_entry_budget(
    *, consumption: ContinuousAction, work: DiscreteAction
) -> frozendict[str, FloatND]:
    return frozendict({"net": jnp.log(consumption) - 0.3 * work})


def _u_one_entry_mapping(
    *, wealth: ContinuousState, one_entry_budget: frozendict[str, FloatND]
) -> FloatND:
    return one_entry_budget["net"] + 0.01 * wealth


def _weight_bonus(*, wealth: ContinuousState) -> FloatND:
    return 0.01 * wealth


def _u_weight_named(
    *, consumption: ContinuousAction, work: DiscreteAction, weight_bonus: FloatND
) -> FloatND:
    return jnp.log(consumption) - 0.1 * work + weight_bonus


def _u_eight_actions(
    *,
    consumption: ContinuousAction,
    a0: DiscreteAction,
    a1: DiscreteAction,
    a2: DiscreteAction,
    a3: DiscreteAction,
    a4: DiscreteAction,
    a5: DiscreteAction,
    a6: DiscreteAction,
    a7: DiscreteAction,
) -> FloatND:
    costs = (a0, a1 * 2, a2 * 3, a3 * 4, a4 * 5, a5 * 6, a6 * 7, a7 * 8)
    return jnp.log(consumption) - 0.05 * sum(costs) + 0.1 * a0 * a1


# Per variant of `utility_variant_model`: the utility, `alive`'s extra params and its
# extra functions.
_UTILITY_VARIANTS: dict[
    str,
    tuple[
        Callable[..., FloatND],
        Mapping[str, UserParamsNode],
        Mapping[
            str,
            Callable[..., FloatND | tuple[FloatND, ...] | frozendict[str, FloatND]],
        ],
    ],
] = {
    "constant_summand": (_u_constant_summand, {"utility": {"bonus": 0.7}}, {}),
    "leisure_product": (_u_leisure_product, {"utility": {"leisure": 0.3}}, {}),
    "negated": (_u_negated, {"utility": {"leisure": 0.3}}, {}),
    "integer_cast": (_u_integer_cast, {}, {}),
    "loop": (_u_loop, {}, {}),
    "mapping_leaf": (
        _u_mapping_leaf,
        {"utility": {"w": as_leaf({"a": jnp.asarray([0.0, 0.7])})}},
        {},
    ),
    "age": (_u_age, {}, {}),
    "array_function": (_u_array_function, {}, {"by_wealth": _by_wealth}),
    "tuple_function": (
        _u_tuple_function,
        {},
        {"consumption_and_cost": _consumption_and_cost},
    ),
    "one_entry_tuple": (_u_one_entry_tuple, {}, {"one_entry": _one_entry}),
    "mapping_function": (_u_mapping_function, {}, {"budget": _budget}),
    "one_entry_mapping": (
        _u_one_entry_mapping,
        {},
        {"one_entry_budget": _one_entry_budget},
    ),
    "weight_named": (_u_weight_named, {}, {"weight_bonus": _weight_bonus}),
}


@categorical(ordered=False)
class StagedRegimeId:
    working: ScalarInt
    spending: ScalarInt
    final: ScalarInt


def _work_flow(*, work: DiscreteAction, period: ScalarInt) -> FloatND:
    return -0.2 * (1.0 + period) * work


def _wealth_after_work(
    *, wealth: ContinuousState, work: DiscreteAction, period: ScalarInt
) -> ContinuousState:
    return wealth + (1.0 + 0.5 * period) * work


def _wealth_after_spending(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return 1.05 * (wealth - consumption)


def _spending_flow(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _final_flow(*, wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def staged_model(variant: str) -> ModelAndParams:
    """A work stage and a spending stage in every period.

    `variant` is one of:
    - `"linked"` ⇒ work always leads to spending in the same period
    - `"sometimes_linked"` ⇒ in period 1 work leads to work in the next period
    - `"linked_entropic"`, `"sometimes_linked_entropic"` ⇒ as the variant before,
      with a nonlinear certainty equivalent
    """
    wealth = LinSpacedGrid(start=1.0, stop=6.0, n_points=6)
    working = Regime(
        states={"wealth": wealth},
        actions={"work": DiscreteGrid(category_class=Work)},
        state_transitions={"wealth": _wealth_after_work},
        functions={"utility": _work_flow},
    )
    spending = Regime(
        states={"wealth": wealth},
        actions={"consumption": CONSUMPTION},
        state_transitions={"wealth": _wealth_after_spending},
        functions={"utility": _spending_flow},
        constraints={"affordable": _affordable},
    )
    final = Regime(states={"wealth": wealth}, functions={"utility": _final_flow})
    sometimes = variant.startswith("sometimes")
    linked = (0,) if sometimes else (0, 1)
    working_edges = {
        "spending": lcm.Periods(values=linked),
        "final": lcm.Periods(values=(2,)),
    }
    if sometimes:
        working_edges["working"] = lcm.Periods(values=(1,))
    model = Model(
        n_periods=3,
        stages=(("work", ("working",)), ("spend", ("spending", "final"))),
        regimes={"working": working, "spending": spending, "final": final},
        regime_id_class=StagedRegimeId,
        initial_nodes=lcm.InitialNodes(by_period={0: "working"}),
        edges={
            "working": working_edges,
            "spending": {"working": lcm.Periods(values=linked)},
        },
        certainty_equivalent=EntropicRisk()
        if variant.endswith("entropic")
        else lcm.LinearExpectation(),
    )
    params: UserParams = {"discount_factor": 0.9}
    if variant.endswith("entropic"):
        params = {**params, "theta": 1.5}
    return model, params


def _utility_work_colour(
    *,
    consumption: ContinuousAction,
    work: DiscreteAction,
    colour: DiscreteAction,
    kappa: float,
) -> FloatND:
    return jnp.log(consumption) - kappa * work + 0.2 * colour


def weighted(*, utility: FloatND, CE: FloatND, weight: float) -> FloatND:
    """The expected-utility aggregator, with the weight under another name."""
    return utility + weight * CE


def _present_biased(
    *, utility: FloatND, CE: FloatND, beta: float, weight: float
) -> FloatND:
    return utility + beta * weight * CE


def _undiscounted(*, utility: FloatND, CE: FloatND) -> FloatND:
    return utility + CE


def _weighted_by_function(
    *, utility: FloatND, CE: FloatND, patience: FloatND
) -> FloatND:
    return CE * patience + utility


def _weighted_by_age(
    *, utility: FloatND, CE: FloatND, weight: float, age: FloatND, period: IntND
) -> FloatND:
    return utility + jnp.where(period > 0, weight, 1.0) * CE / (1.0 + 0.01 * age)


def _weighted_by_state(
    *, utility: FloatND, CE: FloatND, weights: FloatND, last_occupation: DiscreteState
) -> FloatND:
    return utility + weights[last_occupation] * CE


def _weighted_by_action(
    *, utility: FloatND, CE: FloatND, weights: FloatND, occupation: DiscreteAction
) -> FloatND:
    return utility + weights[occupation] * CE


def curved(*, utility: FloatND, CE: FloatND, weight: float, rho: float) -> FloatND:
    """A CES aggregator of the exponentials of its two terms."""
    return (
        jnp.log(
            (1.0 - weight) * jnp.exp(rho * utility) + weight * jnp.exp(rho * CE / 4.0)
        )
        / rho
    )


def _floored(*, utility: FloatND, CE: FloatND, weight: float, floor: float) -> FloatND:
    return jnp.maximum(utility, floor) + weight * CE


def _curved_by_age_and_state(
    *,
    utility: FloatND,
    CE: FloatND,
    weights: FloatND,
    last_occupation: DiscreteState,
    age: FloatND,
    period: IntND,
) -> FloatND:
    # a dot product with a parameter vector: every argument is one cell's scalar
    terms = jnp.stack([utility, CE, jnp.sqrt(age) / (1.0 + period)])
    return jnp.tanh(terms @ weights / 10.0) + 0.1 * weights[last_occupation]


def _curved_by_action(
    *, utility: FloatND, CE: FloatND, weight: float, consumption: ContinuousAction
) -> FloatND:
    return utility + weight * CE / (1.0 + 0.1 * consumption * jnp.abs(CE))


def _curved_by_tier(
    *, utility: FloatND, CE: FloatND, weights: FloatND, tier: IntND
) -> FloatND:
    return jnp.maximum(utility, 0.1) + weights[tier] * CE


def _patience(*, last_occupation: DiscreteState) -> FloatND:
    return jnp.asarray([0.95, 0.9, 0.8])[last_occupation]


def _tier(*, last_occupation: DiscreteState) -> IntND:
    return jnp.minimum(last_occupation, 1)


def _indifferent(*, utility: FloatND, CE: FloatND) -> FloatND:
    return jnp.zeros_like(utility + CE)


def _myopic(*, utility: FloatND, CE: FloatND) -> FloatND:
    return utility + 0.0 * CE


# Functions an aggregator of the same variant reads by name.
AGGREGATOR_FUNCTIONS: dict[str, dict[str, Callable[..., FloatND | IntND]]] = {
    "function": {"patience": _patience},
    "decoupled_function": {"patience": _patience},
    "curved_function": {"tier": _tier},
}

_WEIGHTS = jnp.asarray([0.95, 0.9, 0.8])

# A regime's `koopmans_aggregator` with the aggregator's parameters.
AGGREGATORS: dict[
    str,
    tuple[
        Callable[..., FloatND] | lcm.Phased | lcm.Decoupled, dict[str, UserParamsNode]
    ],
] = {
    # `utility + weight * CE`, the weight from every source an aggregator can read
    "param": (weighted, {"weight": 0.95}),
    "fixed_param": (weighted, {"weight": 0.95}),
    "two_params": (_present_biased, {"beta": 0.7, "weight": 0.95}),
    "undiscounted": (_undiscounted, {}),
    "function": (_weighted_by_function, {}),
    "age": (_weighted_by_age, {"weight": 0.95}),
    "state": (_weighted_by_state, {"weights": _WEIGHTS}),
    "action": (_weighted_by_action, {"weights": _WEIGHTS}),
    "phased": (
        lcm.Phased(solve=weighted, simulate=_present_biased),
        {"beta": 0.7, "weight": 0.95},
    ),
    # any other function of the two
    "curved": (curved, {"weight": 0.6, "rho": 0.5}),
    "floored": (_floored, {"weight": 0.95, "floor": 0.4}),
    "curved_age_state": (_curved_by_age_and_state, {"weights": _WEIGHTS}),
    "curved_action": (_curved_by_action, {"weight": 0.95}),
    "curved_function": (_curved_by_tier, {"weights": _WEIGHTS}),
    "curved_phased": (
        lcm.Phased(solve=curved, simulate=weighted),
        {"weight": 0.6, "rho": 0.5},
    ),
    # one function chooses, another is stored
    "decoupled": (
        lcm.Decoupled(objective=_present_biased, value=weighted),
        {"beta": 0.4, "weight": 0.95},
    ),
    "decoupled_phased": (
        lcm.Decoupled(
            objective=lcm.Phased(solve=weighted, simulate=_present_biased),
            value=weighted,
        ),
        {"beta": 0.4, "weight": 0.95},
    ),
    "decoupled_function": (
        lcm.Decoupled(objective=_weighted_by_function, value=weighted),
        {"weight": 0.95},
    ),
    "decoupled_myopic": (
        lcm.Decoupled(objective=_myopic, value=weighted),
        {"weight": 0.95},
    ),
    "decoupled_indifferent": (
        lcm.Decoupled(objective=_indifferent, value=weighted),
        {"weight": 0.95},
    ),
    "decoupled_curved": (
        lcm.Decoupled(objective=_present_biased, value=curved),
        {"beta": 0.4, "weight": 0.6, "rho": 0.5},
    ),
}


HALF_YEARS = AgeGrid(start=25, inclusive_stop=26, step="6M")


def _final_worth(*, wealth: ContinuousState) -> FloatND:
    return 0.1 * wealth


def _gift_by_age(*, age: float) -> frozendict[str, FloatND]:
    return frozendict({"gift": jnp.asarray([0.0, 1.0]) * (1.0 + age)})


def _gift_by_period(*, period: Period) -> frozendict[str, FloatND]:
    return frozendict({"gift": jnp.asarray([0.0, 1.0]) * (1.0 + period)})


def _even_odds() -> FloatND:
    return jnp.asarray([0.5, 0.5])


def _next_wealth_with_gift(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    windfall: frozendict[str, FloatND],
) -> ContinuousState:
    return wealth - consumption + windfall["gift"]


def timed_support_model(coordinate: str) -> ModelAndParams:
    """A wealth lottery whose support reads the `"age"` or the `"period"`.

    The ages are half years from 25 on, so an age never equals its period.
    """
    first, middle, _ = HALF_YEARS.exact_values
    windfall = JointTransition(
        support_size=2,
        support={"age": _gift_by_age, "period": _gift_by_period}[coordinate],
        probabilities=_even_odds,
        outputs={"wealth": _next_wealth_with_gift},
    )
    wealth = LinSpacedGrid(start=1.0, stop=10.0, n_points=6)
    model = Model(
        ages=HALF_YEARS,
        regimes={
            "alive": Regime(
                states={"wealth": wealth},
                actions={"consumption": CONSUMPTION},
                functions={"utility": _spending_flow},
                constraints={"affordable": _affordable},
                joint_transitions={
                    "alive": {"windfall": windfall},
                    "dead": {"windfall": windfall},
                },
            ),
            "dead": Regime(
                states={"wealth": wealth}, functions={"utility": _final_worth}
            ),
        },
        regime_id_class=RegimeId,
        initial_nodes={first: "alive"},
        edges={"alive": {"alive": first, "dead": middle}},
    )
    return model, {"discount_factor": 0.95}


@beartype
def _retire_at(*, age: FloatND, last_age: float | FloatND) -> ScalarInt:
    return jnp.where(age >= last_age, RegimeId.dead, RegimeId.alive)


def checked_regime_law_model() -> ModelAndParams:
    """Ages in half years, and a regime law that checks `age` is a float."""
    first, middle, _ = HALF_YEARS.exact_values
    wealth = LinSpacedGrid(start=1.0, stop=10.0, n_points=6)
    model = Model(
        ages=HALF_YEARS,
        regimes={
            "alive": Regime(
                states={"wealth": wealth},
                actions={"consumption": CONSUMPTION},
                state_transitions={"wealth": _wealth_after_spending},
                functions={"utility": _spending_flow},
                constraints={"affordable": _affordable},
            ),
            "dead": Regime(
                states={"wealth": wealth}, functions={"utility": _final_worth}
            ),
        },
        regime_id_class=RegimeId,
        initial_nodes={first: "alive"},
        edges={
            "alive": Transition(
                targets={"alive": (first,), "dead": (first, middle)},
                law=lcm.DeterministicTransition(func=_retire_at),
            )
        },
    )
    return model, {
        "discount_factor": 0.95,
        "edges": {"alive": {"last_age": float(middle)}},
    }


def _luck_and_offer(*, wealth: ContinuousState, eps: FloatND, offer: IntND) -> FloatND:
    return 1.0 + wealth + 0.3 * eps - 0.2 * offer


def float_and_code_shock_model() -> ModelAndParams:
    """A utility that sums a term in a normal shock and one in a shock's code."""
    model = Model(
        ages=AGES,
        regimes={
            "alive": Regime(
                states={"wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=3)},
                state_transitions={"wealth": lcm.fixed_transition("wealth")},
                functions={"utility": _luck_and_offer},
                shocks=("luck", "offers"),
            ),
            "dead": Regime(functions={"utility": _nothing}),
        },
        shocks={
            "luck": lcm_shocks.ShockGroup(
                shocks={"eps": lcm_shocks.Normal(mu=0.0, sigma=1.0)},
                nodes=lcm_shocks.Product(eps=lcm_shocks.GaussHermite(n=3)),
            ),
            "offers": lcm_shocks.ShockGroup(
                shocks={"offer": lcm_shocks.Discrete(categories=Work, probs=(0.4, 0.6))}
            ),
        },
        regime_id_class=RegimeId,
        initial_nodes={AGES.exact_values[0]: "alive"},
        edges=ALIVE_EDGES,
    )
    return model, {"discount_factor": 0.95}


@categorical(ordered=False)
class OfferRegimeId:
    first: ScalarInt
    second: ScalarInt
    dead: ScalarInt


def _nothing() -> FloatND:
    return jnp.asarray(0.0)


def _capped(*, wealth: ContinuousState, cap: FloatND) -> FloatND:
    return jnp.minimum(wealth, cap)


def _offer_odds(*, capped: FloatND) -> FloatND:
    return jnp.stack([1.0 - capped, capped], axis=-1)


def _u_first(*, work: DiscreteAction, offer_first: IntND) -> FloatND:
    return 1.0 * work * offer_first


def _u_second(*, work: DiscreteAction, offer_second: IntND) -> FloatND:
    return 2.0 * work * offer_second


def _u_both(
    *, work: DiscreteAction, offer_first: IntND, offer_second: IntND
) -> FloatND:
    return work * (1.0 * offer_first + 2.0 * offer_second)


def _u_first_and_cap(
    *, work: DiscreteAction, offer_first: IntND, capped: FloatND
) -> FloatND:
    return 1.0 * work * offer_first + capped


def shared_shock_parameter_model(readers: str) -> ModelAndParams:
    """Two shock groups whose laws read a parameter `cap` through one helper.

    `readers` is one of:
    - `"two_regimes"` ⇒ each regime draws one group
    - `"one_regime"` ⇒ the first regime draws both groups
    - `"utility"` ⇒ each regime draws one group, and the first regime's utility reads
      the helper too, with a `cap` of its own
    """
    utility = {
        "two_regimes": _u_first,
        "one_regime": _u_both,
        "utility": _u_first_and_cap,
    }[readers]

    def regime(*, utility: Callable[..., FloatND], shocks: tuple[str, ...]) -> Regime:
        return Regime(
            states={"wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=4)},
            state_transitions={"wealth": lcm.fixed_transition("wealth")},
            actions={"work": DiscreteGrid(category_class=Work)},
            shocks=shocks,
            functions={"utility": utility, "capped": _capped},
        )

    both = ("offers_first", "offers_second")
    model = Model(
        n_periods=2,
        regimes={
            "first": regime(
                utility=utility, shocks=both if readers == "one_regime" else both[:1]
            ),
            "second": regime(utility=_u_second, shocks=both[1:]),
            "dead": Regime(functions={"utility": _nothing}),
        },
        shocks={
            f"offers_{name}": lcm_shocks.ShockGroup(
                shocks={
                    f"offer_{name}": lcm_shocks.Discrete(
                        categories=Work, probs=_offer_odds
                    )
                }
            )
            for name in ("first", "second")
        },
        edges={
            name: {"dead": lcm.Periods(values=(0,))} for name in ("first", "second")
        },
        initial_nodes=lcm.InitialNodes(by_period={0: ("first", "second")}),
        regime_id_class=OfferRegimeId,
    )
    params: UserParams = {
        "discount_factor": 0.9,
        "offers_first": {"cap": 0.3},
        "offers_second": {"cap": 0.8},
    }
    if readers == "utility":
        params = {**params, "first": {"capped": {"cap": 0.6}}}
    return model, params
