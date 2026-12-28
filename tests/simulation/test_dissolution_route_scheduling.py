"""A household rerouted in a period still acts exactly once in that period.

A household without a feasible action in a gated target takes its gate's
dissolution route and acts in the fallback regime in the same period. Two
schedules have to hold for that:

- A fallback runs after every target it serves, whatever order the regimes are
  declared in, so any acyclic arrangement of targets and fallbacks simulates. Gates
  whose targets and fallbacks form a cycle within one period are refused when the
  model is built.
- A gate may name its own target as the fallback, at a projected state. A
  household landing where the gate closes, which here is where the target has no
  feasible action, then decides in the same regime at the projected state, and its
  period's row records that decision.
"""

from itertools import permutations
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    AgeGrid,
    ByAge,
    CollectiveUtility,
    DiscreteGrid,
    ExecutionConfig,
    Gate,
    IrregSpacedGrid,
    MemberRoute,
    Model,
    ProjectedRegimeValue,
    Regime,
    Transition,
    categorical,
)
from lcm.exceptions import ModelInitializationError, NoFeasibleActionError
from lcm.result import SimulationResult
from lcm.solver_api import SolutionResult
from lcm.transition import StochasticTransition
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    FloatND,
    ScalarInt,
    UserFunction,
)
from tests.simulation.test_dissolution_route_provenance import (
    RouteId,
    Work,
    build_chain_model,
    reference_action,
    simulate_chain,
)


@pytest.mark.parametrize("order", list(permutations(("source", "a", "b", "c"))))
def test_every_declaration_order_simulates_the_same_panel(
    *, order: tuple[str, ...]
) -> None:
    """`a` falls back to `b` and `b` to `c`; every landing is feasible."""
    model = build_chain_model(order=order, close_a=False, constrain_b=False)
    wages = np.array([3.0, 1.0, 2.0])
    expected = [
        (
            "b" if wage > 2.0 else "a",
            wage,
            reference_action(wage=wage, constrained=False),
        )
        for wage in wages
    ]
    result = simulate_chain(model=model, wages=wages, runtime_checks=True)
    panel = result.to_dataframe(use_categorical_codes=True)
    rows = panel.loc[panel["period"] == 1].sort_values("agent_id")
    assert (
        list(zip(rows["regime_name"], rows["wage"], rows["work"], strict=True))
        == expected
    )


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    "order", [("c", "b", "source", "a"), ("source", "b", "a", "c")]
)
def test_a_fallback_declared_first_still_receives_its_rerouted_rows(
    *, order: tuple[str, ...], enable_jit: bool
) -> None:
    """`b` is declared before `a`; an empty landing in `b` acts in `c`."""
    model = build_chain_model(
        order=order, close_a=False, constrain_b=True, enable_jit=enable_jit
    )
    wages = np.array([1.0, 2.25, 3.0])
    result = simulate_chain(model=model, wages=wages, runtime_checks=True)
    panel = result.to_dataframe(use_categorical_codes=True)
    rows = panel.loc[panel["period"] == 1].sort_values("agent_id")
    assert list(zip(rows["regime_name"], rows["wage"], strict=True)) == [
        ("a", 1.0),
        ("c", 2.25),
        ("b", 3.0),
    ]


@categorical(ordered=False)
class BFirstRouteId:
    source: ScalarInt
    b: ScalarInt
    a: ScalarInt
    c: ScalarInt


@pytest.mark.parametrize("constrain_b", [False, True])
@pytest.mark.parametrize(
    ("regime_id_class", "in_id_order"),
    [(RouteId, "'a', 'b'"), (BFirstRouteId, "'b', 'a'")],
    ids=["a-before-b", "b-before-a"],
)
def test_gates_falling_back_to_each_other_in_one_period_are_refused_at_build(
    *,
    regime_id_class: type[RouteId | BFirstRouteId],
    in_id_order: str,
    constrain_b: bool,
) -> None:
    """`a` falls back to `b` and `b` to `a`, both landing at age 1: no order works.

    Both regime-id orders are refused with the same message, which names the
    regimes in id order, whether or not any landing would be rerouted.
    """
    with pytest.raises(ModelInitializationError) as refusal:
        build_chain_model(
            order=("source", "a", "b", "c"),
            regime_id_class=regime_id_class,
            close_a=False,
            constrain_b=constrain_b,
            b_fallback="a",
        )
    assert str(refusal.value).startswith(
        f"The gates into {in_id_order} fall back to one another in a cycle at age 1."
    )


def test_a_gate_falling_back_to_its_own_target_is_not_a_cycle() -> None:
    """`a` falls back to `b`, and `b` to `b` itself, both landing at age 1.

    The self-fallback decides again inside `b`, so it imposes no order and the
    model builds and simulates.
    """
    model = build_chain_model(
        order=("source", "a", "b", "c"),
        close_a=False,
        constrain_b=False,
        b_fallback="b",
    )
    result = simulate_chain(
        model=model, wages=np.array([1.0, 3.0]), runtime_checks=True
    )
    panel = result.to_dataframe(use_categorical_codes=True)
    rows = panel.loc[panel["period"] == 1].sort_values("agent_id")
    assert list(zip(rows["regime_name"], rows["wage"], strict=True)) == [
        ("a", 1.0),
        ("b", 3.0),
    ]


@categorical(ordered=False)
class SelfRouteId:
    source: ScalarInt
    a: ScalarInt


def _source_utility(*, wage: ContinuousState) -> FloatND:
    return wage


def _utility(*, wage: ContinuousState, work: DiscreteAction) -> FloatND:
    return wage + work


def _identity(*, wage: ContinuousState) -> ContinuousState:
    return wage


def _project_to_three(*, wage: ContinuousState) -> ContinuousState:
    return 3.0 + 0.0 * wage


def _feasible(*, wage: ContinuousState) -> BoolND:
    return (wage - 2.0) ** 2 > 0.5


def _feasible_below_the_middle(*, wage: ContinuousState) -> BoolND:
    return wage < 1.5


def _certain(*, wage: ContinuousState) -> FloatND:
    return 1.0 + 0.0 * wage


def _project_to_four(*, wage: ContinuousState) -> ContinuousState:
    return 4.0 + 0.0 * wage


def _feasible_at_the_clipped_top(*, wage: ContinuousState) -> BoolND:
    """Feasible at wages 1 and 3, empty at 2 and beyond 3.5."""
    return ((wage - 2.0) ** 2 > 0.5) & (wage < 3.5)


def _self_route_model(
    *,
    enable_jit: bool,
    feasible: UserFunction = _feasible,
    projection: UserFunction = _project_to_three,
    off_grid: Literal["extrapolate", "clip_state"] = "extrapolate",
) -> Model:
    """The gate into `a` closes where `a` is empty and falls back to `a` itself.

    The gate reads the same state-only restriction as `a`'s constraint, so it
    closes exactly where `a` has no feasible action, and the route projects the
    wage to 3 (or to `projection`).
    """
    route = MemberRoute(
        target_member="f",
        fallback=ProjectedRegimeValue(
            regime="a", member="f", projection={"wage": projection}
        ),
    )
    gates = {"a": Gate(predicate=feasible, routes={"only": route})}
    grid = IrregSpacedGrid(points=np.array([1.0, 2.0, 3.0]))
    a_grid = IrregSpacedGrid(points=np.array([1.0, 2.0, 3.0]), off_grid=off_grid)
    return Model(
        regimes={
            "source": Regime(
                states={"wage": grid},
                state_transitions={"wage": _identity},
                functions={"utility": _source_utility},
            ),
            "a": Regime(
                states={"wage": a_grid},
                actions={"work": DiscreteGrid(category_class=Work)},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _utility, "f": _utility}, tie_order=("f", "m")
                    )
                },
                constraints={"feasible": feasible},
            ),
        },
        edges={
            "source": Transition(
                law=ByAge(cases={0: {"a": StochasticTransition(func=_certain)}}),
                gates=gates,
            )
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        initial_nodes={0: "source"},
        regime_id_class=SelfRouteId,
        enable_jit=enable_jit,
    )


_SELF_PARAMS = {"source": {"koopmans_aggregator": {"discount_factor": 1.0}}, "a": {}}


def _simulate_self_route(
    *, model: Model, runtime_checks: bool
) -> tuple[SolutionResult, SimulationResult]:
    solution = model.solve(params=_SELF_PARAMS, log_level="off")
    result = model.simulate(
        params=_SELF_PARAMS,
        solution=solution,
        initial_conditions={
            "wage": jnp.asarray([1.0, 2.0, 3.0]),
            "age": jnp.zeros(3),
            "regime_id": jnp.full(3, model.regime_names_to_ids["source"], jnp.int32),
        },
        seed=0,
        log_level="off",
        runtime_checks=runtime_checks,
    )
    return solution, result


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("runtime_checks", [False, True])
def test_a_self_route_decides_again_at_its_projected_state(
    *, enable_jit: bool, runtime_checks: bool
) -> None:
    """Wage 2 is empty in `a`; projected to 3 it works, as wages 1 and 3 do."""
    _, result = _simulate_self_route(
        model=_self_route_model(enable_jit=enable_jit), runtime_checks=runtime_checks
    )
    expected = [
        ("a", wage, reference_action(wage=wage, constrained=True))
        for wage in (1.0, 3.0, 3.0)
    ]
    panel = result.to_dataframe(use_categorical_codes=True)
    rows = panel.loc[panel["period"] == 1].sort_values("agent_id")
    assert rows["agent_id"].tolist() == [0, 1, 2]
    assert (
        list(zip(rows["regime_name"], rows["wage"], rows["work"], strict=True))
        == expected
    )


def test_a_self_route_that_is_empty_again_raises() -> None:
    """The route is taken once: an empty projected state has nowhere to go."""
    assert reference_action(wage=3.0, constrained=False) is not None
    model = _self_route_model(enable_jit=True, feasible=_feasible_below_the_middle)
    with pytest.raises(NoFeasibleActionError, match=r"'a', period 1"):
        _simulate_self_route(model=model, runtime_checks=False)


def test_a_self_route_decides_again_at_its_clipped_projected_state() -> None:
    """Wage 2 is empty; its route projects to 4, which `a` clips to 3.

    `a` is empty beyond 3.5, so only a redecision at the clipped state finds an
    action; one at the raw projection would refuse the household.
    """
    model = _self_route_model(
        enable_jit=True,
        feasible=_feasible_at_the_clipped_top,
        projection=_project_to_four,
        off_grid="clip_state",
    )
    _, result = _simulate_self_route(model=model, runtime_checks=True)
    panel = result.to_dataframe(use_categorical_codes=True)
    rows = panel.loc[panel["period"] == 1].sort_values("agent_id")
    expected = [
        ("a", wage, reference_action(wage=wage, constrained=True))
        for wage in (1.0, 3.0, 3.0)
    ]
    assert (
        list(zip(rows["regime_name"], rows["wage"], rows["work"], strict=True))
        == expected
    )


def _open(*, wage: ContinuousState) -> BoolND:
    return wage >= 0.0


def _gate_into_fallback(fallback: str) -> Gate:
    return Gate(
        predicate=_open,
        routes={
            "only": MemberRoute(
                fallback=ProjectedRegimeValue(
                    regime=fallback, projection={"wage": _identity}
                )
            )
        },
    )


def _gates_landing_in_different_periods_model(
    *,
    regime_id_class: type[RouteId | BFirstRouteId],
    execution_config: ExecutionConfig = ExecutionConfig(),  # noqa: B008
) -> Model:
    """The gate into `a` lands at period 1 only, the gate into `b` at period 2 only.

    `a` falls back to `b` and `b` to `a`, but no single period carries both gates,
    so no period's targets and fallbacks form a cycle.
    """
    grid = IrregSpacedGrid(points=np.array([1.0, 3.0]))
    work = {"work": DiscreteGrid(category_class=Work)}
    return Model(
        regimes={
            "source": Regime(
                states={"wage": grid},
                state_transitions={"wage": _identity},
                functions={"utility": _source_utility},
            ),
            "a": Regime(
                states={"wage": grid}, actions=work, functions={"utility": _utility}
            ),
            "b": Regime(
                states={"wage": grid},
                actions=work,
                functions={"utility": _utility},
                constraints={"feasible": _feasible},
            ),
            "c": Regime(
                states={"wage": grid}, actions=work, functions={"utility": _utility}
            ),
        },
        edges={
            "source": Transition(
                law=ByAge(
                    cases={
                        0: {"a": StochasticTransition(func=_certain)},
                        1: {"b": StochasticTransition(func=_certain)},
                    }
                ),
                gates={"a": _gate_into_fallback("b"), "b": _gate_into_fallback("a")},
            )
        },
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        initial_nodes={0: "source", 1: "source"},
        regime_id_class=regime_id_class,
        execution_config=execution_config,
    )


@pytest.mark.parametrize(
    "regime_id_class", [RouteId, BFirstRouteId], ids=["a-before-b", "b-before-a"]
)
def test_gates_landing_in_different_periods_are_not_a_cycle(
    *, regime_id_class: type[RouteId | BFirstRouteId]
) -> None:
    """An empty landing in `b` at period 2 acts in `a`, whatever the regime ids.

    Only the gate into `b` lands at period 2, so `b` runs before its fallback `a`
    there, and the household is not refused for a cycle that no period has.
    """
    model = _gates_landing_in_different_periods_model(regime_id_class=regime_id_class)
    params = {
        name: {"koopmans_aggregator": {"discount_factor": 1.0}}
        if name == "source"
        else {}
        for name in model.regime_names_to_ids
    }
    result = model.simulate(
        params=params,
        solution=model.solve(params=params, log_level="off"),
        initial_conditions={
            "wage": jnp.asarray([2.25]),
            "age": jnp.ones(1),
            "regime_id": jnp.full(1, model.regime_names_to_ids["source"], jnp.int32),
        },
        seed=0,
        log_level="off",
        runtime_checks=True,
    )
    panel = result.to_dataframe(use_categorical_codes=True)
    rows = panel.loc[panel["period"] == 2]
    assert list(zip(rows["regime_name"], rows["wage"], rows["work"], strict=True)) == [
        ("a", 2.25, reference_action(wage=2.25, constrained=False))
    ]


@categorical(ordered=False)
class LoopId:
    source: ScalarInt
    a: ScalarInt
    b: ScalarInt
    c: ScalarInt
    d: ScalarInt


def _quarter(*, wage: ContinuousState) -> FloatND:
    return 0.25 + 0.0 * wage


def _gate_loop_model(*, fallbacks: tuple[tuple[str, str], ...]) -> Model:
    """`source` reaches `a` to `d` at age 0; each gate target falls back as given."""
    grid = IrregSpacedGrid(points=np.array([1.0, 3.0]))
    targets = ("a", "b", "c", "d")
    return Model(
        regimes={
            "source": Regime(
                states={"wage": grid},
                state_transitions={"wage": _identity},
                functions={"utility": _source_utility},
            ),
            **{
                name: Regime(
                    states={"wage": grid},
                    actions={"work": DiscreteGrid(category_class=Work)},
                    functions={"utility": _utility},
                )
                for name in targets
            },
        },
        edges={
            "source": Transition(
                law=ByAge(
                    cases={
                        0: {
                            name: StochasticTransition(func=_quarter)
                            for name in targets
                        }
                    }
                ),
                gates={
                    target: _gate_into_fallback(fallback)
                    for target, fallback in fallbacks
                },
            )
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        initial_nodes={0: "source"},
        regime_id_class=LoopId,
    )


def test_a_three_regime_loop_is_refused_at_build() -> None:
    """`a` falls back to `b`, `b` to `c` and `c` to `a`, all landing at age 1."""
    with pytest.raises(
        ModelInitializationError,
        match=r"^The gates into 'a', 'b', 'c' fall back to one another in a cycle "
        r"at age 1\.",
    ):
        _gate_loop_model(fallbacks=(("c", "a"), ("a", "b"), ("b", "c")))


def test_every_cycle_of_a_model_is_named_in_one_refusal() -> None:
    """`a` and `b` form one cycle, `c` and `d` another; both are named, by id."""
    with pytest.raises(ModelInitializationError) as refusal:
        _gate_loop_model(fallbacks=(("d", "c"), ("c", "d"), ("b", "a"), ("a", "b")))
    message = str(refusal.value)
    first = message.index("The gates into 'a', 'b' fall back")
    second = message.index("The gates into 'c', 'd' fall back")
    assert first < second


def test_an_acyclic_set_of_gates_in_one_period_builds() -> None:
    """A chain `a` to `b` to `c` to `d` in one period is no cycle."""
    _gate_loop_model(fallbacks=(("c", "d"), ("a", "b"), ("b", "c")))
