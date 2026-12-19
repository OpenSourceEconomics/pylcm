"""A `Transition` with a per-target law reads its destinations off the law.

The destinations of a per-target law are the keys of its cells, plus the route
fallbacks of its gates; each destination's source ages are the ages whose case
names it, and a gate fallback's are those of its gated target. Supplying
`targets` as well is allowed, but only when it says the same thing.
"""

from collections.abc import Mapping

import jax.numpy as jnp
import pytest

from lcm import (
    AgeGrid,
    AgeRange,
    ByAge,
    ByPeriod,
    CollectiveUtility,
    Gate,
    LinSpacedGrid,
    MemberRoute,
    Model,
    Phased,
    ProjectedRegimeValue,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import ModelInitializationError, RegimeInitializationError
from lcm.regime import Regime
from lcm.transition import AgeCaseLaw, AgeSelector, ModelEdges, PhaseEdges
from lcm.typing import BoolND, ContinuousState, FloatND, RegimeName, ScalarInt

# Four ages: transitions happen out of ages 0, 1 and 2.
_AGES = AgeGrid(start=0, inclusive_stop=3, step="Y")

_WEALTH = LinSpacedGrid(start=0.0, stop=1.0, n_points=2)


@categorical(ordered=False)
class _RegimeId:
    alive: ScalarInt
    couple: ScalarInt
    retired: ScalarInt
    dead: ScalarInt


# Leave `alive` for one of the two terminal singleton regimes, half and half.
_EXIT_LAW = {
    "retired": StochasticTransition(func=lambda age: 0.5 * jnp.ones_like(age)),
    "dead": StochasticTransition(func=lambda age: 0.5 * jnp.ones_like(age)),
}


def test_per_target_law_without_targets_derives_each_destination_and_its_ages() -> None:
    """Each target is reached at exactly the ages whose case names it."""
    model = _model(
        Transition(
            law=ByAge(
                cases={
                    (0, 1): {
                        "alive": StochasticTransition(func=_survive),
                        "dead": StochasticTransition(func=_die),
                    },
                    2: {"dead": StochasticTransition(func=_certain)},
                }
            )
        )
    )
    assert dict(model.graph.edges.solve["alive"]) == {
        "alive": frozenset({0, 1}),
        "dead": frozenset({0, 1, 2}),
    }


def test_plain_per_target_law_reaches_its_targets_at_every_non_final_age() -> None:
    """A law with no age schedule names its targets out of every non-final age."""
    model = _model(Transition(law=_EXIT_LAW))
    assert dict(model.graph.edges.simulate["alive"]) == {
        "retired": frozenset({0, 1, 2}),
        "dead": frozenset({0, 1, 2}),
    }


def test_supplied_targets_equal_to_the_derived_ones_are_accepted() -> None:
    """Spelling out the derived destinations changes nothing."""
    model = _model(
        Transition(targets={"retired": (0, 1, 2), "dead": (0, 1, 2)}, law=_EXIT_LAW)
    )
    assert dict(model.graph.edges.solve["alive"]) == {
        "retired": frozenset({0, 1, 2}),
        "dead": frozenset({0, 1, 2}),
    }


@pytest.mark.parametrize(
    "targets",
    [
        pytest.param(
            {"retired": AgeRange(start=0), "dead": AgeRange(start=0)},
            id="open-ended-range",
        ),
        pytest.param({"retired": (0, 1, 2, 3), "dead": (0, 1, 2, 3)}, id="final-age"),
    ],
)
def test_supplied_targets_that_also_select_the_final_age_are_accepted(
    targets: Mapping[RegimeName, AgeSelector],
) -> None:
    """No transition leaves the final age, so selecting it changes no destination."""
    model = _model(Transition(targets=targets, law=_EXIT_LAW))
    assert dict(model.graph.edges.solve["alive"]) == {
        "retired": frozenset({0, 1, 2}),
        "dead": frozenset({0, 1, 2}),
    }


@pytest.mark.parametrize(
    "targets",
    [
        pytest.param({"retired": (0, 1, 2), "dead": (0, 1)}, id="fewer-ages"),
        pytest.param(
            {"retired": (0, 1, 2, 3), "dead": (0, 1, 3)},
            id="fewer-ages-beside-the-final-age",
        ),
        pytest.param({"retired": (0, 1, 2)}, id="missing-target"),
        pytest.param(
            {"retired": (0, 1, 2), "dead": (0, 1, 2), "alive": 0}, id="extra-target"
        ),
    ],
)
def test_supplied_targets_that_differ_from_the_derived_ones_are_refused(
    targets: Mapping[RegimeName, AgeSelector],
) -> None:
    """The error names both the supplied and the derived destinations."""
    with pytest.raises(
        ModelInitializationError, match=r"(?s)'alive'.*supplied.*derived"
    ):
        _model(Transition(targets=targets, law=_EXIT_LAW))


def test_age_schedule_names_each_target_at_the_ages_its_edge_fires() -> None:
    """A target active only from age 2 is named only by the case for age 1."""
    model = _model_with_edges(
        edges={
            "alive": Transition(law=_retirement_law("by-age")),
            "retired": {"dead": (2,)},
        }
    )
    assert dict(model.graph.edges.solve["alive"]) == {
        "alive": frozenset({0}),
        "retired": frozenset({1}),
        "dead": frozenset({0, 1}),
    }


@pytest.mark.parametrize(
    "case",
    [
        "source-active-at-fewer-ages",
        "target-active-from-a-later-age",
        "target-entered-before-it-is-active",
        "gate-fallback-at-fewer-ages",
    ],
)
def test_supplied_targets_narrower_than_the_law_are_refused(case: str) -> None:
    """A law with no age schedule names its targets out of every non-final age.

    Supplied targets that name fewer ages disagree with it, whether or not the
    edge could fire there; an age schedule says where each target is reached.
    """
    with pytest.raises(
        ModelInitializationError, match=r"(?s)'alive'.*supplied.*derived"
    ):
        _model_with_edges(edges=_narrowed_edges(case))


def test_law_over_all_targets_still_requires_targets() -> None:
    """A function returning a regime code names no target, so it needs `targets`."""
    with pytest.raises(RegimeInitializationError, match="targets"):
        Transition(law=_always_dead)


def test_gate_fallbacks_join_the_derived_targets_at_the_gated_ages() -> None:
    """A route's fallback regime is reached wherever its gated target is."""
    model = _model(
        Transition(
            law=ByAge(
                cases={
                    0: {
                        "couple": StochasticTransition(func=_survive),
                        "dead": StochasticTransition(func=_die),
                    },
                    (1, 2): {"dead": StochasticTransition(func=_certain)},
                }
            ),
            gates={"couple": _couple_gate()},
        )
    )
    assert dict(model.graph.edges.solve["alive"]) == {
        "couple": frozenset({0}),
        "dead": frozenset({0, 1, 2}),
        "alive": frozenset({0}),
    }


def test_gate_on_a_target_the_law_never_reaches_is_refused() -> None:
    """A gate belongs to a destination of its own `Transition`."""
    with pytest.raises(
        ModelInitializationError,
        match=(
            r"^'alive' declares a gate on 'couple', which its solve edges never "
            r"reach\. A gate belongs to a destination of its own `Transition`\.$"
        ),
    ):
        _model(
            Transition(
                law={"dead": StochasticTransition(func=_certain)},
                gates={"couple": _couple_gate()},
            )
        )


def test_gate_declared_in_one_phase_only_is_refused() -> None:
    """A target reached in both phases is gated in both or in neither."""
    law = {
        "couple": StochasticTransition(func=_survive),
        "dead": StochasticTransition(func=_die),
    }
    with pytest.raises(ModelInitializationError, match="'couple'"):
        _model(
            Phased(
                solve={"alive": Transition(law=law, gates={"couple": _couple_gate()})},
                simulate={"alive": Transition(law=law)},
            )
        )


def _model(alive_edges: Transition | Phased[PhaseEdges, PhaseEdges]) -> Model:
    """Build a four-regime model whose `alive` source has `alive_edges`."""
    return _model_with_edges(
        edges=alive_edges if isinstance(alive_edges, Phased) else {"alive": alive_edges}
    )


def _model_with_edges(*, edges: ModelEdges) -> Model:
    """Build the four-regime model with `edges`."""
    return Model(
        regimes={
            "alive": Regime(
                states={"wealth": _WEALTH},
                state_transitions={"wealth": _keep_wealth},
                functions={"utility": _utility},
            ),
            "couple": Regime(
                states={"wealth": _WEALTH},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _utility, "f": _utility}, tie_order=("f", "m")
                    )
                },
            ),
            "retired": Regime(
                states={"wealth": _WEALTH},
                state_transitions=(
                    {"wealth": _keep_wealth}
                    if isinstance(edges, Mapping) and "retired" in edges
                    else {}
                ),
                functions={"utility": _utility},
            ),
            "dead": Regime(states={"wealth": _WEALTH}, functions={"utility": _utility}),
        },
        ages=_AGES,
        regime_id_class=_RegimeId,
        initial_nodes={0: "alive"},
        edges=edges,
        enable_jit=False,
    )


def _narrowed_edges(case: str) -> dict[str, Transition | dict[str, tuple[int]]]:
    """Edges whose supplied targets name fewer ages than their plain law."""
    if case == "source-active-at-fewer-ages":
        return {
            "alive": Transition(
                targets={"retired": (0, 1), "dead": (0, 1)}, law=_EXIT_LAW
            )
        }
    if case == "gate-fallback-at-fewer-ages":
        return {
            "alive": Transition(
                targets={"couple": (0, 1), "dead": (0, 1), "retired": (0, 1)},
                law={
                    "couple": StochasticTransition(func=_survive),
                    "dead": StochasticTransition(func=_die),
                },
                gates={"couple": _couple_gate(fallback="retired")},
            )
        }
    retired_ages = (1,) if case == "target-active-from-a-later-age" else (0, 1)
    return {
        "alive": Transition(
            targets={"alive": (0,), "retired": retired_ages, "dead": (0, 1)},
            law=_retirement_law("plain"),
        ),
        "retired": {"dead": (2,)},
    }


def _retirement_law(form: str) -> dict[str, StochasticTransition] | ByAge:
    """A law out of `alive` that names `retired` from age 1 on.

    `"plain"` is one per-target mapping over every age; `"by-age"` names
    `alive` at age 0 and `retired` at age 1.
    """
    if form == "plain":
        return {
            "alive": StochasticTransition(func=_stay_young),
            "retired": StochasticTransition(func=_retire),
            "dead": StochasticTransition(func=_die),
        }
    return ByAge(
        cases={
            0: {
                "alive": StochasticTransition(func=_survive),
                "dead": StochasticTransition(func=_die),
            },
            1: {
                "retired": StochasticTransition(func=_survive),
                "dead": StochasticTransition(func=_die),
            },
        }
    )


def _couple_gate(fallback: str = "alive") -> Gate:
    """A gate into the couple that sends a single without wealth to `fallback`."""
    return Gate(
        predicate=_has_wealth,
        routes={
            "self": MemberRoute(
                target_member="f",
                fallback=ProjectedRegimeValue(
                    regime=fallback, projection={"wealth": _keep_wealth}
                ),
            )
        },
    )


def _has_wealth(wealth: ContinuousState) -> BoolND:
    return wealth > 0.0


def _keep_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _utility(wealth: ContinuousState) -> FloatND:
    return wealth


def _survive(age: FloatND) -> FloatND:
    return 0.5 * jnp.ones_like(age, dtype=float)


def _die(age: FloatND) -> FloatND:
    return 0.5 * jnp.ones_like(age, dtype=float)


def _stay_young(age: FloatND) -> FloatND:
    return jnp.where(age < 1, 0.5, 0.0)


def _retire(age: FloatND) -> FloatND:
    return jnp.where(age < 1, 0.0, 0.5)


def _certain(age: FloatND) -> FloatND:
    return jnp.ones_like(age, dtype=float)


def _always_dead() -> ScalarInt:
    return _RegimeId.dead


# A per-target law with a cell that is no law, as a caller might write it.
type _MistypedLaw = (
    Mapping[str, StochasticTransition | Phased | int | str | None] | Phased
)


@pytest.mark.parametrize(
    "law",
    [
        {"alive": StochasticTransition(func=_survive), "dead": 0},
        {"alive": StochasticTransition(func=_survive), "dead": "typo"},
        {
            "alive": StochasticTransition(func=_survive),
            "dead": Phased(solve=StochasticTransition(func=_die), simulate=0),
        },
        Phased(
            solve={"alive": StochasticTransition(func=_survive), "dead": 0},
            simulate={"alive": StochasticTransition(func=_survive)},
        ),
    ],
    ids=["int", "str", "phased-cell", "phased-law"],
)
def test_per_target_cell_that_is_no_law_is_refused_naming_the_target(
    law: _MistypedLaw,
) -> None:
    """Every target's cell is checked, not only the one beartype samples."""
    with pytest.raises(RegimeInitializationError, match=r"law.*\['dead'\]"):
        Transition(law=law)  # ty: ignore[invalid-argument-type]


def test_every_per_target_cell_that_is_no_law_is_named_whatever_the_order() -> None:
    """One refusal names each wrong target, and reads the same in either order."""
    cells = (
        ("retired", 1),
        ("alive", StochasticTransition(func=_survive)),
        ("dead", None),
    )
    messages = []
    for ordered in (cells, cells[::-1]):
        with pytest.raises(RegimeInitializationError) as error:
            Transition(law=dict(ordered))  # ty: ignore[invalid-argument-type]
        messages.append(str(error.value))
    assert messages[0] == messages[1]
    assert "['retired']" in messages[0]
    assert "['dead']" in messages[0]


@pytest.mark.parametrize(
    "case_law",
    [
        {
            "alive": StochasticTransition(func=_survive),
            "dead": Phased(solve=StochasticTransition(func=_die), simulate=0),
        },
        Phased(
            solve={"alive": StochasticTransition(func=_survive), "dead": 0},
            simulate={"alive": StochasticTransition(func=_survive)},
        ),
    ],
    ids=["phased-cell", "phased-law"],
)
def test_age_case_with_a_phase_side_that_is_no_law_is_refused(
    case_law: _MistypedLaw,
) -> None:
    """A `ByAge` case checks inside `Phased` too, naming the target."""
    with pytest.raises(RegimeInitializationError, match=r"\['dead'\]"):
        ByAge(cases={(0, 1): case_law})  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("law", "path"),
    [
        (Phased(solve=None, simulate="work"), r"`Transition\.law\.solve`"),
        (Phased(solve="work", simulate=None), r"`Transition\.law\.simulate`"),
    ],
)
def test_a_none_side_of_a_phased_law_is_refused_as_a_terminal_marker(
    *, law: Phased, path: str
) -> None:
    """A `None` side says what `None` means there, at its path."""
    with pytest.raises(
        RegimeInitializationError, match=rf"{path} is `None`(?s:.*)terminal"
    ):
        Transition(targets={"work": (60, 61)}, law=law)


@pytest.mark.parametrize("schedule", [ByAge, ByPeriod])
@pytest.mark.parametrize("branch", ["default", "law", "then", "mapped"])
@pytest.mark.parametrize("phase", ["solve", "simulate"])
def test_schedule_checks_every_target_before_storing_a_phased_law(
    *, schedule: type[ByAge], branch: str, phase: str
) -> None:
    """A bad destination is named with the branch and phase where it occurs."""
    good = {"alive": StochasticTransition(func=_survive)}
    bad = {**good, "dead": 0}
    invalid: Phased = Phased(
        solve=bad if phase == "solve" else good,
        simulate=bad if phase == "simulate" else good,
    )

    def replace_last(law: AgeCaseLaw) -> AgeCaseLaw:
        return invalid if law == "dead" else law

    def declare() -> None:
        if branch == "default":
            schedule(cases={0: "alive"}, default=invalid)
        else:
            law = invalid if branch == "law" else "alive"
            then = invalid if branch == "then" else "dead"
            original = (
                ByPeriod.until(stop_period_exclusive=3, law=law, then=then)
                if schedule is ByPeriod
                else ByAge.until(stop_age_exclusive=3, law=law, then=then)
            )
            if branch == "mapped":
                original.with_mapped_laws(func=replace_last)

    name = "then" if branch == "mapped" else branch
    with pytest.raises(
        RegimeInitializationError, match=rf"{name}.*\.{phase}\['dead'\]"
    ):
        declare()


def test_schedule_names_invalid_targets_on_both_branches_and_phases() -> None:
    good = {"alive": StochasticTransition(func=_survive)}
    law: Phased = Phased(solve={**good, "retired": 0}, simulate=good)
    then: Phased = Phased(solve=good, simulate={**good, "dead": 0})
    with pytest.raises(
        RegimeInitializationError,
        match=r"(?s)law.*\.solve\['retired'\].*then.*\.simulate\['dead'\]",
    ):
        ByAge.until(stop_age_exclusive=3, law=law, then=then)


def test_schedule_preserves_the_terminal_message_for_a_missing_phase() -> None:
    missing: Phased = Phased(solve="alive", simulate=None)
    with pytest.raises(RegimeInitializationError, match="marks a terminal regime"):
        ByAge(cases={0: "alive"}, default=missing)


class _CallableTable[T](dict[str, T]):
    def __call__(self) -> ScalarInt:
        return _RegimeId.dead


@pytest.mark.parametrize("valid_cells", [True, False])
def test_transition_refuses_callable_tables_even_with_valid_cells(
    *, valid_cells: bool
) -> None:
    table = _CallableTable[StochasticTransition | int](_EXIT_LAW)
    if not valid_cells:
        table["dead"] = 0
    with pytest.raises(RegimeInitializationError, match="callable mapping"):
        Transition(law=table)


@pytest.mark.parametrize("schedule", [ByAge, ByPeriod])
@pytest.mark.parametrize("phase", ["solve", "simulate"])
def test_schedule_refuses_a_callable_table_in_either_phase(
    *, schedule: type[ByAge], phase: str
) -> None:
    table = _CallableTable[StochasticTransition | int](_EXIT_LAW)
    law = Phased(
        solve=table if phase == "solve" else _EXIT_LAW,
        simulate=table if phase == "simulate" else _EXIT_LAW,
    )
    with pytest.raises(RegimeInitializationError, match="callable mapping"):
        schedule(cases={0: "alive"}, default=law)


def test_transition_accepts_a_function_or_a_table() -> None:
    function = Transition(targets={"dead": (0, 1)}, law=_always_dead)
    assert function.law is _always_dead
    assert Transition(law=_EXIT_LAW).law == _EXIT_LAW


def test_model_refuses_a_callable_edge_table() -> None:
    table = _CallableTable[AgeSelector]({"dead": (0, 1, 2)})
    with pytest.raises(RegimeInitializationError, match="callable mapping"):
        _model_with_edges(edges={"alive": table})
