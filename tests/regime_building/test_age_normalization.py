"""Model-level age normalization: build-time resolution of age markers.

`normalize_age_specialization` is the single early boundary that resolves every
`AgeSpecializedFunction` / `AgeSpecializedGrid` into concrete build-time objects.
These tests pin the contract the downstream pipeline relies on:

- every factory is called exactly once per active period (never at inactive ages,
  never twice for a marker broadcast to both phases);
- the representative objects come from the first active period;
- no public marker survives into the representative regime or the phase specs;
- a regime active at no age, or a grid marker with runtime-supplied points, is
  rejected loudly.
"""

from collections.abc import Hashable

import jax.numpy as jnp
import pytest

from _lcm.regime_building.age_normalization import (
    AgeNormalizationResult,
    PeriodizedUserFunction,
    _function_markers,
    normalize_age_specialization,
)
from _lcm.regime_building.finalize import finalize_regimes
from _lcm.regime_building.phases import normalize_all_regime_phases
from lcm import (
    IrregSpacedGrid,
    LinearAggregator,
    LinearExpectation,
    LinSpacedGrid,
    NormalIIDProcess,
    Phased,
    fixed_transition,
)
from lcm.ages import AgeGrid
from lcm.exceptions import RegimeInitializationError
from lcm.regime import Regime as UserRegime
from lcm.transition import AgeSpecializedFunction, AgeSpecializedGrid
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    Float1D,
    RegimeName,
    ScalarInt,
    UserFunction,
)
from tests.conftest import bind_laws


def _ages() -> AgeGrid:
    # Ages 20..24 -> periods 0..4.
    return AgeGrid(start=20, inclusive_stop=24, step="Y")


def _utility(*, consumption: float, extra: float) -> float:
    return consumption + extra


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _next_regime(age: float) -> ScalarInt:  # noqa: ARG001
    return jnp.asarray(0, dtype=jnp.int32)


def _normalized(
    *,
    regimes: dict[str, UserRegime],
    ages: AgeGrid,
    coverage: dict[str, tuple[int, ...]] | None = None,
) -> tuple[frozendict[RegimeName, UserRegime], AgeNormalizationResult]:
    """Normalize `regimes`; each is solved at every period unless `coverage` says.

    `"work"` moves to regime code 0 every period; `"dead"` is terminal.
    """
    declared = {"work": _next_regime, "dead": None}
    laws = bind_laws({name: declared[name] for name in regimes})
    finalized = finalize_regimes(
        user_regimes=frozendict(regimes),
        laws=laws,
        derived_categoricals=frozendict(),
        koopmans_aggregator=LinearAggregator(),
        certainty_equivalent=LinearExpectation(),
    )
    phased = normalize_all_regime_phases(user_regimes=finalized, laws=laws)
    active_periods_by_regime = {
        regime_name: tuple(range(ages.n_periods)) for regime_name in finalized
    } | dict(coverage or {})
    return finalized, normalize_age_specialization(
        user_regimes=finalized,
        phased_specs=phased,
        ages=ages,
        active_periods_by_regime=frozendict(active_periods_by_regime),
    )


def _dead() -> UserRegime:
    return UserRegime(functions={"utility": lambda: 0.0})


def test_no_markers_passes_through_unchanged() -> None:
    """A model with no age markers normalizes to exactly its input, schedule None."""
    alive = UserRegime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={"utility": lambda consumption: consumption},
        state_transitions={"wealth": _next_wealth},
    )
    finalized, result = _normalized(
        regimes={"work": alive, "dead": _dead()}, ages=_ages()
    )

    assert result.grid_schedule is None
    assert result.representative_user_regimes["work"] is finalized["work"]


def test_grid_builder_called_once_per_covered_period() -> None:
    """The grid factory runs exactly once per covered age, never at uncovered ages."""
    calls: list[float] = []

    def build(age: float) -> LinSpacedGrid:
        calls.append(age)
        return LinSpacedGrid(start=float(age), stop=float(age) + 10.0, n_points=5)

    alive = UserRegime(
        states={
            "wealth": AgeSpecializedGrid(build=build, signature=lambda age: age),
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={"utility": lambda consumption: consumption},
        state_transitions={"wealth": _next_wealth},
    )
    _, result = _normalized(
        regimes={"work": alive, "dead": _dead()},
        ages=_ages(),
        coverage={"work": (0, 2)},
    )

    assert sorted(calls) == [20, 22]
    # A grid marker was declared, so the normalization built a schedule.
    assert tuple(sorted(result.grid_schedule.by_period)) == (0, 2)  # ty: ignore[missing-union-attribute]
    assert result.grid_schedule.specialized_states_by_regime["work"] == frozenset(  # ty: ignore[missing-union-attribute]
        {"wealth"}
    )


def test_function_builder_called_once_per_covered_period() -> None:
    """A broadcast function marker builds once per covered age, not once per phase."""
    calls: list[float] = []

    def build(age: float) -> UserFunction:
        calls.append(age)
        return lambda consumption: consumption + age

    alive = UserRegime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={
            "utility": AgeSpecializedFunction(build=build, signature=lambda age: age),
        },
        state_transitions={"wealth": _next_wealth},
    )
    _, result = _normalized(
        regimes={"work": alive, "dead": _dead()},
        ages=_ages(),
        coverage={"work": (0, 2)},
    )

    # Broadcast to solve AND simulate, yet built once per active age (2), not 4x.
    assert sorted(calls) == [20, 22]
    spec = result.phased_specs["work"]
    for phase in ("solution", "simulation"):
        func = getattr(spec, phase).functions["utility"]
        assert isinstance(func, PeriodizedUserFunction)
        assert tuple(sorted(func.concrete_by_period)) == (0, 2)


def test_representative_objects_come_from_first_covered_period() -> None:
    """Representative function/grid are the first-covered-period concrete objects."""

    def build_grid(age: float) -> LinSpacedGrid:
        return LinSpacedGrid(start=float(age), stop=float(age) + 10.0, n_points=5)

    alive = UserRegime(
        states={
            "wealth": AgeSpecializedGrid(build=build_grid, signature=lambda age: age),
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={"utility": lambda consumption: consumption},
        state_transitions={"wealth": _next_wealth},
    )
    _, result = _normalized(
        regimes={"work": alive, "dead": _dead()},
        ages=_ages(),
        coverage={"work": (1, 3)},
    )

    rep_grid = result.representative_user_regimes["work"].states["wealth"]
    assert not isinstance(rep_grid, AgeSpecializedGrid)
    # The resolved representative grid is a `LinSpacedGrid`.
    # First active age is 21 -> start == 21.
    assert float(rep_grid.start) == 21.0  # ty: ignore[missing-attribute]


def test_no_public_markers_remain_after_normalization() -> None:
    """Neither the representative regime nor the phase specs keep public markers."""
    alive = UserRegime(
        states={
            "wealth": AgeSpecializedGrid(
                build=lambda age: LinSpacedGrid(
                    start=float(age), stop=float(age) + 10.0, n_points=5
                ),
                signature=lambda age: age,
            ),
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={
            "utility": AgeSpecializedFunction(
                build=lambda age: lambda consumption: consumption + age,
                signature=lambda age: age,
            ),
        },
        state_transitions={"wealth": _next_wealth},
    )
    _, result = _normalized(
        regimes={"work": alive, "dead": _dead()},
        ages=_ages(),
        coverage={"work": (0, 2)},
    )

    rep = result.representative_user_regimes["work"]
    assert not any(
        isinstance(v, AgeSpecializedFunction) for v in rep.functions.values()
    )
    assert not any(isinstance(v, AgeSpecializedGrid) for v in rep.states.values())
    for phase in ("solution", "simulation"):
        slice_ = getattr(result.phased_specs["work"], phase)
        assert not any(
            isinstance(v, AgeSpecializedGrid) for v in slice_.grid_states.values()
        )
        assert not any(
            isinstance(v, AgeSpecializedFunction) for v in slice_.functions.values()
        )


def test_function_marker_build_receives_float_age_on_integer_age_grid() -> None:
    """`build(age)`/`signature(age)` always see a `float`, even on a whole-year grid.

    `AgeGrid.period_to_age` returns a Python `int` for a whole-year grid, but the
    `AgeSpecializedFunction`/`AgeSpecializedGrid` contract is typed
    `Callable[[float], ...]`. Every resolution site must cast to `float` before
    calling the user's factory, so the same age is never seen as two different
    Python types across call sites.
    """
    age_types: list[type[int | float]] = []

    def build(age: float) -> UserFunction:
        age_types.append(type(age))
        return lambda consumption: consumption + age

    def signature(age: float) -> float:
        age_types.append(type(age))
        return age

    alive = UserRegime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={
            "utility": AgeSpecializedFunction(build=build, signature=signature),
        },
        state_transitions={"wealth": _next_wealth},
    )
    _normalized(regimes={"work": alive, "dead": _dead()}, ages=_ages())

    assert age_types
    assert all(t is float for t in age_types)


def test_grid_marker_build_receives_float_age_on_integer_age_grid() -> None:
    """`AgeSpecializedGrid.build(age)`/`signature(age)` always see a `float`."""
    age_types: list[type[int | float]] = []

    def build(age: float) -> LinSpacedGrid:
        age_types.append(type(age))
        return LinSpacedGrid(start=float(age), stop=float(age) + 10.0, n_points=5)

    def signature(age: float) -> float:
        age_types.append(type(age))
        return age

    alive = UserRegime(
        states={"wealth": AgeSpecializedGrid(build=build, signature=signature)},
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={"utility": lambda consumption: consumption},
        state_transitions={"wealth": _next_wealth},
    )
    _normalized(regimes={"work": alive, "dead": _dead()}, ages=_ages())

    assert age_types
    assert all(t is float for t in age_types)


def test_function_marker_with_varying_parameter_names_is_rejected() -> None:
    """`AgeSpecializedFunction.build(age)` closures must share one parameter set.

    A later period's closure gaining or dropping a parameter compared to the
    representative (first-active) period's closure would leave that parameter
    dangling and unwired at qname-renaming time, so it is rejected at model-build
    time rather than surfacing as a confusing missing-argument error at solve().
    """

    def build(age: float) -> UserFunction:
        if age < 22:
            return lambda consumption: consumption
        return lambda consumption, region=0.0: consumption + region

    alive = UserRegime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={
            "utility": AgeSpecializedFunction(build=build, signature=lambda age: age),
        },
        state_transitions={"wealth": _next_wealth},
    )
    with pytest.raises(RegimeInitializationError, match="parameter"):
        _normalized(regimes={"work": alive, "dead": _dead()}, ages=_ages())


def test_age_specialized_function_in_carried_state_solve_is_resolved() -> None:
    """An `AgeSpecializedFunction` inside a carried state's `Phased.solve` resolves.

    A carried state's solve-phase imputation is a first-class regime function
    elsewhere in the pipeline (params template, DAG discovery), so an age-specialized
    marker placed there must be detected and periodized like any other function
    marker -- not silently pass through unresolved because marker-detection only
    scans `functions`/`constraints`.
    """
    calls: list[float] = []

    def build(age: float) -> UserFunction:
        calls.append(age)
        return lambda aime: aime * 0.1 + age

    alive = UserRegime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=5),
            "aime": LinSpacedGrid(start=1.0, stop=50.0, n_points=5),
            "pension_wealth": Phased(
                solve=AgeSpecializedFunction(build=build, signature=lambda age: age),
                simulate=LinSpacedGrid(start=0.0, stop=20.0, n_points=4),
            ),
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={"utility": lambda consumption: consumption},
        state_transitions={
            "wealth": _next_wealth,
            "aime": lambda aime: aime,
            "pension_wealth": lambda pension_wealth: pension_wealth,
        },
    )
    _, result = _normalized(
        regimes={"work": alive, "dead": _dead()},
        ages=_ages(),
        coverage={"work": (0, 2)},
    )

    # Built once per active age, not left as an unresolved factory.
    assert sorted(calls) == [20, 22]
    rep_state = result.representative_user_regimes["work"].states["pension_wealth"]
    assert isinstance(rep_state, Phased)
    assert not isinstance(rep_state.solve, AgeSpecializedFunction)
    # Solve-phase: pension_wealth is the periodized imputation, not a grid axis.
    solve_func = result.phased_specs["work"].solution.functions["pension_wealth"]
    assert isinstance(solve_func, PeriodizedUserFunction)
    assert tuple(sorted(solve_func.concrete_by_period)) == (0, 2)
    # Simulate-phase: pension_wealth is a genuine grid state, not a function.
    assert "pension_wealth" not in result.phased_specs["work"].simulation.functions
    assert "pension_wealth" in result.phased_specs["work"].simulation.grid_states


def test_grid_marker_resolution_calls_to_jax_once_per_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_resolve_grid_marker` must not call a grid's `to_jax()` twice per period.

    `to_jax()` has no caching at any level; a custom `ContinuousGrid` whose
    `to_jax()` does real work (e.g. loading calibration data) would otherwise pay
    for it twice per active period for no benefit.
    """
    calls: list[None] = []
    original_to_jax = LinSpacedGrid.to_jax

    def counting_to_jax(self: LinSpacedGrid) -> Float1D:
        calls.append(None)
        return original_to_jax(self)

    monkeypatch.setattr(LinSpacedGrid, "to_jax", counting_to_jax)

    alive = UserRegime(
        states={
            "wealth": AgeSpecializedGrid(
                build=lambda age: LinSpacedGrid(
                    start=float(age), stop=float(age) + 10.0, n_points=5
                ),
                signature=lambda age: age,
            ),
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={"utility": lambda consumption: consumption},
        state_transitions={"wealth": _next_wealth},
    )
    _normalized(
        regimes={"work": alive, "dead": _dead()},
        ages=_ages(),
        coverage={"work": (0, 2)},
    )

    assert len(calls) == 2


def test_age_specialized_process_state_grid_is_rejected() -> None:
    """`AgeSpecializedGrid.build(age)` resolving to a stochastic process is rejected.

    v1 only supports age-varying continuous states, not process states: a process
    state's intrinsic transition wiring is resolved once at the representative age,
    so an age-varying process would silently freeze its transition kernel while its
    axis nodes kept varying per period.
    """
    alive = UserRegime(
        states={
            "shock": AgeSpecializedGrid(
                build=lambda age: NormalIIDProcess(
                    n_points=5,
                    gauss_hermite=False,
                    mu=0.0,
                    sigma=0.1 + age * 0.01,
                    n_std=2.0,
                ),
                signature=lambda age: age,
            ),
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={"utility": lambda consumption: consumption},
        state_transitions={"shock": fixed_transition("shock")},
    )
    with pytest.raises(RegimeInitializationError, match="process"):
        _normalized(regimes={"work": alive, "dead": _dead()}, ages=_ages())


def test_age_specialized_runtime_points_grid_is_rejected() -> None:
    """A grid marker resolving to runtime-supplied points is rejected."""
    alive = UserRegime(
        states={
            "wealth": AgeSpecializedGrid(
                build=lambda age: IrregSpacedGrid(n_points=5, points=None),  # noqa: ARG005
                signature=lambda age: age,
            ),
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={"utility": lambda consumption: consumption},
        state_transitions={"wealth": _next_wealth},
    )
    with pytest.raises(RegimeInitializationError, match="supplied at"):
        _normalized(regimes={"work": alive, "dead": _dead()}, ages=_ages())


def _grid_signatures_by_period(
    grid: AgeSpecializedGrid,
) -> dict[int, Hashable]:
    """Normalize a one-state model on `grid`; return each period's grid key."""
    alive = UserRegime(
        states={"wealth": grid},
        actions={"consumption": LinSpacedGrid(start=1.0, stop=5.0, n_points=4)},
        functions={"utility": lambda consumption: consumption},
        state_transitions={"wealth": _next_wealth},
    )
    _, result = _normalized(regimes={"work": alive, "dead": _dead()}, ages=_ages())
    # A grid marker was declared, so the normalization built a schedule.
    schedule = result.grid_schedule
    return {
        period: schedule.grid_signature(period=period, regime_name="work")  # ty: ignore[missing-union-attribute]
        for period in sorted(schedule.by_period)  # ty: ignore[missing-union-attribute]
    }


def _floor_steps_at_22(age: float) -> float:
    return 0.0 if age < 22 else 1.0


def _stepped_floor_grid(age: float) -> LinSpacedGrid:
    return LinSpacedGrid(start=_floor_steps_at_22(age), stop=10.0, n_points=5)


def _distinct_signature_groups(signatures: dict[int, Hashable]) -> list[list[int]]:
    groups: dict[Hashable, list[int]] = {}
    for period, signature in signatures.items():
        groups.setdefault(signature, []).append(period)
    return sorted(groups.values())


@pytest.mark.parametrize(
    ("grid", "expected_groups"),
    [
        pytest.param(
            AgeSpecializedGrid(build=_stepped_floor_grid),
            [[0, 1], [2, 3, 4]],
            id="default-key-groups-equal-grids",
        ),
        pytest.param(
            AgeSpecializedGrid(
                build=lambda _age: LinSpacedGrid(start=0.0, stop=10.0, n_points=5)
            ),
            [[0, 1, 2, 3, 4]],
            id="default-key-age-invariant-grid-is-one-group",
        ),
        pytest.param(
            AgeSpecializedGrid(build=_stepped_floor_grid, signature=_floor_steps_at_22),
            [[0, 1], [2, 3, 4]],
            id="explicit-signature-groups-by-its-key",
        ),
        pytest.param(
            AgeSpecializedGrid(
                build=lambda _age: LinSpacedGrid(start=0.0, stop=10.0, n_points=5),
                signature=lambda age: age,
            ),
            [[0], [1], [2], [3], [4]],
            id="explicit-signature-overrides-node-equality",
        ),
    ],
)
def test_grid_signature_groups_periods(
    *, grid: AgeSpecializedGrid, expected_groups: list[list[int]]
) -> None:
    """Periods share a grid key exactly when the effective signature agrees.

    Without `signature`, the key derives from the grid `build(age)` returns, so
    ages with equal resolved nodes share it and ages with different nodes do not.
    An explicit `signature` replaces that key.
    """
    groups = _distinct_signature_groups(_grid_signatures_by_period(grid))
    assert groups == expected_groups


def _identity_utility(consumption: float) -> float:
    """Value consumption one for one."""
    return consumption


def _build_identity_utility(age: float) -> UserFunction:
    """Build the same utility at every age."""
    del age
    return _identity_utility


def _age_signature(age: float) -> float:
    """Key a built function by its age."""
    return age


def test_function_markers_read_both_sides_of_a_phased_entry() -> None:
    """A marker on the simulate side of a `Phased` entry is found like one on solve."""
    solve_marker = AgeSpecializedFunction(
        build=_build_identity_utility, signature=_age_signature
    )
    simulate_marker = AgeSpecializedFunction(
        build=_build_identity_utility, signature=_age_signature
    )
    markers = _function_markers(Phased(solve=solve_marker, simulate=simulate_marker))
    assert tuple(map(id, markers)) == (id(solve_marker), id(simulate_marker))
