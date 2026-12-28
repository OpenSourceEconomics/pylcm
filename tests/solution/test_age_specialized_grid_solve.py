"""Solving/simulating a model with an `AgeSpecializedGrid` continuous state.

An `AgeSpecializedGrid` lets a continuous state's grid *bounds* move with age while
keeping a fixed `n_points` (shape-invariant). The canonical use is an asset state with
an age-dependent borrowing floor `a_bar(age)`: on a single fixed grid the cells below
the loosest floor are infeasible at tighter ages, producing `-inf` that poisons the
value function by interpolation. An age-tracking floor removes those cells.

Contracts tested here:
- an *age-invariant* `AgeSpecializedGrid` reproduces the plain fixed-grid solve
  bit-for-bit (the per-period machinery collapses cleanly);
- an age-*varying* floor solves with a finite value function on the whole grid, i.e.
  it avoids the `-inf`/`NaN` poisoning a fixed grid would suffer (the feature's point);
- the solved policy is economically sensible (V and consumption increase in wealth);
- simulation runs and yields finite, positive consumption;
- the shape-invariance contract is enforced: same class, points mode and
  resolved node shape/dtype at every active age — validated on the grid's actual
  `to_jax()` array, since `n_points` is not part of the `Grid` base contract;
- program sharing across periods is keyed on the explicit `AgeSpecializedGrid.signature`
  contract, so periods with different continuation grids never false-share a kernel.
"""

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae

from _lcm.dtypes import canonical_float_dtype
from _lcm.grids.continuous import ContinuousGrid
from _lcm.regime_building.age_specialization import _TRAIT_DESCRIPTIONS, _GridTraits
from lcm import (
    AgeGrid,
    AgeRange,
    AgeSpecializedFunction,
    AgeSpecializedGrid,
    ByAge,
    DeterministicTransition,
    IrregSpacedGrid,
    LinSpacedGrid,
    LogSpacedGrid,
    Model,
    Transition,
    categorical,
)
from lcm.exceptions import ModelInitializationError, RegimeInitializationError
from lcm.regime import Regime
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    Float1D,
    FloatND,
    Period,
    ScalarInt,
    UserFunction,
)
from tests.conftest import DECIMAL_PRECISION

_N = 6  # ages 20..25; working ages 20..24, terminal at 25
_AGES = AgeGrid(start=20, inclusive_stop=20 + _N - 1, step="Y")
_CGRID = LinSpacedGrid(start=0.05, stop=25.0, n_points=25)
_PARAMS = {
    "alive": {
        "next_wealth": {"interest_rate": 0.05},
        "koopmans_aggregator": {"discount_factor": 0.95},
    },
    "dead": {},
}


@categorical(ordered=False)
class RegimeId:
    alive: ScalarInt
    dead: ScalarInt


def _utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction, interest_rate: float
) -> ContinuousState:
    return (1 + interest_rate) * (wealth - consumption) + 1.0


def _bc(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def _next_regime(*, period: Period, last: int) -> ScalarInt:
    return jnp.where(period >= last, RegimeId.dead, RegimeId.alive)


def _dead_utility() -> float:
    return 0.0


_DEAD = Regime(
    functions={"utility": _dead_utility},
)


_ALIVE_TARGETS = {
    "alive": AgeRange(exclusive_stop=20 + _N - 2),
    "dead": AgeRange(exclusive_stop=20 + _N - 1),
}
_EDGES = {
    "alive": Transition(
        targets=_ALIVE_TARGETS, law=DeterministicTransition(func=_next_regime)
    )
}


def _alive_regime(
    *,
    wealth_grid: ContinuousGrid | AgeSpecializedGrid,
    functions: Mapping[str, UserFunction | AgeSpecializedFunction] | None = None,
) -> Regime:
    return Regime(
        states={"wealth": wealth_grid},
        actions={"consumption": _CGRID},
        state_transitions={"wealth": _next_wealth},
        constraints={"bc": _bc},
        functions={"utility": _utility} if functions is None else functions,
    )


def _model(wealth_grid: ContinuousGrid | AgeSpecializedGrid) -> Model:
    return Model(
        regimes={"dead": _DEAD, "alive": _alive_regime(wealth_grid=wealth_grid)},
        ages=_AGES,
        regime_id_class=RegimeId,
        fixed_params={"last": _N - 2},
        initial_nodes={20: "alive"},
        edges=_EDGES,
    )


def test_under_specified_signature_merging_distinct_grids_is_rejected() -> None:
    """Two periods sharing a `signature(age)` but resolving to distinct grids raise.

    `signature(age)` is a cheap, user-supplied dedup pre-filter, not a substitute
    for comparing resolved nodes: an equal signature across periods whose grids
    genuinely differ must be caught at build time (a loud, actionable error), not
    silently solved against the wrong period's continuation grid.
    """

    def floor(age: float) -> float:
        return -2.0 + 0.3 * (age - 20)

    under_specified = AgeSpecializedGrid(
        build=lambda age: LinSpacedGrid(start=floor(age), stop=20.0, n_points=12),
        signature=lambda _age: "constant",
    )
    with pytest.raises(RegimeInitializationError, match="resolved nodes"):
        _model(under_specified).solve(params=_PARAMS, log_level="debug")


def test_age_invariant_grid_reproduces_plain_solve() -> None:
    """An age-invariant `AgeSpecializedGrid` equals the plain fixed-grid solve."""
    grid = LinSpacedGrid(start=0.5, stop=25.0, n_points=15)
    v_plain = _model(grid).solve(params=_PARAMS, log_level="debug").values
    v_asg = (
        _model(AgeSpecializedGrid(build=lambda _age: grid, signature=lambda _age: 0))
        .solve(params=_PARAMS, log_level="debug")
        .values
    )
    for period in range(_N):
        if "alive" not in v_plain[period]:
            continue
        a = np.asarray(v_plain[period]["alive"])
        b = np.asarray(v_asg[period]["alive"])
        # Bit-for-bit, including the pattern of `-inf` infeasible cells.
        np.testing.assert_array_equal(np.isneginf(a), np.isneginf(b))
        finite = np.isfinite(a)
        np.testing.assert_array_equal(a[finite], b[finite])


def _moving_floor_grid() -> AgeSpecializedGrid:
    # Floor tightens with age; every grid cell is >= the age's floor, so every cell
    # is a feasible asset level (a fixed grid spanning the loosest floor would not be).
    def floor(age: float) -> float:
        return -2.0 + 0.3 * (age - 20)

    return AgeSpecializedGrid(
        build=lambda age: LinSpacedGrid(start=floor(age), stop=20.0, n_points=12),
        signature=floor,
    )


def test_default_signature_reproduces_explicit_signature_solve() -> None:
    """A grid without `signature` solves to the same V, bit for bit, as with one.

    The explicit `floor` signature is correct for this grid: it distinguishes
    exactly the ages whose nodes differ, so both keys group the same periods.
    """
    explicit = _moving_floor_grid()
    default = AgeSpecializedGrid(build=explicit.build)
    v_explicit = _model(explicit).solve(params=_PARAMS, log_level="debug").values
    v_default = _model(default).solve(params=_PARAMS, log_level="debug").values
    assert jnp.asarray(v_default[0]["alive"]).dtype == canonical_float_dtype()
    for period in range(_N):
        if "alive" not in v_explicit[period]:
            continue
        np.testing.assert_array_equal(
            np.asarray(v_default[period]["alive"]),
            np.asarray(v_explicit[period]["alive"]),
        )


def test_moving_floor_no_nan_poisoning() -> None:
    """An age-tracking floor solves without `NaN` poisoning the value function.

    This is the feature's reason to exist. On a single fixed grid spanning the loosest
    (youngest) floor, the cells below an older age's tighter floor are infeasible; their
    `-inf` continuation, weighted by a zero transition probability, produces `0 * -inf =
    NaN`, which then leaks backward through interpolation and destroys the solve. With
    the grid tracking the floor those cells never exist, so no `NaN` appears anywhere.
    (`-inf` may still appear at negative-wealth nodes where no positive consumption is
    affordable — that is legitimate infeasibility, not poisoning.)
    """
    v = _model(_moving_floor_grid()).solve(params=_PARAMS, log_level="debug")
    for period in range(_N):
        if "alive" not in v.values[period]:
            continue
        arr = np.asarray(v.values[period]["alive"])
        assert not np.isnan(arr).any(), f"period {period} has NaN (poisoning): {arr}"
        assert np.isfinite(arr).any(), f"period {period} has no finite V at all"


def test_moving_floor_solves_on_each_periods_own_nodes() -> None:
    """Period `t`'s value function is tabulated on period `t`'s grid, not the base one.

    The rest of this file cannot see which nodes the solve actually used: a solve on the
    wrong (representative-age) axis still yields a finite, NaN-free, wealth-monotone V —
    just the wrong one. So it needs an oracle *independent of the solver*, and the model
    admits an exact one: `bc` requires `consumption <= wealth` and the consumption grid
    starts at 0.05, so node `w` is infeasible (`V = -inf`) iff `w < 0.05`. That
    predicate is computable straight from the period's own grid definition.

    This is a regression guard. Cascade merge 80f5e79 dropped the solve hot loop's call
    to `_states_for_period`, so every period tabulated on the base axis while
    `period_state_axes` was still built and stored — nothing looked broken, and all 15
    other tests here passed. The visible symptom was spurious `-inf` at exactly the ages
    where the age-specific grid diverges from the base (worker ages 57-59 in
    blundellFemaleLaborSupply2016); here it is one extra `-inf` cell per period.
    """
    grid = _moving_floor_grid()
    v = _model(grid).solve(params=_PARAMS, log_level="debug")
    for period in range(_N):
        if "alive" not in v.values[period]:
            continue
        nodes = np.asarray(grid.build(_AGES.period_to_age(period)).to_jax())
        expected_infeasible = nodes < _CGRID.start
        got_infeasible = np.isneginf(np.asarray(v.values[period]["alive"])[..., 0])
        np.testing.assert_array_equal(
            got_infeasible,
            expected_infeasible,
            err_msg=(
                f"period {period}: V's feasibility pattern does not match this "
                f"period's own grid nodes {nodes} — the solve used a different axis"
            ),
        )


def _moving_window_grid() -> AgeSpecializedGrid:
    # A window that slides far enough that no two ages' grids overlap. Every node is
    # a strictly positive wealth level affording some feasible consumption, so a solve
    # that tabulates each period on its own grid is finite everywhere.
    def low(age: float) -> float:
        return 3.0 * (age - 20)

    return AgeSpecializedGrid(
        build=lambda age: LinSpacedGrid(
            start=low(age) + 0.5, stop=low(age) + 5.5, n_points=12
        ),
        signature=low,
    )


@pytest.mark.parametrize("grid_factory", [_moving_window_grid, _moving_floor_grid])
def test_last_working_age_value_is_tabulated_on_that_ages_own_nodes(
    grid_factory: Callable[[], AgeSpecializedGrid],
) -> None:
    """The last working age's V is the analytic terminal value at that age's wealth.

    The regime transitions into a terminal regime with zero utility, so the last
    working age has no continuation and its value function is exactly the utility of
    the best affordable consumption, `log(max{c : c <= wealth})`, and `-inf` at wealth
    levels affording none. The identity pins both the numbers and the wealth levels
    they belong to: the grid this age carries, not the representative axis some other
    age contributes.
    """
    grid = grid_factory()
    v = _model(grid).solve(params=_PARAMS, log_level="debug")
    last_working = _N - 2

    # Straight from the user's own grid factory, so the expectation is independent of
    # the per-period axis table the solver reads.
    wealth = np.asarray(grid.build(_AGES.period_to_age(last_working)).to_jax())
    consumption = np.asarray(_CGRID.to_jax())
    expected = np.array(
        [
            np.log(consumption[consumption <= w].max())
            if (consumption <= w).any()
            else -np.inf
            for w in wealth
        ]
    )
    got = np.asarray(v.values[last_working]["alive"])[..., 0]

    np.testing.assert_array_equal(np.isneginf(got), np.isneginf(expected))
    finite = np.isfinite(expected)
    aaae(got[finite], expected[finite], decimal=DECIMAL_PRECISION)


def test_non_shape_invariant_grid_is_rejected() -> None:
    """Varying `n_points` across ages raises at model construction."""
    bad = AgeSpecializedGrid(
        build=lambda age: LinSpacedGrid(start=0.5, stop=25.0, n_points=int(age) - 5),
        signature=int,
    )
    with pytest.raises(RegimeInitializationError, match="shape-invariant"):
        _model(bad).solve(params=_PARAMS, log_level="debug")


def _grid_that_clips_from_23(age: float) -> LinSpacedGrid:
    return LinSpacedGrid(
        start=0.5,
        stop=25.0,
        n_points=12,
        off_grid="extrapolate" if age < 23 else "clip_state",
    )


def test_off_grid_rule_that_changes_with_age_is_rejected() -> None:
    """The refusal names the regime, the state, both rules and both periods."""
    with pytest.raises(
        RegimeInitializationError,
        match=r"'wealth' in regime 'alive'.*off_grid rule extrapolate -> clip_state"
        r".*period 0.*period 3",
    ):
        _model(AgeSpecializedGrid(build=_grid_that_clips_from_23))


def _clipped_moving_grid(age: float) -> LinSpacedGrid:
    return LinSpacedGrid(
        start=3 * (age - 20) + 1, stop=25.0, n_points=13, off_grid="clip_state"
    )


def test_one_off_grid_rule_at_all_ages_is_applied() -> None:
    """Under `"clip_state"` wealth below the first grid point is raised to it."""
    frame = (
        _model(AgeSpecializedGrid(build=_clipped_moving_grid))
        .simulate(
            params=_PARAMS,
            initial_conditions={
                "age": jnp.full(1, 20.0),
                "regime_id": jnp.zeros(1, dtype=jnp.int32),
                "wealth": jnp.full(1, 1.0),
            },
            solution=None,
            seed=0,
            log_level="off",
        )
        .to_dataframe()
    )
    # The first grid point rises by 3 each year. Income of 1 and interest of 5 percent
    # on at most 10 are less, so every next wealth lies below the grid of the next age.
    aaae(
        frame.query("regime_name == 'alive'")["wealth"],
        [1.0, 4.0, 7.0, 10.0, 13.0],
        decimal=DECIMAL_PRECISION,
    )


def test_weak_type_change_across_ages_is_rejected() -> None:
    """JAX `weak_type` steers promotion but is erased by `np.asarray`.

    Two axes can agree on dtype, shape and raw bytes yet promote differently in
    the shared trace, changing the argmax. Varying it across ages violates the
    only-node-values-may-vary contract, so the shape-invariance validation covers
    `weak_type` too and surfaces the change as a construction-time error, not a
    silent mis-share.
    """

    @dataclass(frozen=True)
    class _WeakTypeGrid(ContinuousGrid):
        weak: bool = False

        def to_jax(self) -> Float1D:
            # Stacking Python scalars yields a weak array; converting it to its own
            # dtype strips the weak flag and nothing else. Deriving the strong array
            # from the weak one keeps the pair identical at either --precision.
            nodes = jnp.stack([jnp.asarray(v) for v in (0.5, 1.0, 25.0)])
            if self.weak:
                return nodes
            return jax.lax.convert_element_type(nodes, nodes.dtype)

        def get_coordinate(
            self, value: FloatND
        ) -> FloatND:  # pragma: no cover - not exercised here
            raise NotImplementedError

    weak, strong = _WeakTypeGrid(weak=True), _WeakTypeGrid(weak=False)
    weak_nodes, strong_nodes = weak.to_jax(), strong.to_jax()

    # Identical in everything the host-side node array can see; only weak_type differs.
    assert weak_nodes.weak_type
    assert not strong_nodes.weak_type
    assert weak_nodes.dtype == strong_nodes.dtype
    assert np.asarray(weak_nodes).tobytes() == np.asarray(strong_nodes).tobytes()

    grid = AgeSpecializedGrid(
        build=lambda age: _WeakTypeGrid(weak=age == 20),
        signature=lambda age: age,
    )
    with pytest.raises(RegimeInitializationError, match=r"weak_type"):
        _model(grid).solve(params=_PARAMS, log_level="debug")


def test_every_grid_trait_is_described() -> None:
    """Every invariant trait must have a mismatch message.

    `_GridTraits` and `_TRAIT_DESCRIPTIONS` are two lists of the same thing, so a trait
    added to one and not the other would raise "no described trait does" instead of
    naming the real cause. Keeps them in lockstep.
    """
    described = {field for field, _label, _render in _TRAIT_DESCRIPTIONS}
    assert {f.name for f in dataclasses.fields(_GridTraits)} == described


def test_builtin_grids_are_never_weak_typed() -> None:
    """The weak-type key cannot split a supported grid.

    Guards the claim that justifies keying on `weak_type` at all: no built-in grid
    yields a weak array, so the constant-grid fast path is untouched.
    """
    for built_in in (
        LinSpacedGrid(start=0.0, stop=1.0, n_points=3),
        LogSpacedGrid(start=1.0, stop=10.0, n_points=3),
        IrregSpacedGrid(points=np.array([0.0, 0.5, 1.0])),
    ):
        assert not built_in.to_jax().weak_type


def test_validation_rejects_actual_node_count_change_without_n_points() -> None:
    """A custom grid with no `n_points` must be validated on its resolved array.

    `n_points` is not part of the `Grid` base contract — only `to_jax()` is — so
    validation must derive shape from the resolved array rather than
    `getattr(grid, "n_points", 0)`, which would silently agree at 0 for two grids
    of different actual length and let the shape change reach the compiled kernel
    unnoticed.
    """

    @dataclass(frozen=True)
    class _NoNPointsGrid(ContinuousGrid):
        nodes: tuple[float, ...] = (0.0, 1.0)

        def to_jax(self) -> Float1D:
            return jnp.asarray(self.nodes)

        def get_coordinate(
            self, value: FloatND
        ) -> FloatND:  # pragma: no cover - not exercised here
            raise NotImplementedError

    grid = AgeSpecializedGrid(
        build=lambda age: _NoNPointsGrid(
            nodes=(0.5, 1.0, 25.0) if age == 20 else (0.5, 1.0, 12.0, 25.0)
        ),
        signature=lambda age: age,
    )
    with pytest.raises(RegimeInitializationError, match=r"n_points|node shape"):
        _model(grid).solve(params=_PARAMS, log_level="debug")


def test_validation_rejects_node_dtype_change() -> None:
    """A dtype change at constant `n_points` must be rejected.

    The shared kernel is lowered against the representative axis, so a later period axis
    of the same shape but a different dtype is rejected by the compiled executable.
    """

    @dataclass(frozen=True)
    class _DtypeGrid(ContinuousGrid):
        n_points: int = 3
        dtype: str = "float32"

        def to_jax(self) -> Float1D:
            return jnp.linspace(0.5, 25.0, self.n_points, dtype=jnp.dtype(self.dtype))

        def get_coordinate(
            self, value: FloatND
        ) -> FloatND:  # pragma: no cover - not exercised here
            raise NotImplementedError

    grid = AgeSpecializedGrid(
        build=lambda age: _DtypeGrid(dtype="float16" if age == 20 else "float32"),
        signature=lambda age: age,
    )
    with pytest.raises(RegimeInitializationError, match="dtype"):
        _model(grid).solve(params=_PARAMS, log_level="debug")


def test_validation_rejects_declared_n_points_disagreeing_with_nodes() -> None:
    """A grid whose declared `n_points` contradicts its own `to_jax()` is rejected."""

    @dataclass(frozen=True)
    class _LyingGrid(ContinuousGrid):
        n_points: int = 15

        def to_jax(self) -> Float1D:
            return jnp.linspace(0.5, 25.0, 4)

        def get_coordinate(
            self, value: FloatND
        ) -> FloatND:  # pragma: no cover - not exercised here
            raise NotImplementedError

    grid = AgeSpecializedGrid(build=lambda _age: _LyingGrid(), signature=lambda _age: 0)
    with pytest.raises(RegimeInitializationError, match="declares n_points"):
        _model(grid).solve(params=_PARAMS, log_level="debug")


def test_grid_mode_switch_across_ages_is_rejected() -> None:
    """A grid may not supply points concretely at one age and at runtime at another.

    Class and `n_points` stay equal, so the shape check alone cannot catch this;
    without an explicit points-mode check, the failure would surface much later,
    out of `to_jax()` during period-axis construction, as an error naming the
    wrong cause entirely.
    """

    def build(age: float) -> IrregSpacedGrid:
        if age == 20:
            return IrregSpacedGrid(points=np.array([0.5, 5.0, 25.0]))
        return IrregSpacedGrid(n_points=3)  # points supplied at runtime

    grid = AgeSpecializedGrid(build=build, signature=lambda age: age == 20)
    with pytest.raises(RegimeInitializationError, match="supplied at runtime"):
        _model(grid).solve(params=_PARAMS, log_level="debug")


@pytest.mark.parametrize("marker", ["grid", "function"])
def test_age_specialized_marker_on_never_solved_regime_is_rejected(
    *, marker: str
) -> None:
    """A regime whose schedule covers no model age is a modelling error.

    There is no age at which to resolve a grid or function builder, so the model
    is rejected up front, rather than the marker travelling unresolved into the
    ordinary machinery it does not satisfy.
    """
    plain_grid = LinSpacedGrid(start=0.5, stop=25.0, n_points=15)
    if marker == "grid":
        grid = AgeSpecializedGrid(
            build=lambda _age: plain_grid, signature=lambda _age: 0
        )
        functions = {"utility": _utility}
    else:
        grid = plain_grid
        functions = {
            "utility": AgeSpecializedFunction(
                build=lambda _age: _utility, signature=lambda _age: 0
            )
        }
    with pytest.raises(ModelInitializationError, match="no age of the model"):
        Model(
            regimes={
                "dead": _DEAD,
                "alive": _alive_regime(wealth_grid=grid, functions=functions),
            },
            ages=_AGES,
            regime_id_class=RegimeId,
            fixed_params={"last": _N - 2},
            initial_nodes={20: "alive"},
            edges={
                "alive": Transition(
                    targets=_ALIVE_TARGETS,
                    law=ByAge(
                        cases={
                            AgeRange(start=100): DeterministicTransition(
                                func=_next_regime
                            )
                        }
                    ),
                )
            },
        )


def test_builder_undefined_outside_covered_ages_still_solves() -> None:
    """A grid builder that is undefined outside its regime's covered ages must still
    build and solve.

    Validation and per-period resolution must call `build(age)` only at the
    regime's covered ages, not the whole model horizon — otherwise a builder that
    deliberately raises outside its regime's covered ages would turn a valid
    age-limited/terminal-only specialization into a construction failure. Here
    the `alive` regime is covered through age 24 and not covered at the terminal age
    25; the builder raises at every uncovered age.
    """
    inactive_age = 20 + _N - 1  # the terminal (dead) age; alive is not solved here

    def build(age: float) -> LinSpacedGrid:
        if age >= inactive_age:
            raise ValueError(f"grid undefined at inactive age {age}")
        return LinSpacedGrid(start=0.5, stop=25.0, n_points=15)

    grid = AgeSpecializedGrid(build=build, signature=lambda _age: 0)
    v = _model(grid).solve(params=_PARAMS, log_level="debug")
    assert any("alive" in v.values[period] for period in range(_N))
