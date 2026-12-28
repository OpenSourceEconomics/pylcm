"""NB-EGM save-to-cliff targets use each realised child node's own cliffs.

The source saves `s`; next period's `kind` is drawn; child kind `j` loses a
subsidy at its own liquid cutoff `b_j`. The save-to-cliff targets pull each child
cliff back through the liquid law, so every node of the drawn `kind` contributes
the preimage of *that* child row's cutoff, never the source cell's. This holds
whether the liquid law reads the draw (`slope * s + offset[next_kind]`) or not
(`slope * s + offset[0]`), since in both cases the child's cliff moves with the
drawn row.

The exact preimages come from `_cliff_pullback_reference`, a rational-arithmetic
reference that shares no code with the solver. The two-period value comes from
the same module's closed form. The whole period kernel is also checked against
the scalar direct oracle, which evaluates each node's threshold declarations on
the child period's own grid rows, independently of the solved child carry.
"""

import dataclasses
from collections.abc import Callable, Mapping
from fractions import Fraction
from typing import TypedDict

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import lcm
from _lcm.egm.carry import EGMCarry
from _lcm.execution.core_program import (
    SolveBuildContext,
    core_program_graph,
    materialize_core_program,
)
from _lcm.solution.nbegm import (
    _cliff_savings_targets,
    _last_node_savings_targets,
    _RideAlongNBEGMPeriodKernel,
)
from _lcm.typing import ArgumentTree, EconFunctionArg
from lcm import DiscreteGrid, LinSpacedGrid, Model
from lcm.typing import (
    ContinuousState,
    DiscreteState,
    FloatND,
    FunctionName,
    ParameterName,
    RegimeName,
    UserFunction,
    UserParams,
)
from tests.solution._cliff_pullback_reference import (
    child_cliff_preimages,
    sibling_draw_preimages,
    two_period_log_value,
)
from tests.solution._nbegm_direct_oracle import (
    _economic_argument,
    child_period_context,
    ride_along_kernel,
)
from tests.solution.test_nbegm_direct_oracle import (
    _assert_kernel_agrees_with_oracle as assert_kernel_agrees_with_oracle,
)
from tests.test_models import nbegm_continuous_ride_along_toy
from tests.test_models.nbegm_common import (
    make_alive_dead_model,
    resolve_solver,
    savings,
    utility,
)
from tests.test_models.nbegm_indexed_threshold_toy import (
    ConsumerKind,
    gross_income,
    resources,
)
from tests.test_models.nbegm_indexed_threshold_toy import (
    subsidy as kind_indexed_subsidy,
)

type _ModelParams = dict[
    RegimeName, dict[FunctionName, dict[ParameterName, float | FloatND]]
]

_HIGHEST_SAVINGS = 28.0


class _Seam(TypedDict):
    kernel: _RideAlongNBEGMPeriodKernel
    kwargs: Mapping[str, ArgumentTree]
    child_carry: EGMCarry


BASE_INCOME = 2.0
SUBSIDY = 5.0
DISCOUNT_FACTOR = 0.95


def next_liquid_reading_draw(
    *,
    savings: FloatND,
    next_kind: DiscreteState,
    law_slope: float,
    law_offset: FloatND,
) -> ContinuousState:
    """Liquid wealth next period: scaled savings plus the drawn kind's offset."""
    return law_slope * savings + law_offset[next_kind]


def next_liquid_draw_free(
    *, savings: FloatND, law_slope: float, law_offset: FloatND
) -> ContinuousState:
    """Liquid wealth next period: scaled savings plus the first offset."""
    return law_slope * savings + law_offset[0]


def kind_probabilities(*, kind: DiscreteState) -> FloatND:
    """Next-period kind is a fair coin, whatever the current kind."""
    return jnp.asarray(((0.5, 0.5), (0.5, 0.5)))[kind]


def zero_bequest(*, liquid: ContinuousState) -> FloatND:
    """The terminal regime values remaining wealth at zero."""
    return jnp.zeros_like(liquid)


@lcm.piecewise_affine(
    output="subsidy",
    variable="gross_income",
    breakpoints=(lcm.affine_breakpoint(threshold="fpl_cliff", kind="jump"),),
)
def kind_invariant_subsidy(
    *,
    gross_income: FloatND,
    subsidy_low: float,
    subsidy_high: float,
    fpl_cliff: float,
) -> FloatND:
    """Lump-sum subsidy with one income cliff shared by both kinds."""
    return jnp.where(gross_income < fpl_cliff, subsidy_high, subsidy_low)


def _build_model(*, liquid_law: UserFunction, subsidy: UserFunction) -> Model:
    return make_alive_dead_model(
        n_periods=3,
        n_liquid=31,
        liquid_max=30.0,
        n_consumption=31,
        liquid_grid=LinSpacedGrid(start=0.0, stop=30.0, n_points=31),
        alive_functions={
            "utility": utility,
            "gross_income": gross_income,
            "subsidy": subsidy,
            "resources": resources,
            "savings": savings,
        },
        liquid_law=liquid_law,
        alive_solver=resolve_solver(
            variant="nbegm",
            savings_grid=LinSpacedGrid(start=0.0, stop=_HIGHEST_SAVINGS, n_points=16),
        ),
        constraints={},
        extra_states={"kind": DiscreteGrid(category_class=ConsumerKind)},
        extra_state_transitions={
            "kind": lcm.StochasticTransition(func=kind_probabilities)
        },
        dead_functions={"utility": zero_bequest},
    )


def _params(
    *,
    fpl_cliff: float | FloatND,
    law_slope: float,
    law_offset: tuple[float, float],
) -> _ModelParams:
    return {
        "alive": {
            "utility": {"crra": 1.0},
            "koopmans_aggregator": {"discount_factor": DISCOUNT_FACTOR},
            "gross_income": {"base_income": BASE_INCOME},
            "subsidy": {
                "subsidy_low": 0.0,
                "subsidy_high": SUBSIDY,
                "fpl_cliff": fpl_cliff,
            },
            "next_liquid": {
                "law_slope": law_slope,
                "law_offset": jnp.asarray(law_offset),
            },
        },
    }


def _indexed_params(*, cutoffs: tuple[float, float]) -> _ModelParams:
    return _params(
        fpl_cliff=jnp.asarray(cutoffs) + BASE_INCOME,
        law_slope=1.0,
        law_offset=(0.0, 0.1),
    )


def _solved_seam(*, model: Model, params: UserParams) -> _Seam:
    """Solve the model and return its period-0 kernel with the bound arguments."""
    kernel, context = ride_along_kernel(
        model=model, params=params, regime_name="alive", period=0
    )
    assert isinstance(kernel, _RideAlongNBEGMPeriodKernel)
    replay = core_program_graph(kernel=kernel)["replay"]
    materialized = materialize_core_program(
        program=replay, context=SolveBuildContext(**context)
    )
    kwargs = dict(materialized.arguments)
    kwargs.update(getattr(replay.function, "keywords", None) or {})
    assert kernel.cliff_candidates
    child_carry = context["next_regime_to_continuation"]["alive"]
    assert isinstance(child_carry, EGMCarry)
    return {"kernel": kernel, "kwargs": kwargs, "child_carry": child_carry}


def _kind(code: int) -> dict[str, jax.Array]:
    return {"kind": jnp.asarray(code, dtype=jnp.int32)}


def _param_pool(
    *, kernel: _RideAlongNBEGMPeriodKernel, kwargs: Mapping[str, ArgumentTree]
) -> dict[str, EconFunctionArg]:
    """The arguments of the kernel that are neither states nor continuations."""
    return {
        key: _economic_argument(value)
        for key, value in kwargs.items()
        if key not in kernel.statics.state_names
        and key != "next_regime_to_continuation"
    }


def _targets(
    *,
    seam: _Seam,
    cell: Mapping[str, jax.Array],
    overrides: Mapping[str, FloatND] | None = None,
    child_breakpoints: FloatND | None = None,
    jit: bool = False,
) -> np.ndarray:
    """Return the save-to-cliff targets of one source cell, one row per child row.

    `child_breakpoints` replaces the jump rows the solved child carry publishes;
    `overrides` replaces flat params (the liquid law's among them).
    """
    kernel = seam["kernel"]
    statics = kernel.statics
    kwargs = {**seam["kwargs"], **(overrides or {})}
    child_carry = seam["child_carry"]
    if child_breakpoints is not None:
        child_carry = dataclasses.replace(child_carry, breakpoints=child_breakpoints)
    param_pool = _param_pool(kernel=kernel, kwargs=kwargs)
    dtype = jnp.asarray(kwargs[statics.liquid_name]).dtype

    def evaluate() -> FloatND:
        return _cliff_savings_targets(
            continuation_plan=kernel.continuation_plan,
            regime_name="alive",
            statics=statics,
            child_carry=child_carry,
            combo_pool=frozendict({**param_pool, **cell}),
            savings_grid=jnp.asarray(kernel.savings_grid),
            dtype=dtype,
        )

    raw = jax.jit(evaluate)() if jit else evaluate()
    return np.asarray(raw).reshape(-1, 2 * statics.n_jumps)


@pytest.fixture(scope="module")
def reading_draw_seam() -> _Seam:
    model = _build_model(
        liquid_law=next_liquid_reading_draw, subsidy=kind_indexed_subsidy
    )
    return _solved_seam(model=model, params=_indexed_params(cutoffs=(9.0, 6.0)))


@pytest.fixture(scope="module")
def draw_free_seam() -> _Seam:
    model = _build_model(liquid_law=next_liquid_draw_free, subsidy=kind_indexed_subsidy)
    return _solved_seam(model=model, params=_indexed_params(cutoffs=(9.0, 6.0)))


def _overrides(*, seam: _Seam, **values: FloatND) -> dict[str, FloatND]:
    """Replace every flat param ending in `__<name>` (all its qualified aliases)."""
    return {
        key: value
        for name, value in values.items()
        for key in seam["kwargs"]
        if key == name or key.endswith(f"__{name}")
    }


def _exact(value: float | np.floating) -> Fraction:
    return Fraction(float(value))


def _brackets_each_child_preimage(
    *,
    rows: np.ndarray,
    cutoffs: tuple[np.floating, ...],
    slope: np.floating,
    offsets: tuple[np.floating, ...],
) -> bool:
    """Whether target row `j` tightly straddles child row `j`'s exact preimage.

    The preimage is computed exactly from the stored (rounded) inputs, so the
    check is a structural predicate at either precision: the lower target lies
    strictly below it, the upper one strictly above, and the pair is within a
    few dozen units of roundoff of each other. Each target also keeps four units of
    roundoff of the highest savings node, because a simulation recovers savings as
    resources minus consumption.
    """
    preimages = child_cliff_preimages(
        cutoffs=tuple(_exact(c) for c in cutoffs),
        slope=_exact(slope),
        offsets=tuple(_exact(o) for o in offsets),
    )
    eps = Fraction(float(np.finfo(rows.dtype).eps))
    for row, preimage in zip(rows, preimages, strict=True):
        below, above = _exact(row[0]), _exact(row[1])
        allowed = 64 * max(Fraction(1), abs(preimage)) + 8 * _exact(_HIGHEST_SAVINGS)
        tight = above - below <= eps * allowed
        if not (below < preimage < above and tight):
            return False
    return True


@pytest.mark.parametrize("source_kind", [0, 1])
@pytest.mark.parametrize("jit", [False, True])
def test_draw_reading_law_targets_each_child_rows_cliff(
    *, reading_draw_seam: _Seam, source_kind: int, jit: bool
) -> None:
    """With cutoffs (9, 6) and offsets (0, 0.1), the targets straddle 9 and 5.9."""
    rows = _targets(seam=reading_draw_seam, cell=_kind(source_kind), jit=jit)
    dtype = rows.dtype
    assert _brackets_each_child_preimage(
        rows=rows,
        cutoffs=(dtype.type(9.0), dtype.type(6.0)),
        slope=dtype.type(1.0),
        offsets=(dtype.type(0.0), dtype.type(0.1)),
    ), rows


@pytest.mark.parametrize("source_kind", [0, 1])
def test_draw_free_law_targets_each_child_rows_cliff(
    *, draw_free_seam: _Seam, source_kind: int
) -> None:
    """A law not reading the draw still targets cutoff 9 and cutoff 6."""
    rows = _targets(seam=draw_free_seam, cell=_kind(source_kind))
    dtype = rows.dtype
    assert _brackets_each_child_preimage(
        rows=rows,
        cutoffs=(dtype.type(9.0), dtype.type(6.0)),
        slope=dtype.type(1.0),
        offsets=(dtype.type(0.0), dtype.type(0.0)),
    ), rows


_MUTATIONS = [
    pytest.param(
        cuts, slope, shift, source_kind, id=f"{cuts}-{slope}-{shift}-k{source_kind}"
    )
    for cuts in ((9.0, 6.0), (6.0, 9.0), (9.0, 9.0))
    for slope in (0.5, 1.0, 2.0)
    for shift in (0.0, 2.0)
    for source_kind in (0, 1)
]


@pytest.mark.parametrize(("cuts", "slope", "shift", "source_kind"), _MUTATIONS)
def test_targets_follow_child_rows_across_scales_and_translations(
    *,
    reading_draw_seam: _Seam,
    cuts: tuple[float, float],
    slope: float,
    shift: float,
    source_kind: int,
) -> None:
    """Every slope, translation and cutoff order lands each node on its own cutoff."""
    dtype = np.asarray(reading_draw_seam["kwargs"]["subsidy__fpl_cliff"]).dtype
    cutoffs = np.asarray([[c + shift] for c in cuts], dtype=dtype)
    offsets = np.asarray([shift, shift + 0.1], dtype=dtype)
    rows = _targets(
        seam=reading_draw_seam,
        cell=_kind(source_kind),
        overrides=_overrides(
            seam=reading_draw_seam,
            law_slope=jnp.asarray(slope, dtype=dtype),
            law_offset=jnp.asarray(offsets),
        ),
        child_breakpoints=jnp.asarray(cutoffs),
    )
    assert _brackets_each_child_preimage(
        rows=rows,
        cutoffs=(cutoffs[0, 0], cutoffs[1, 0]),
        slope=dtype.type(slope),
        offsets=(offsets[0], offsets[1]),
    ), rows


@pytest.mark.parametrize("source_kind", [0, 1])
def test_relabelling_kinds_permutes_the_node_targets(
    *, reading_draw_seam: _Seam, source_kind: int
) -> None:
    """Swapping both kinds' child cliff rows and offsets swaps the target rows."""
    kwargs = reading_draw_seam["kwargs"]
    original = _targets(seam=reading_draw_seam, cell=_kind(source_kind))
    relabelled = _targets(
        seam=reading_draw_seam,
        cell=_kind(1 - source_kind),
        overrides=_overrides(
            seam=reading_draw_seam,
            law_offset=jnp.asarray(kwargs["alive__next_liquid__law_offset"])[::-1],
        ),
        child_breakpoints=jnp.asarray(reading_draw_seam["child_carry"].breakpoints)[
            ::-1
        ],
    )
    np.testing.assert_array_equal(relabelled[::-1], original)


def test_kind_invariant_cliff_targets_agree_in_every_source_cell() -> None:
    """With one cliff shared by both kinds, both nodes target the shared cutoff."""
    model = _build_model(
        liquid_law=next_liquid_reading_draw, subsidy=kind_invariant_subsidy
    )
    seam = _solved_seam(
        model=model,
        params=_params(
            fpl_cliff=9.0 + BASE_INCOME, law_slope=1.0, law_offset=(0.0, 0.1)
        ),
    )
    rows = _targets(seam=seam, cell=_kind(0))
    np.testing.assert_array_equal(rows, _targets(seam=seam, cell=_kind(1)))
    dtype = rows.dtype
    assert _brackets_each_child_preimage(
        rows=rows,
        cutoffs=(dtype.type(9.0), dtype.type(9.0)),
        slope=dtype.type(1.0),
        offsets=(dtype.type(0.0), dtype.type(0.1)),
    ), rows


@pytest.mark.parametrize("kind", [0, 1])
def test_solved_value_reaches_the_child_cliff_supremum(kind: int) -> None:
    """At resources 22 the period-0 value is the closed form's left limit at 5.9.

    The objective `log(22 - s) + 0.475 log(s + 7 [s < 9]) + 0.475 log(s + 7.1
    [s < 5.9])` (subsidy 5 below each child cutoff, base income 2) peaks as `s`
    approaches 5.9 from below. The best savings node, 5.6, is worse by about
    4e-3, more than the child-value interpolation error the tolerance allows.
    """
    model = _build_model(
        liquid_law=next_liquid_reading_draw, subsidy=kind_indexed_subsidy
    )
    values = model.solve(
        params=_indexed_params(cutoffs=(9.0, 6.0)), log_level="off"
    ).values
    expected = two_period_log_value(
        current_resources=22.0,
        cutoffs=(9.0, 6.0),
        offsets=(0.0, 0.1),
        base_income=BASE_INCOME,
        subsidy=SUBSIDY,
        discount_factor=DISCOUNT_FACTOR,
    )
    # Liquid 20 lies above both cliffs, so cash-on-hand there is 20 + 2 = 22.
    value = np.asarray(values[0]["alive"])[kind, 20]
    np.testing.assert_allclose(value, expected, atol=1e-3)


@pytest.mark.parametrize(
    "liquid_law",
    [next_liquid_reading_draw, next_liquid_draw_free],
    ids=["reading_draw", "draw_free"],
)
def test_period_kernel_agrees_with_the_child_carry_oracle(
    liquid_law: UserFunction,
) -> None:
    """Value, carry and consumption match the oracle on the child period's rows.

    The scalar oracle evaluates each node's threshold declarations on the child
    period's grid rows rather than reading the solved child carry's breakpoints.
    """
    model = _build_model(liquid_law=liquid_law, subsidy=kind_indexed_subsidy)
    kernel, context = ride_along_kernel(
        model=model,
        params=_indexed_params(cutoffs=(9.0, 6.0)),
        regime_name="alive",
        period=0,
    )
    assert isinstance(kernel, _RideAlongNBEGMPeriodKernel)
    assert_kernel_agrees_with_oracle(
        kernel=kernel,
        context=context,
        child=child_period_context(model=model, context=context),
    )


def next_kind_flipped(*, kind: DiscreteState) -> DiscreteState:
    """The kind switches every period."""
    return 1 - kind


def gross_income_rising_with_age(
    *, liquid: ContinuousState, base_income: float, age_income: float, age: float
) -> FloatND:
    """Pre-tax income: liquid wealth plus a base income that grows with age."""
    return liquid + base_income + age_income * age


def _build_deterministic_model(
    *,
    kind_law: UserFunction,
    subsidy: UserFunction,
    gross_income_func: UserFunction = gross_income,
) -> Model:
    """The two-kind model whose kind moves by a deterministic law."""
    return make_alive_dead_model(
        n_periods=3,
        n_liquid=31,
        liquid_max=30.0,
        n_consumption=31,
        liquid_grid=LinSpacedGrid(start=0.0, stop=30.0, n_points=31),
        alive_functions={
            "utility": utility,
            "gross_income": gross_income_func,
            "subsidy": subsidy,
            "resources": resources,
            "savings": savings,
        },
        liquid_law=next_liquid_draw_free,
        alive_solver=resolve_solver(
            variant="nbegm",
            savings_grid=LinSpacedGrid(start=0.0, stop=_HIGHEST_SAVINGS, n_points=16),
        ),
        constraints={},
        extra_states={"kind": DiscreteGrid(category_class=ConsumerKind)},
        extra_state_transitions={"kind": {"alive": kind_law}},
        dead_functions={"utility": zero_bequest},
    )


def _deterministic_params(*, fpl_cliff: float | FloatND) -> _ModelParams:
    return _params(fpl_cliff=fpl_cliff, law_slope=1.0, law_offset=(0.0, 0.0))


@pytest.fixture(scope="module")
def flipped_kind_seam() -> _Seam:
    model = _build_deterministic_model(
        kind_law=next_kind_flipped, subsidy=kind_indexed_subsidy
    )
    return _solved_seam(
        model=model,
        params=_deterministic_params(fpl_cliff=jnp.asarray([9.0, 6.0]) + BASE_INCOME),
    )


@pytest.fixture(scope="module")
def age_seam() -> _Seam:
    model = _build_deterministic_model(
        kind_law=lcm.fixed_transition("kind"),
        subsidy=kind_indexed_subsidy,
        gross_income_func=gross_income_rising_with_age,
    )
    params = _deterministic_params(fpl_cliff=jnp.asarray([9.0, 9.0]) + BASE_INCOME)
    params["alive"]["gross_income"]["age_income"] = 3.0
    return _solved_seam(model=model, params=params)


@pytest.mark.parametrize("source_kind", [0, 1])
def test_deterministic_kind_law_targets_the_next_kinds_cliff(
    *, flipped_kind_seam: _Seam, source_kind: int
) -> None:
    """With `next_kind = 1 - kind` and cutoffs (9, 6), kind 0 targets 6, kind 1 9."""
    rows = _targets(seam=flipped_kind_seam, cell=_kind(source_kind))
    dtype = rows.dtype
    child_cutoff = (dtype.type(6.0), dtype.type(9.0))[source_kind]
    assert _brackets_each_child_preimage(
        rows=rows,
        cutoffs=(child_cutoff,),
        slope=dtype.type(1.0),
        offsets=(dtype.type(0.0),),
    ), rows


def test_age_reading_schedule_targets_the_childs_age_cliff(*, age_seam: _Seam) -> None:
    """Income `liquid + 2 + 3 * age` crosses 11 at liquid 6 at the child's age 1.

    At the source age 0 the same cliff sits at liquid 9; the child's value
    jumps where its own age puts the cliff.
    """
    rows = _targets(seam=age_seam, cell=_kind(0))
    dtype = rows.dtype
    assert _brackets_each_child_preimage(
        rows=rows,
        cutoffs=(dtype.type(6.0),),
        slope=dtype.type(1.0),
        offsets=(dtype.type(0.0),),
    ), rows


@pytest.fixture(scope="module")
def wage_seam() -> _Seam:
    model = nbegm_continuous_ride_along_toy.build_model(
        variant="nbegm", n_periods=3, n_liquid=24, n_savings=16, n_consumption=24
    )
    params = nbegm_continuous_ride_along_toy.build_params(return_liquid=0.0, income=0.0)
    return _solved_seam(model=model, params=params)


def test_continuous_co_state_targets_both_rows_the_child_blends(
    *, wage_seam: _Seam
) -> None:
    """A source wage 3.8 moves to 0.9 * 3.8 = 3.42, between wage nodes 2.7 and 3.8.

    The child value blends the 2.7 and 3.8 rows, so it jumps at both rows' cliffs
    `liquid = 15 - wage`: the targets straddle 12.3 and 11.2.
    """
    wage_grid = np.asarray(wage_seam["kwargs"]["wage"])
    source = 3
    rows = _targets(seam=wage_seam, cell={"wage": jnp.asarray(wage_grid[source])})
    dtype = rows.dtype
    fpl_cliff = dtype.type(15.0)
    assert _brackets_each_child_preimage(
        rows=rows,
        cutoffs=(fpl_cliff - wage_grid[source - 1], fpl_cliff - wage_grid[source]),
        slope=dtype.type(1.0),
        offsets=(dtype.type(0.0), dtype.type(0.0)),
    ), rows


@pytest.mark.parametrize(
    "build",
    [
        lambda: (
            _build_deterministic_model(
                kind_law=next_kind_flipped, subsidy=kind_indexed_subsidy
            ),
            _deterministic_params(fpl_cliff=jnp.asarray([9.0, 6.0]) + BASE_INCOME),
        ),
        lambda: (
            nbegm_continuous_ride_along_toy.build_model(
                variant="nbegm",
                n_periods=3,
                n_liquid=24,
                n_savings=16,
                n_consumption=24,
            ),
            nbegm_continuous_ride_along_toy.build_params(),
        ),
    ],
    ids=["flipped_kind", "continuous_wage"],
)
def test_child_row_kernels_agree_with_the_oracle(
    build: Callable[[], tuple[Model, UserParams]],
) -> None:
    """Value, carry and consumption match the oracle on the child's own rows."""
    model, params = build()
    kernel, context = ride_along_kernel(
        model=model, params=params, regime_name="alive", period=0
    )
    assert isinstance(kernel, _RideAlongNBEGMPeriodKernel)
    assert_kernel_agrees_with_oracle(
        kernel=kernel,
        context=context,
        child=child_period_context(model=model, context=context),
    )


def test_age_reading_kernel_agrees_with_the_oracle() -> None:
    """Value, carry and consumption match the oracle at the child's age."""
    params = _deterministic_params(fpl_cliff=jnp.asarray([9.0, 9.0]) + BASE_INCOME)
    params["alive"]["gross_income"]["age_income"] = 3.0
    model = _build_deterministic_model(
        kind_law=lcm.fixed_transition("kind"),
        subsidy=kind_indexed_subsidy,
        gross_income_func=gross_income_rising_with_age,
    )
    kernel, context = ride_along_kernel(
        model=model, params=params, regime_name="alive", period=0
    )
    assert isinstance(kernel, _RideAlongNBEGMPeriodKernel)
    assert_kernel_agrees_with_oracle(
        kernel=kernel,
        context=context,
        child=child_period_context(model=model, context=context),
    )


def next_liquid_reading_shock(
    *, savings: FloatND, next_shock: DiscreteState
) -> ContinuousState:
    """Liquid wealth next period: savings plus a tenth of the drawn shock."""
    return savings + 0.1 * next_shock


def shock_probabilities(*, shock: DiscreteState) -> FloatND:
    """Next-period shock is a fair coin, independent of the kind."""
    return jnp.asarray(((0.5, 0.5), (0.5, 0.5)))[shock]


def _build_sibling_draw_model() -> Model:
    """Kind sets the child's cliff; an independent shock shifts the liquid law."""
    return make_alive_dead_model(
        n_periods=3,
        n_liquid=31,
        liquid_max=30.0,
        n_consumption=31,
        liquid_grid=LinSpacedGrid(start=0.0, stop=30.0, n_points=31),
        alive_functions={
            "utility": utility,
            "gross_income": gross_income,
            "subsidy": kind_indexed_subsidy,
            "resources": resources,
            "savings": savings,
        },
        liquid_law=next_liquid_reading_shock,
        alive_solver=resolve_solver(
            variant="nbegm",
            savings_grid=LinSpacedGrid(start=0.0, stop=_HIGHEST_SAVINGS, n_points=16),
        ),
        constraints={},
        extra_states={
            "kind": DiscreteGrid(category_class=ConsumerKind),
            "shock": DiscreteGrid(category_class=ConsumerKind),
        },
        extra_state_transitions={
            "kind": lcm.StochasticTransition(func=kind_probabilities),
            "shock": lcm.StochasticTransition(func=shock_probabilities),
        },
        dead_functions={"utility": zero_bequest},
    )


def _sibling_params() -> _ModelParams:
    params = _params(
        fpl_cliff=jnp.asarray([9.0, 6.0]) + BASE_INCOME,
        law_slope=1.0,
        law_offset=(0.0, 0.0),
    )
    del params["alive"]["next_liquid"]
    return params


@pytest.fixture(scope="module")
def sibling_draw_seam() -> _Seam:
    return _solved_seam(model=_build_sibling_draw_model(), params=_sibling_params())


@pytest.mark.parametrize("source_kind", [0, 1])
@pytest.mark.parametrize("jit", [False, True])
def test_sibling_draw_targets_every_joint_childs_cliff(
    *, sibling_draw_seam: _Seam, source_kind: int, jit: bool
) -> None:
    """Cliffs (9, 6) by kind and law `s + shock / 10` give centres 9, 8.9, 6, 5.9.

    Kind and shock are independent fair coins, so each joint child has mass 1/4
    and contributes the preimage of its own kind's cliff under its own shock.
    """
    rows = _targets(
        seam=sibling_draw_seam,
        cell={**_kind(source_kind), "shock": jnp.asarray(0, dtype=jnp.int32)},
        jit=jit,
    )
    rows = rows[np.isfinite(rows).all(axis=1)]
    dtype = rows.dtype
    centres = sibling_draw_preimages(
        cutoffs=(Fraction(9), Fraction(6)),
        slope=Fraction(1),
        shifts=(Fraction(0), _exact(dtype.type(0.1))),
    )
    assert {round(float(c), 6) for c in centres} == {9.0, 8.9, 6.0, 5.9}
    eps = Fraction(float(np.finfo(dtype).eps))
    covered = {
        centre
        for centre in centres
        for below, above in rows
        if _exact(below) < centre < _exact(above)
        and _exact(above) - _exact(below) <= 64 * eps * max(Fraction(1), centre)
    }
    assert covered == centres, rows
    assert all(
        any(_exact(below) < centre < _exact(above) for centre in centres)
        for below, above in rows
    ), rows


def test_sibling_draw_kernel_agrees_with_the_oracle() -> None:
    """Value, carry and consumption match the oracle on every joint child row."""
    model = _build_sibling_draw_model()
    kernel, context = ride_along_kernel(
        model=model, params=_sibling_params(), regime_name="alive", period=0
    )
    assert isinstance(kernel, _RideAlongNBEGMPeriodKernel)
    assert_kernel_agrees_with_oracle(
        kernel=kernel,
        context=context,
        child=child_period_context(model=model, context=context),
    )


def test_each_draw_of_the_law_has_its_own_savings_to_the_last_node(
    *, reading_draw_seam: _Seam
) -> None:
    """The law `1.2 * savings + offset` reaches the last node 30 once per offset."""
    kernel, child_carry = reading_draw_seam["kernel"], reading_draw_seam["child_carry"]
    kwargs = {
        **reading_draw_seam["kwargs"],
        **_overrides(seam=reading_draw_seam, law_slope=jnp.asarray(1.2)),
    }
    got = _last_node_savings_targets(
        continuation_plan=kernel.continuation_plan,
        liquid_name="liquid",
        carry=frozendict(dict.fromkeys(kernel.stateful_targets, child_carry)),
        combo_pool=frozendict(
            {**_param_pool(kernel=kernel, kwargs=kwargs), **_kind(0)}
        ),
        savings_grid=jnp.asarray(kernel.savings_grid),
        dtype=child_carry.endog_grid.dtype,
        midpoints=None,
    )
    expected = np.asarray([30.0 / 1.2, 29.9 / 1.2] * len(kernel.stateful_targets))
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-6)
