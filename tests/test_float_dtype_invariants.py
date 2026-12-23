"""Float dtypes follow `canonical_float_dtype()` across pylcm boundaries."""

from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from _lcm.dtypes import canonical_float_dtype
from _lcm.params.sequence_leaf import SequenceLeaf
from _lcm.simulation.initial_conditions import (
    build_initial_states,
    canonicalize_initial_conditions,
)
from lcm.exceptions import InvalidParamsError
from lcm.grids import IrregSpacedGrid, LinSpacedGrid, LogSpacedGrid
from lcm.params import MappingLeaf
from lcm.typing import FloatND, StateName
from tests.params._process_params import as_template, process_params
from tests.test_models.deterministic.regression import (
    RegimeId,
    get_model,
    get_params,
)

# These tests deliberately pass `float64` inputs to verify the cast at
# the barrier. Re-allow the JAX truncation warning that the
# project-wide filter (see `pyproject.toml`) promotes to an error —
# the legitimate trigger lives here.
pytestmark = pytest.mark.filterwarnings(
    "default:Explicitly requested dtype.*:UserWarning"
)


def test_canonicalize_initial_conditions_casts_user_float64_to_canonical(
    x64_disabled: None,
) -> None:
    """A float64 continuous initial state lands at `canonical_float_dtype()`.

    `canonicalize_initial_conditions` is pylcm's simulation input boundary:
    user arrays of any dtype are cast to their canonical pylcm dtype before
    validation and the simulate stack see them.
    """
    model = get_model(n_periods=3)
    initial_conditions = {
        "wealth": np.asarray([20.0, 50.0], dtype=np.float64),
        "age": np.asarray([18.0, 18.0], dtype=np.float64),
    }
    canonical, _ = canonicalize_initial_conditions(
        initial_conditions=initial_conditions,
        regimes=model._regimes,
        array_writer=None,
    )
    assert canonical["wealth"].dtype == canonical_float_dtype()


def test_build_initial_states_casts_user_int_to_canonical(x64_disabled: None) -> None:
    """A continuous initial state given as int32 lands at `canonical_float_dtype()`."""
    model = get_model(n_periods=3)
    initial_states = frozendict(
        {
            "wealth": jnp.asarray([20, 50], dtype=jnp.int32),
            "age": jnp.asarray([18, 18], dtype=jnp.int32),
        }
    )
    states_per_regime, _ = build_initial_states(
        initial_states=initial_states,
        regimes=model._regimes,
    )
    assert states_per_regime["working_life"]["wealth"].dtype == canonical_float_dtype()


def test_build_initial_states_missing_continuous_fallback_dtype_is_canonical(
    x64_disabled: None,
) -> None:
    """A missing continuous state falls back to a canonical-dtype array."""
    model = get_model(n_periods=3)
    # Supply a placeholder state to set n_agents without touching `wealth`.
    states_per_regime, _ = build_initial_states(
        initial_states=frozendict({"placeholder": jnp.asarray([0.0, 0.0])}),
        regimes=model._regimes,
    )
    assert states_per_regime["working_life"]["wealth"].dtype == canonical_float_dtype()


def test_build_initial_states_missing_continuous_fallback_values_are_nan(
    x64_disabled: None,
) -> None:
    """A missing continuous state falls back to an all-NaN array.

    Pinning only the dtype would let a regression that fills the fallback
    with zeros (or anything else representable) pass; assert the values.
    """
    model = get_model(n_periods=3)
    states_per_regime, _ = build_initial_states(
        initial_states=frozendict({"placeholder": jnp.asarray([0.0, 0.0])}),
        regimes=model._regimes,
    )
    assert bool(jnp.all(jnp.isnan(states_per_regime["working_life"]["wealth"])))


def test_process_params_casts_float64_array_to_canonical_under_no_x64(
    x64_disabled: None,
) -> None:
    """A `float64` array param is downcast to `float32` under `jax_enable_x64=False`.

    Build with `np.asarray` rather than `jnp.asarray` — the JAX builder
    silently truncates to `float32` under no-x64 at construction time, so a
    JAX-built input would never reach the helper as `float64`.
    """
    template = as_template({"regime_a": {"fun": {"schedule": "Array"}}})
    user_params = {
        "regime_a": {"fun": {"schedule": np.asarray([0.1, 0.2, 0.3], dtype=np.float64)}}
    }

    out = process_params(
        params=user_params,
        params_template=template,
    )

    schedule = cast("Array", out["regime_a"]["fun__schedule"])
    assert schedule.dtype == jnp.float32


def test_process_params_casts_python_float_to_canonical(x64_disabled: None) -> None:
    """A Python `float` param leaf is cast to `canonical_float_dtype()`."""
    template = as_template({"regime_a": {"fun": {"discount_factor": "float"}}})
    user_params = {"regime_a": {"fun": {"discount_factor": 0.95}}}

    out = process_params(
        params=user_params,
        params_template=template,
    )

    discount_factor = cast("Array", out["regime_a"]["fun__discount_factor"])
    np.testing.assert_allclose(float(discount_factor), 0.95, rtol=1e-6)
    assert discount_factor.dtype == canonical_float_dtype()


def test_process_params_casts_an_int_to_the_role_of_its_slot() -> None:
    """A Python `int` becomes a float in a float slot and stays an int elsewhere."""
    template = as_template({"regime_a": {"fun": {"rate": "float", "shift": "Array"}}})
    out = process_params(
        params={"regime_a": {"fun": {"rate": 2**31, "shift": 1}}},
        params_template=template,
    )
    assert cast("Array", out["regime_a"]["fun__rate"]).dtype == canonical_float_dtype()
    assert float(out["regime_a"]["fun__rate"]) == 2.0**31  # ty: ignore[invalid-argument-type]
    assert cast("Array", out["regime_a"]["fun__shift"]).dtype == np.int32


def test_process_params_float_array_overflow_raises_with_qualified_name(
    x64_disabled: None,
) -> None:
    """An out-of-float32 float64 array raises naming the qualified leaf."""
    template = as_template({"regime_a": {"fun": {"schedule": "Array"}}})
    user_params = {
        "regime_a": {"fun": {"schedule": np.asarray([0.0, 1e40], dtype=np.float64)}}
    }

    with pytest.raises(OverflowError, match="schedule"):
        process_params(
            params=user_params,
            params_template=template,
        )


def test_simulate_state_pool_dtype_stable_across_periods(x64_disabled: None) -> None:
    """A multi-period simulate keeps every state's dtype stable across periods.

    The intended invariant is per-state stability; failing on any single
    state still gives an actionable signal because the assertion message
    names the offending state and its observed dtypes.
    """
    n_periods = 4
    # Grid dtype is fixed at construction, so build these inside x64_disabled.
    model = get_model(
        n_periods=n_periods,
        wealth_grid=LinSpacedGrid(start=1, stop=400, n_points=100),
        consumption_grid=LinSpacedGrid(start=1, stop=400, n_points=500),
    )
    params = get_params(n_periods=n_periods)
    initial = {
        "wealth": jnp.asarray([20.0, 50.0, 80.0]),
        "age": jnp.asarray([18.0, 18.0, 18.0]),
        "regime_id": jnp.asarray([RegimeId.working_life] * 3),
    }

    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions=initial,
    )

    seen: dict[StateName, set[np.dtype]] = {}
    for period_data in result.raw_results.values():
        for snap in period_data.values():
            for state_name, arr in snap.states.items():
                seen.setdefault(state_name, set()).add(arr.dtype)
    drifted = {name: dtypes for name, dtypes in seen.items() if len(dtypes) != 1}
    assert not drifted, f"States drifted across periods: {drifted}"


def test_solve_V_arrays_at_canonical_float_dtype(x64_disabled: None) -> None:
    """Every V-array returned by `model.solve()` is at `canonical_float_dtype()`."""
    # The shared fixture's default grids may predate this precision scope.
    model = get_model(
        n_periods=3,
        wealth_grid=LinSpacedGrid(start=1, stop=400, n_points=100),
        consumption_grid=LinSpacedGrid(start=1, stop=400, n_points=500),
    )
    period_to_regime_to_V_arr = model.solve(
        log_level="debug", params=get_params(n_periods=3)
    ).values
    target = canonical_float_dtype()
    wrong = {
        (period, regime_name): V_arr.dtype
        for period, regime_to_V_arr in period_to_regime_to_V_arr.items()
        for regime_name, V_arr in regime_to_V_arr.items()
        if V_arr.dtype != target
    }
    assert not wrong, f"V-arrays not at {target}: {wrong}"


@pytest.mark.parametrize(
    "make_grid",
    [
        lambda: LinSpacedGrid(start=0, stop=1, n_points=5),
        lambda: LogSpacedGrid(start=1, stop=10, n_points=5),
        lambda: IrregSpacedGrid(points=np.array([0.0, 0.5, 1.0])),
    ],
    ids=["linspaced", "logspaced", "irregspaced"],
)
def test_continuous_grid_to_jax_dtype_is_canonical_under_no_x64(
    *,
    make_grid: Callable[[], LinSpacedGrid | LogSpacedGrid | IrregSpacedGrid],
    x64_disabled: None,
) -> None:
    """Continuous grid `to_jax()` materialises at `float32` under no-x64.

    Asserts the concrete target dtype rather than `canonical_float_dtype()`
    so the test fails if a future grid implementation hardcodes `float64`
    (which JAX would silently truncate to `float32` under no-x64; the
    helper-side comparison would mask that, the literal-side comparison
    surfaces it).

    Grids are constructed inside the test body so the `x64_disabled`
    fixture is in effect; grid dtype is now sticky to construction-time
    `jax_enable_x64`.
    """
    grid = make_grid()
    assert grid.to_jax().dtype == jnp.float32


@pytest.mark.parametrize(("attr", "index"), [("start", 0), ("stop", -1)])
def test_uniform_grid_materializes_host_endpoints_at_canonical_dtype(
    *, attr: str, index: int, x64_disabled: None
) -> None:
    """`start`/`stop` are host floats; the grid's nodes take the canonical dtype."""
    grid = LinSpacedGrid(start=0.0, stop=100.0, n_points=10)
    assert type(getattr(grid, attr)) is float
    nodes = grid.to_jax()
    assert nodes.dtype == canonical_float_dtype()
    assert float(nodes[index]) == getattr(grid, attr)


def test_irreg_grid_stores_points_as_canonical_jax_array(x64_disabled: None) -> None:
    """`IrregSpacedGrid` stores `points` as a JAX array at canonical dtype."""
    grid = IrregSpacedGrid(points=np.array([0.0, 0.5, 1.0]))
    assert isinstance(grid.points, jnp.ndarray)
    assert grid.points.dtype == canonical_float_dtype()


@pytest.mark.parametrize("key", ["low", "high"])
def test_process_params_casts_float_array_inside_mapping_leaf_to_canonical(
    *, key: str, x64_disabled: None
) -> None:
    """`MappingLeaf` float arrays land at `canonical_float_dtype()`."""
    template = as_template({"regime_a": {"fun": {"sched": "MappingLeaf"}}})
    user_params = {
        "regime_a": {
            "fun": {
                "sched": MappingLeaf(
                    frozendict(
                        {
                            "low": np.asarray([0.1, 0.2], dtype=np.float64),
                            "high": np.asarray([0.5, 0.7], dtype=np.float64),
                        }
                    )
                )
            }
        }
    }

    out = process_params(
        params=user_params,
        params_template=template,
    )

    sched = cast("MappingLeaf", out["regime_a"]["fun__sched"])
    assert cast("Array", sched.data[key]).dtype == jnp.float32


@pytest.mark.parametrize("index", [0, 1])
def test_process_params_casts_float_array_inside_sequence_leaf_to_canonical(
    *, index: int, x64_disabled: None
) -> None:
    """`SequenceLeaf` float arrays land at `canonical_float_dtype()`."""
    template = as_template({"regime_a": {"fun": {"sched": "SequenceLeaf"}}})
    user_params = {
        "regime_a": {
            "fun": {
                "sched": SequenceLeaf(
                    (
                        np.asarray([0.1, 0.2], dtype=np.float64),
                        np.asarray([0.5, 0.7], dtype=np.float64),
                    )
                )
            }
        }
    }

    out = process_params(
        params=user_params,
        params_template=template,
    )

    sched = cast("SequenceLeaf", out["regime_a"]["fun__sched"])
    assert cast("Array", sched.data[index]).dtype == jnp.float32


def _mapped(func: Callable[[FloatND], FloatND]) -> Callable[[FloatND], FloatND]:
    """Map `func` over a row of values."""

    def mapped(value: FloatND) -> FloatND:
        return jax.vmap(func)(value[None])

    return mapped


@pytest.mark.parametrize("transform", [jax.grad, jax.jit, _mapped])
def test_solve_inside_a_jax_transformation_is_refused_with_the_parameter_name(
    transform: Callable[[Callable[[FloatND], FloatND]], Callable[[FloatND], FloatND]],
) -> None:
    """A traced parameter has no value to convert, so `solve` says what to do."""
    model = get_model(n_periods=3)
    params = get_params(n_periods=3)

    def value(discount_factor: FloatND) -> FloatND:
        solution = model.solve(
            params={**params, "discount_factor": discount_factor}, log_level="off"
        )
        return jnp.sum(jnp.asarray(solution.value_array(step=0, regime="working_life")))

    with pytest.raises(InvalidParamsError, match=r"discount_factor.*jax\.grad"):
        transform(value)(jnp.asarray(0.95))
