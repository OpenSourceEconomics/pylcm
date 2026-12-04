"""Tests for `_lcm.dtypes` boundary-cast helpers."""

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.dtypes import canonical_float_dtype, safe_to_float_dtype, safe_to_int_dtype

# Several tests here pass `int64` / `float64` inputs to verify the
# barrier helpers cast them correctly. Re-allow the JAX truncation
# warning that the project-wide filter (see `pyproject.toml`) promotes
# to an error — the legitimate trigger lives here.
pytestmark = pytest.mark.filterwarnings(
    "default:Explicitly requested dtype.*:UserWarning"
)


@pytest.mark.parametrize(
    "value",
    [7, np.asarray([0, 1, -3], dtype=np.int64)],
    ids=["python-int", "int64-array"],
)
def test_safe_to_int_dtype_returns_int32(value: int | np.ndarray) -> None:
    """`safe_to_int_dtype` returns a `jnp.int32` array for any in-range int input."""
    out = safe_to_int_dtype(value=value, name="x")
    assert out.dtype == jnp.int32


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (7, 7),
        (np.asarray([0, 1, -3], dtype=np.int64), [0, 1, -3]),
    ],
    ids=["python-int", "int64-array"],
)
def test_safe_to_int_dtype_preserves_in_range_values(
    *, value: int | np.ndarray, expected: int | list[int]
) -> None:
    """`safe_to_int_dtype` preserves element values for in-range inputs."""
    out = safe_to_int_dtype(value=value, name="x")
    np.testing.assert_array_equal(np.asarray(out), expected)


def test_safe_to_int_dtype_raises_on_python_int_overflow() -> None:
    """A Python int above int32 max raises `ValueError` naming the leaf."""
    with pytest.raises(ValueError, match="my_param"):
        safe_to_int_dtype(value=2**32, name="my_param")


def test_safe_to_int_dtype_raises_on_array_overflow() -> None:
    """An int64 array containing values above int32 max raises with the leaf name."""
    # Use numpy here: `jnp.asarray(..., dtype=jnp.int64)` truncates to int32
    # under `jax_enable_x64=False` and trips JAX's own overflow guard before
    # `safe_to_int_dtype` ever sees the value.
    arr = np.asarray([1, 2, 2**32], dtype=np.int64)
    with pytest.raises(ValueError, match="regime_id"):
        safe_to_int_dtype(value=arr, name="regime_id")


def test_safe_to_int_dtype_raises_on_underflow() -> None:
    """A Python int below int32 min raises `ValueError` naming the leaf."""
    with pytest.raises(ValueError, match="offset"):
        safe_to_int_dtype(value=-(2**40), name="offset")


def test_canonical_float_dtype_is_float32_under_no_x64(x64_disabled: None) -> None:
    """`canonical_float_dtype()` is `float32` when `jax_enable_x64=False`."""
    assert canonical_float_dtype() == jnp.float32


def test_canonical_float_dtype_is_float64_under_x64(x64_enabled: None) -> None:
    """`canonical_float_dtype()` is `float64` when `jax_enable_x64=True`."""
    assert canonical_float_dtype() == jnp.float64


def test_safe_to_float_dtype_casts_python_float_to_canonical(
    x64_disabled: None,
) -> None:
    """A Python float lands at `float32` under no-x64."""
    out = safe_to_float_dtype(value=0.5, name="x")
    assert out.dtype == jnp.float32
    assert float(out) == 0.5


def test_safe_to_float_dtype_casts_float64_array_to_float32(x64_disabled: None) -> None:
    """A `float64` array within float32 range is downcast to `float32`.

    Build the input with `np.asarray` rather than `jnp.asarray` — under
    `jax_enable_x64=False`, JAX silently truncates a `float64` request
    to `float32` at construction time, so a JAX-built input would never
    reach the helper as `float64` and the down-cast path would not be
    exercised.
    """
    arr = np.asarray([0.1, 0.2, 0.3], dtype=np.float64)
    out = safe_to_float_dtype(value=arr, name="x")
    assert out.dtype == jnp.float32


def test_safe_to_float_dtype_passes_array_through_under_x64(x64_enabled: None) -> None:
    """Under x64, a `float64` array is preserved (no down-cast required)."""
    arr = jnp.asarray([0.1, 0.2, 0.3], dtype=jnp.float64)
    out = safe_to_float_dtype(value=arr, name="x")
    assert out.dtype == jnp.float64


def test_safe_to_float_dtype_raises_on_overflow_when_downcasting(
    x64_disabled: None,
) -> None:
    """A `float64` value above float32 max raises `OverflowError`, naming the leaf."""
    big = 1e40
    with pytest.raises(OverflowError, match="big_param"):
        safe_to_float_dtype(value=big, name="big_param")


def test_safe_to_float_dtype_no_overflow_check_when_upcasting(
    x64_enabled: None,
) -> None:
    """Casting `float32` -> `float64` (up) skips the overflow check."""
    arr = jnp.asarray([0.1, 0.2], dtype=jnp.float32)
    out = safe_to_float_dtype(value=arr, name="x")
    assert out.dtype == jnp.float64


@pytest.mark.parametrize("value", [np.asarray([0.5, 1.5]), np.asarray([1.0, 2.25])])
def test_safe_to_int_dtype_raises_on_fractional_values(value: np.ndarray) -> None:
    """A float array with a non-integral element raises `ValueError` naming the leaf."""
    with pytest.raises(ValueError, match="wealth"):
        safe_to_int_dtype(value=value, name="wealth")


def test_safe_to_int_dtype_takes_integral_floats() -> None:
    """A float array of whole numbers converts to the same `int32` codes."""
    out = safe_to_int_dtype(value=np.asarray([0.0, 2.0]), name="x")
    assert out.tolist() == [0, 2]
