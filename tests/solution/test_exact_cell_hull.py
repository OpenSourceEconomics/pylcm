"""Exact cell-level ownership stays outside the traced JAX arithmetic."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

from _lcm.egm.upper_envelope._exact_affine import exact_cell_hull
from _lcm.egm.upper_envelope.cell_hull import hull_owners
from tests.conftest import EXACT_KERNEL_SKIP_REASON, X64_ENABLED

pytestmark = pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)


def _dtype() -> DTypeLike:
    """Return the JAX floating dtype selected for this test run."""
    return jnp.float64 if X64_ENABLED else jnp.float32


def test_an_empty_batch_has_empty_outputs() -> None:
    """Partition padding may call the kernel with no cells and remains valid."""
    dtype = _dtype()
    resolve = jax.jit(
        lambda left, right, live, low, high, grid, value: exact_cell_hull(
            left=left,
            right=right,
            live=live,
            low=low,
            high=high,
            endog_grid=grid,
            value=value,
            max_runs=3,
        )
    )
    outputs = resolve(
        jnp.empty((0,), dtype=dtype),
        jnp.empty((0,), dtype=dtype),
        jnp.empty((0, 3), dtype=jnp.bool_),
        jnp.empty((0, 3), dtype=jnp.int32),
        jnp.empty((0, 3), dtype=jnp.int32),
        jnp.empty((0, 8), dtype=dtype),
        jnp.empty((0, 8), dtype=dtype),
    )
    assert [np.asarray(output).shape for output in outputs] == [(0, 4), (0, 3), (0,)]


def test_a_vmapped_hull_lowers_to_one_custom_call() -> None:
    """Batch width changes one call's shape, not the exact representation."""
    dtype = _dtype()
    resolve = jax.jit(
        jax.vmap(
            lambda left, right, grid, value: hull_owners(
                arithmetic="certified",
                left=left,
                right=right,
                live=jnp.asarray([True, True]),
                low=jnp.asarray([0, 2], dtype=jnp.int32),
                high=jnp.asarray([1, 3], dtype=jnp.int32),
                endog_grid=grid,
                value=value,
                max_runs=2,
            )
        )
    )
    left = jnp.zeros((3,), dtype=dtype)
    right = jnp.ones((3,), dtype=dtype)
    grid = jnp.tile(jnp.asarray([0.0, 1.0, 0.0, 1.0], dtype=dtype), (3, 1))
    value = jnp.tile(jnp.asarray([0.0, 0.0, -0.25, 1.0], dtype=dtype), (3, 1))

    lowered = resolve.lower(left, right, grid, value).as_text()
    target = "ExactCellHullF64" if X64_ENABLED else "ExactCellHullF32"
    assert lowered.count("stablehlo.custom_call") == 1
    assert lowered.count(target) == 1


def test_cell_hull_resolves_a_handover_at_the_bottom_of_the_range() -> None:
    """The production owner walk does not inherit Dekker's subnormal split limit.

    The incoming line is below at zero and above immediately afterwards. Its
    exact crossing rounds to a subnormal state whose stored bit pattern is 413.
    A floating error-free transform can lose that state while splitting the
    endpoint; the cell-level exact kernel must instead publish it bit-for-bit.
    """
    numpy_dtype = np.float64 if X64_ENABLED else np.float32
    jax_dtype = jnp.float64 if X64_ENABLED else jnp.float32
    uint_dtype = np.uint64 if X64_ENABLED else np.uint32
    event = np.asarray(413, dtype=uint_dtype).view(numpy_dtype)

    solve_cell = jax.jit(
        lambda grid, value: hull_owners(
            arithmetic="certified",
            left=jnp.asarray(0.0, dtype=jax_dtype),
            right=jnp.asarray(1.0, dtype=jax_dtype),
            live=jnp.asarray([True, True]),
            low=jnp.asarray([0, 2], dtype=jnp.int32),
            high=jnp.asarray([1, 3], dtype=jnp.int32),
            endog_grid=grid,
            value=value,
            max_runs=2,
        )
    )
    bounds, owners, unresolved = solve_cell(
        jnp.asarray([0.0, 1.0, 0.0, 1.0], dtype=jax_dtype),
        jnp.asarray([0.0, 0.0, -event, 1.0], dtype=jax_dtype),
    )

    assert not bool(unresolved)
    np.testing.assert_array_equal(np.asarray(owners), np.asarray([0, 1]))
    assert int(np.asarray(bounds[1]).view(uint_dtype)) == 413
