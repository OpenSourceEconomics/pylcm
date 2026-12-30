"""The exact envelope's workspace is bounded by its chunk, not by the row.

Resolving a row's envelope visits every node cell and each cell can be split by
up to `max_runs` links. Holding all of those splits at once makes the working
set the product of the row count, the cell count and the capacity, which is what
exhausts memory on a large solve long before any value is wrong.

The row is therefore compacted as it is built: cells are visited in ascending
order and their owned sub-cells appended to the finished row, so nothing of size
`n_cells * max_runs` is ever materialized. The execution plan selects how
many cells are resolved together, and because cells are independent it changes
the working set without changing anything published.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.upper_envelope.segment_envelope import refine_segment_envelope
from lcm.typing import Float1D, Float2D, ScalarInt
from tests.conftest import EXACT_KERNEL_SKIP_REASON, assert_agrees_to_ulp

pytestmark = pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)


def _folded_row(
    *, n_links: int, n_per_link: int, seed: int = 0
) -> tuple[Float1D, Float1D, Float1D]:
    """A value correspondence folded into `n_links` overlapping monotone runs."""
    rng = np.random.default_rng(seed=seed)
    grids, policies, values = [], [], []
    for link in range(n_links):
        start = 0.35 * link
        grid = np.linspace(start, start + 1.6, n_per_link)
        slope = 1.0 + 0.7 * link
        intercept = 0.4 * link
        grids.append(grid)
        values.append(intercept + slope * grid)
        policies.append(0.2 + 0.3 * link + 0.05 * rng.standard_normal(n_per_link))
    return (
        jnp.asarray(np.concatenate(grids)),
        jnp.asarray(np.concatenate(policies)),
        jnp.asarray(np.concatenate(values)),
    )


def _capacity_by_row_arrays(
    *, jaxpr_text: str, row_extents: set[int], max_runs: int
) -> dict[str, int]:
    """Count arrays carrying a capacity axis together with a whole-row axis.

    Any shape holding `max_runs` alongside the candidate or cell count is the
    class-level product, whichever way round its axes happen to sit and however
    many outer axes production's `vmap`s have added.
    """
    counts: dict[str, int] = {}
    for token in set(re.findall(r"(?:f32|f64|i32|bool)\[[\d,]+\]", jaxpr_text)):
        axes = [int(extent) for extent in re.findall(r"\d+", token)]
        if max_runs in axes and row_extents.intersection(axes):
            counts[token] = jaxpr_text.count(token)
    return counts


@pytest.mark.parametrize("n_rows", [None, 1, 3])
@pytest.mark.parametrize("cell_width", [1, 3])
def test_no_capacity_by_row_array_is_materialized(
    *, cell_width: int, n_rows: int | None
) -> None:
    """No array pairs the run capacity with a whole-row axis, at any row count.

    The workspace has to be bounded by the chunk, so a shape must not grow with
    the row's length. Production maps rows over the refinement, and an array
    that already pairs capacity with the row survives that map multiplied by the
    row count — so the single-row and mapped programs are both checked.
    """
    max_runs = 4
    grid, policy, value = _folded_row(n_links=max_runs, n_per_link=3)
    n_candidates = len(grid)
    n_cells = int(len(np.unique(np.asarray(grid))) - 1)
    assert max_runs not in {n_candidates, n_cells}, "the axes must stay tellable apart"

    # keyword-only-exempt: library-callback=jax.vmap
    def refine(
        g: Float1D, p: Float1D, v: Float1D
    ) -> tuple[Float1D, Float1D, Float1D, ScalarInt]:
        return refine_segment_envelope(
            arithmetic="certified",
            endog_grid=g,
            policy=p,
            value=v,
            n_refined=24,
            max_runs=max_runs,
            cell_width=cell_width,
        )

    if n_rows is None:
        jaxpr = jax.make_jaxpr(refine)(grid, policy, value)
    else:

        def stack(row: Float1D) -> Float2D:
            return jnp.stack([row] * n_rows)

        jaxpr = jax.make_jaxpr(jax.vmap(refine))(
            stack(grid), stack(policy), stack(value)
        )

    offenders = _capacity_by_row_arrays(
        jaxpr_text=str(jaxpr), row_extents={n_candidates, n_cells}, max_runs=max_runs
    )
    assert offenders == {}, offenders


@pytest.mark.parametrize("cell_width", [1, 2, 3, 5, 11])
def test_the_published_row_does_not_depend_on_the_chunk(cell_width: int) -> None:
    """Every chunk size preserves quantities and the exact `n_kept` decision.

    Cells are independent, so the chunk is a partition of the same computation.
    Compiler vectorization may move a quantity by a few representable neighbours.
    """
    max_runs = 4
    grid, policy, value = _folded_row(n_links=max_runs, n_per_link=3, seed=1)

    def refine(batch: int) -> tuple[Float1D, Float1D, Float1D, ScalarInt]:
        return jax.jit(
            lambda g, p, v: refine_segment_envelope(
                arithmetic="certified",
                endog_grid=g,
                policy=p,
                value=v,
                n_refined=32,
                max_runs=max_runs,
                cell_width=batch,
            )
        )(grid, policy, value)

    reference = refine(1)
    got = refine(cell_width)
    assert_agrees_to_ulp(
        got=np.stack(got[:3]), expected=np.stack(reference[:3]), n_ulp=4
    )
    np.testing.assert_array_equal(np.asarray(got[3]), np.asarray(reference[3]))
