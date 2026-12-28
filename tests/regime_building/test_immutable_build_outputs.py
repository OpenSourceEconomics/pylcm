"""Diagnostic reductions hand back immutable mappings that survive JAX transforms."""

import jax
import jax.numpy as jnp
import pytest

from _lcm.regime_building.diagnostics import _wrap_with_reduction
from lcm.typing import BoolND, FloatND, Int1D, RegimeName

_GRIDS = frozendict(dict.fromkeys(("x", "a"), jnp.arange(2, dtype=jnp.int32)))


def _intermediates(
    *, x: Int1D, a: Int1D
) -> tuple[FloatND, BoolND, FloatND, FloatND, frozendict[RegimeName, FloatND]]:
    cells = jnp.ix_(x, a)
    values = jnp.array([[1.0, jnp.nan], [2.0, 3.0]])[cells]
    feasible = jnp.array([[True, True], [False, True]])[cells]
    return (
        values,
        feasible,
        values,
        values,
        frozendict({"b": jnp.full(values.shape, 0.5)}),
    )


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_diagnostic_reductions_are_immutable_at_both_levels(*, jit: bool) -> None:
    """The reductions and their per-target probabilities are immutable mappings."""
    reduce = _wrap_with_reduction(func=_intermediates, variable_names=("x", "a"))
    out = (jax.jit(reduce) if jit else reduce)(**_GRIDS)
    assert (type(out), type(out["regime_probs"])) == (
        frozendict,
        frozendict,
    )


def test_diagnostic_reductions_round_trip_through_jax_tree_utilities() -> None:
    """Flattening and unflattening the reductions restores the same mappings."""
    reduce = _wrap_with_reduction(func=_intermediates, variable_names=("x", "a"))
    out = reduce(**_GRIDS)
    leaves, treedef = jax.tree_util.tree_flatten(out)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert (type(rebuilt), dict(rebuilt["regime_probs"]).keys()) == (
        frozendict,
        {"b"},
    )
