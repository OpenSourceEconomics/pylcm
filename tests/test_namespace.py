"""The params-qname depth grammar matches real flat param names.

A flat param qname is a `__`-joined tree path. `ParamsQnameDepth` names the
depth (number of tree levels) of each pattern the params machinery classifies
by length. These tests pin each named depth to a concrete qname of that
pattern, so a future change to one without the other fails loudly.
"""

import jax.numpy as jnp
import pytest
from dags.tree import qname_from_tree_path, tree_path_from_qname

from _lcm.utils.namespace import (
    ParamsQnameDepth,
    flatten_regime_namespace,
    unflatten_regime_namespace,
)


@pytest.mark.parametrize(
    ("tree_path", "expected_depth"),
    [
        (
            ("retirement", "labor_income", "slope"),
            ParamsQnameDepth.REGIME__FUNC__PARAM,
        ),
        (
            ("retirement", "retired", "next_health", "rate"),
            ParamsQnameDepth.REGIME__TARGETREGIME__FUNC__PARAM,
        ),
        (
            ("retired", "next_health", "rate"),
            ParamsQnameDepth.TARGETREGIME__FUNC__PARAM,
        ),
    ],
)
def test_params_qname_depth_matches_real_qname(
    *, tree_path: tuple[str, ...], expected_depth: int
) -> None:
    qname = qname_from_tree_path(tree_path)
    assert len(tree_path_from_qname(qname)) == expected_depth


def test_full_qname_function_and_per_target_depths_differ_by_one() -> None:
    """Inserting the target regime takes a plain function param one level
    deeper than its coarse, target-blind form."""
    assert (
        ParamsQnameDepth.REGIME__TARGETREGIME__FUNC__PARAM
        == ParamsQnameDepth.REGIME__FUNC__PARAM + 1
    )


def test_stripping_the_regime_prefix_preserves_per_target_depth() -> None:
    """The within-regime per-target qname is the full per-target qname minus
    its regime prefix — one level shallower."""
    assert (
        ParamsQnameDepth.TARGETREGIME__FUNC__PARAM
        == ParamsQnameDepth.REGIME__TARGETREGIME__FUNC__PARAM - 1
    )


def test_unflatten_regime_namespace_freezes_both_levels() -> None:
    result = unflatten_regime_namespace(frozendict({"alive__utility": 3}))
    assert isinstance(result, frozendict)
    assert isinstance(result["alive"], frozendict)
    assert result["alive"]["utility"] == 3


def test_flatten_regime_namespace_hands_on_each_leaf_unchanged() -> None:
    """Flattening renames leaves and never changes one, runtime grid points included."""
    points = jnp.array([1.0, 2.0, 4.0])
    discount = jnp.asarray(0.95)
    flat = flatten_regime_namespace(
        frozendict(
            {
                "alive": frozendict(
                    {
                        "wealth": frozendict({"points": points}),
                        "H": frozendict({"discount_factor": discount}),
                    }
                )
            }
        )
    )
    assert set(flat) == {"alive__wealth__points", "alive__H__discount_factor"}
    assert flat["alive__wealth__points"] is points
    assert flat["alive__H__discount_factor"] is discount
