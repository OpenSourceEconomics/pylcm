from collections.abc import Sequence
from types import MappingProxyType

import jax
import jax.numpy as jnp

from _lcm.params.sequence_leaf import SequenceLeaf
from _lcm.utils.containers import (
    ensure_containers_are_immutable,
)
from _lcm.utils.namespace import flatten_regime_namespace


def test_construction_from_list() -> None:
    leaf = SequenceLeaf([1, 2, 3])
    assert isinstance(leaf.data, tuple)
    assert leaf.data == (1, 2, 3)


def test_construction_from_tuple() -> None:
    leaf = SequenceLeaf((1, 2, 3))
    assert isinstance(leaf.data, tuple)
    assert leaf.data == (1, 2, 3)


def test_construction_freezes_nested_dicts() -> None:
    leaf = SequenceLeaf([{"a": 1}])
    assert isinstance(leaf.data[0], MappingProxyType)


def test_construction_freezes_nested_lists() -> None:
    leaf = SequenceLeaf([[1, 2]])
    assert isinstance(leaf.data[0], tuple)


def test_repr() -> None:
    leaf = SequenceLeaf([1, 2])
    assert repr(leaf) == "SequenceLeaf([1, 2])"


def test_eq_equal() -> None:
    a = SequenceLeaf([1, 2])
    b = SequenceLeaf([1, 2])
    assert a == b


def test_eq_not_equal() -> None:
    a = SequenceLeaf([1, 2])
    b = SequenceLeaf([3, 4])
    assert a != b


def test_eq_not_sequence_leaf() -> None:
    leaf = SequenceLeaf([1, 2])
    assert leaf != [1, 2]


def test_hashable() -> None:
    leaf = SequenceLeaf([1, 2, 3])
    assert hash(leaf) == hash((1, 2, 3))


def test_equal_leaves_have_same_hash() -> None:
    a = SequenceLeaf([1, 2])
    b = SequenceLeaf([1, 2])
    assert hash(a) == hash(b)


def test_usable_as_dict_key() -> None:
    leaf = SequenceLeaf([1, 2])
    d = {leaf: "value"}
    assert d[SequenceLeaf([1, 2])] == "value"


def test_jax_tree_leaves() -> None:
    leaf = SequenceLeaf([jnp.array(1.0), jnp.array(2.0)])
    leaves = jax.tree.leaves(leaf)
    assert len(leaves) == 2
    assert float(leaves[0]) == 1.0
    assert float(leaves[1]) == 2.0


def test_jax_tree_map_roundtrip() -> None:
    leaf = SequenceLeaf([jnp.array(1.0), jnp.array(2.0)])
    doubled = jax.tree.map(lambda v: v * 2, leaf)
    assert isinstance(doubled, SequenceLeaf)
    assert float(doubled.data[0]) == 2.0
    assert float(doubled.data[1]) == 4.0


def test_immutable_sequence_leaf_already_frozen() -> None:
    leaf = SequenceLeaf([1, 2])
    result = ensure_containers_are_immutable({"leaf": leaf})
    inner = result["leaf"]
    assert isinstance(inner, SequenceLeaf)
    assert isinstance(inner.data, tuple)


def test_immutable_nested_dicts_inside_sequence_leaf() -> None:
    leaf = SequenceLeaf([{"inner": 1}])
    result = ensure_containers_are_immutable({"leaf": leaf})
    inner = result["leaf"]
    assert isinstance(inner, SequenceLeaf)
    assert isinstance(inner.data, tuple)
    assert isinstance(inner.data[0], MappingProxyType)


def test_immutable_sequence_leaf_nested_inside_larger_dict() -> None:
    data = {
        "regime": {
            "param": SequenceLeaf([1, 2]),
        },
    }
    result = ensure_containers_are_immutable(data)
    inner = result["regime"]["param"]
    assert isinstance(inner, SequenceLeaf)
    assert isinstance(inner.data, tuple)


def test_not_a_sequence() -> None:
    leaf = SequenceLeaf([1, 2])
    assert not isinstance(leaf, Sequence)


def test_flatten_regime_namespace_treats_sequence_leaf_as_leaf() -> None:
    leaf = SequenceLeaf([1, 2])
    data = {"regime": {"param": leaf, "scalar": 3.0}}
    result = flatten_regime_namespace(data)
    assert result["regime__param"] is leaf
    assert result["regime__scalar"] == 3.0
