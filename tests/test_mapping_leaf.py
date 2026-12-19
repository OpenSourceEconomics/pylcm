from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from _lcm.solution.nbegm import _ProbeMappingLeaf
from _lcm.utils.containers import (
    ensure_containers_are_immutable,
)
from _lcm.utils.namespace import flatten_regime_namespace
from lcm.exceptions import InvalidParamsError
from lcm.params import (
    MappingLeaf,
    SequenceLeaf,
    UserMappingLeaf,
    UserSequenceLeaf,
    as_leaf,
)


def test_frozen_outer_containers_snapshot_mutable_children() -> None:
    child = {"value": [1]}
    source = frozendict({"row": (child,)})
    snapshot = ensure_containers_are_immutable(source)
    child["value"].append(2)
    assert snapshot == {"row": (frozendict({"value": (1,)}),)}
    assert isinstance(snapshot["row"][0], frozendict)


def test_construction_from_dict() -> None:
    leaf = MappingLeaf(frozendict({"a": 1, "b": 2}))
    assert isinstance(leaf.data, frozendict)
    assert leaf.data == {"a": 1, "b": 2}


def test_construction_from_frozendict() -> None:
    leaf = MappingLeaf(frozendict({"a": 1}))
    assert isinstance(leaf.data, frozendict)
    assert leaf.data == {"a": 1}


def test_construction_freezes_nested_dicts() -> None:
    leaf = MappingLeaf(frozendict({"outer": {"inner": 1}}))
    assert isinstance(leaf.data["outer"], frozendict)


def test_construction_freezes_nested_lists() -> None:
    leaf = MappingLeaf(frozendict({"items": [1, 2, 3]}))
    assert isinstance(leaf.data["items"], tuple)


def test_repr() -> None:
    leaf = MappingLeaf(frozendict({"x": 1}))
    assert repr(leaf) == "MappingLeaf({'x': 1})"


def test_eq_equal() -> None:
    a = MappingLeaf(frozendict({"x": 1}))
    b = MappingLeaf(frozendict({"x": 1}))
    assert a == b


def test_eq_not_equal() -> None:
    a = MappingLeaf(frozendict({"x": 1}))
    b = MappingLeaf(frozendict({"x": 2}))
    assert a != b


def test_eq_not_mapping_leaf() -> None:
    leaf = MappingLeaf(frozendict({"x": 1}))
    assert leaf != {"x": 1}


def test_jax_tree_leaves() -> None:
    leaf = MappingLeaf(frozendict({"b": jnp.array(2.0), "a": jnp.array(1.0)}))
    leaves = jax.tree.leaves(leaf)
    assert len(leaves) == 2
    assert {float(value) for value in leaves} == {1.0, 2.0}


def test_probe_leaf_maps_its_single_fill_by_name() -> None:
    leaf = _ProbeMappingLeaf(jnp.array(2.0))
    ((path, value),) = jax.tree_util.tree_leaves_with_path(leaf)
    assert jax.tree_util.keystr(path) == ".value"
    assert float(value) == 2.0
    doubled = jax.tree.map(lambda x: x * 2, leaf)
    assert float(doubled.data["arbitrary"]) == 4.0


def test_probe_leaf_reconstructs_abstract_children_without_rebinding() -> None:
    value = jnp.array([2.0, 3.0])
    structure = jax.tree.structure(_ProbeMappingLeaf(value))
    abstract = jax.ShapeDtypeStruct(value.shape, value.dtype)
    for child in (abstract, object()):
        probe = structure.unflatten([child])
        assert probe.value is probe.data["symbolic"] is child
        with pytest.raises(AttributeError):
            setattr(probe, "value", value)  # noqa: B010 - exercise the read-only binding

    result = jax.eval_shape(lambda leaf: leaf, structure.unflatten([abstract]))
    assert result.value == abstract


def test_mapping_leaf_keeps_named_jax_paths() -> None:
    for wrapper in (UserMappingLeaf, MappingLeaf):
        leaf = wrapper(frozendict({"b": jnp.array(2.0), "a": jnp.array(1.0)}))
        paths = {
            jax.tree_util.keystr(path): float(value)
            for path, value in jax.tree_util.tree_leaves_with_path(leaf)
        }
        assert paths == {".data['a']": 1.0, ".data['b']": 2.0}


def test_sequence_leaf_keeps_named_jax_paths() -> None:
    for wrapper in (UserSequenceLeaf, SequenceLeaf):
        leaf = wrapper((jnp.array(2.0), jnp.array(1.0)))
        paths = {
            jax.tree_util.keystr(path): float(value)
            for path, value in jax.tree_util.tree_leaves_with_path(leaf)
        }
        assert paths == {".data[0]": 2.0, ".data[1]": 1.0}


def test_jax_tree_map_roundtrip() -> None:
    leaf = MappingLeaf(frozendict({"x": jnp.array(1.0), "y": jnp.array(2.0)}))
    doubled = jax.tree.map(lambda v: v * 2, leaf)
    assert isinstance(doubled, MappingLeaf)
    assert float(doubled.data["x"]) == 2.0
    assert float(doubled.data["y"]) == 4.0


def test_immutable_mapping_leaf_already_frozen() -> None:
    leaf = MappingLeaf(frozendict({"a": 1}))
    result = ensure_containers_are_immutable({"leaf": leaf})
    inner = result["leaf"]
    assert isinstance(inner, MappingLeaf)
    assert isinstance(inner.data, frozendict)


def test_immutable_nested_dicts_inside_mapping_leaf() -> None:
    leaf = MappingLeaf(frozendict({"outer": {"inner": 1}}))
    result = ensure_containers_are_immutable({"leaf": leaf})
    inner = result["leaf"]
    assert isinstance(inner, MappingLeaf)
    assert isinstance(inner.data, frozendict)
    assert isinstance(inner.data["outer"], frozendict)


def test_immutable_mapping_leaf_nested_inside_larger_dict() -> None:
    data = {
        "regime": {
            "param": MappingLeaf(frozendict({"x": 1})),
        },
    }
    result = ensure_containers_are_immutable(data)
    assert isinstance(result["regime"], frozendict)
    inner = result["regime"]["param"]
    assert isinstance(inner, MappingLeaf)
    assert isinstance(inner.data, frozendict)


def test_not_a_mapping() -> None:
    leaf = MappingLeaf(frozendict({"a": 1}))
    assert not isinstance(leaf, Mapping)


def test_flatten_regime_namespace_treats_mapping_leaf_as_leaf() -> None:
    leaf = MappingLeaf(frozendict({"x": 1, "y": 2}))
    data = {"regime": {"param": leaf, "scalar": 3.0}}
    result = flatten_regime_namespace(data)
    assert result["regime__param"] is leaf
    assert result["regime__scalar"] == 3.0


def test_as_leaf_mapping() -> None:
    """`as_leaf` of a Mapping returns the boundary `UserMappingLeaf` variant."""
    result = as_leaf({"a": 1})
    assert isinstance(result, UserMappingLeaf)
    assert not isinstance(result, MappingLeaf)
    assert result.data == {"a": 1}


def test_as_leaf_frozendict() -> None:
    """`as_leaf` of a `frozendict` returns the boundary `UserMappingLeaf`."""
    result = as_leaf(frozendict({"a": 1}))
    assert isinstance(result, UserMappingLeaf)
    assert not isinstance(result, MappingLeaf)


def test_as_leaf_list() -> None:
    """`as_leaf` of a list returns the boundary `UserSequenceLeaf` variant."""
    result = as_leaf([1, 2, 3])
    assert isinstance(result, UserSequenceLeaf)
    assert not isinstance(result, SequenceLeaf)
    assert result.data == (1, 2, 3)


def test_as_leaf_tuple() -> None:
    """`as_leaf` of a tuple returns the boundary `UserSequenceLeaf` variant."""
    result = as_leaf((1, 2))
    assert isinstance(result, UserSequenceLeaf)
    assert not isinstance(result, SequenceLeaf)
    assert result.data == (1, 2)


@pytest.mark.parametrize(
    "leaf",
    [
        UserMappingLeaf({"x": 1}),
        MappingLeaf(frozendict({"x": 1})),
        UserSequenceLeaf([1]),
        SequenceLeaf((1,)),
        _ProbeMappingLeaf(jnp.asarray(1.0)),
    ],
)
def test_leaf_payload_cannot_be_replaced_or_deleted(
    *, leaf: UserMappingLeaf | UserSequenceLeaf
) -> None:
    """Freezing the nested containers must also protect their binding."""
    attr = "data"
    for candidate in (leaf, jax.tree.map(lambda x: x, leaf)):
        with pytest.raises(AttributeError):
            setattr(candidate, attr, candidate.data)
        with pytest.raises(AttributeError):
            delattr(candidate, attr)


@pytest.mark.parametrize("export", [False, True], ids=["locked-owner", "buffer"])
def test_as_leaf_snapshots_nested_host_parameters(*, export: bool) -> None:
    owner = np.array([3, 5], dtype=np.float32)
    writer = owner.view()
    owner.flags.writeable = False
    source = np.frombuffer(memoryview(owner), dtype=owner.dtype) if export else owner
    captured = as_leaf({"nested": UserSequenceLeaf((source, source))})
    writer[0] = 17
    nested = captured.data["nested"]
    assert isinstance(nested, UserSequenceLeaf)
    first, second = nested.data
    assert isinstance(first, np.ndarray)
    assert first is second
    assert not first.flags.writeable
    np.testing.assert_array_equal(first, [3, 5])


def test_as_leaf_detaches_series_values_and_index() -> None:
    amounts = np.array([1.0, 2.0])
    labels = np.array([10, 20])
    series = pd.Series(
        amounts, index=pd.Index(labels, name="age", copy=False), copy=False
    )
    captured = as_leaf((series,))
    amounts[0] = 9.0
    labels[1] = 30
    series.index.name = "changed"
    stored = captured.data[0]
    assert isinstance(stored, pd.Series)
    pd.testing.assert_series_equal(
        stored, pd.Series([1.0, 2.0], index=pd.Index([10, 20], name="age"))
    )


def test_as_leaf_reconstruction_preserves_opaque_and_array_children() -> None:
    structure = jax.tree.structure(as_leaf({"nested": as_leaf((1,))}))
    for child in (object(), np.array([3, 5])):
        rebuilt = structure.unflatten([child])
        assert jax.tree.leaves(rebuilt)[0] is child


class _TaggedSequence(UserSequenceLeaf):
    pass


class _TaggedMapping(UserMappingLeaf):
    pass


@pytest.mark.parametrize("dtype", ["U1", "complex64", "object"])
def test_as_leaf_rejects_nonnumeric_arrays_in_wrappers(dtype: str) -> None:
    nested = UserSequenceLeaf((1, np.zeros(2, dtype=dtype)))
    with pytest.raises(InvalidParamsError, match=r"as_leaf.*\['table'\]\[1\]"):
        as_leaf({"table": nested})


@pytest.mark.parametrize("wrapper", [_TaggedSequence((1,)), _TaggedMapping({"x": 1})])
def test_as_leaf_rejects_nested_subclasses(
    wrapper: UserMappingLeaf | UserSequenceLeaf,
) -> None:
    with pytest.raises(InvalidParamsError, match=r"as_leaf.*\['table'\]\[1\].*as_leaf"):
        as_leaf({"table": UserSequenceLeaf((1, wrapper))})


def test_as_leaf_rejects_array_in_object_series() -> None:
    cells = pd.Series([1.0, np.array(2.0)], dtype=object)
    with pytest.raises(InvalidParamsError, match=r"as_leaf.*\[0\].*\[1\]"):
        as_leaf((cells,))


def test_as_leaf_accepts_numeric_object_series() -> None:
    cells = pd.Series([1.0, 2.0], dtype=object)
    stored = as_leaf((cells,)).data[0]
    assert isinstance(stored, pd.Series)
    pd.testing.assert_series_equal(stored, cells)


@pytest.mark.parametrize("dtype", ["bool", "int32", "uint32", "float32", "float64"])
def test_as_leaf_keeps_numeric_arrays_in_canonical_wrappers(dtype: str) -> None:
    owner = np.zeros(2, dtype=dtype)
    nested = MappingLeaf(frozendict({"x": SequenceLeaf((owner,))}))
    stored = as_leaf({"table": nested}).data["table"]
    assert isinstance(stored, MappingLeaf)
    child = stored.data["x"]
    assert isinstance(child, SequenceLeaf)
    copied = child.data[0]
    assert isinstance(copied, np.ndarray)
    assert not np.shares_memory(copied, owner)
    np.testing.assert_array_equal(copied, owner, strict=True)
