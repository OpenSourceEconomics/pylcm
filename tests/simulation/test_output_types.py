"""The output-shape checks hand on the value they check, and refuse any other shape."""

import pytest

from _lcm.simulation.output_types import is_nested_mapping_of, tree_mapping


def test_tree_mapping_hands_on_the_mapping_it_checks() -> None:
    mapping = frozendict({"a": 1, "b": 2})
    assert tree_mapping(mapping) is mapping
    with pytest.raises(TypeError, match="Expected a frozendict output, got tuple"):
        tree_mapping((1, 2))


def test_is_nested_mapping_of_tells_a_nested_mapping_from_other_shapes() -> None:
    assert is_nested_mapping_of(frozendict({"a": frozendict({"x": 1})}), leaf=int)
    assert not is_nested_mapping_of(frozendict({"a": 1}), leaf=int)
    assert not is_nested_mapping_of(frozendict({"a": frozendict({"x": "y"})}), leaf=int)
    assert not is_nested_mapping_of({"a": frozendict({"x": 1})}, leaf=int)
    assert not is_nested_mapping_of((frozendict({"x": 1}),), leaf=int)
