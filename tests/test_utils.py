import copy
import pickle
from functools import partial

import cloudpickle
import pytest

from _lcm.utils.containers import (
    ensure_containers_are_immutable,
    find_duplicates,
    key_by_names,
    values_by_position,
    values_in_order,
)
from _lcm.utils.shared_cache import SharedCache


def test_ensure_containers_are_immutable_simple_dict() -> None:
    """Test conversion of a simple dict to frozendict."""
    data = {"a": 1, "b": 2}
    result = ensure_containers_are_immutable(data)
    assert isinstance(result, frozendict)
    assert result["a"] == 1
    assert result["b"] == 2


def test_ensure_containers_are_immutable_nested_dict() -> None:
    """Test conversion of nested dicts to frozendict."""
    data = {"outer": {"inner": 1}}
    result = ensure_containers_are_immutable(data)
    assert isinstance(result, frozendict)
    assert isinstance(result["outer"], frozendict)
    assert result["outer"]["inner"] == 1


def test_ensure_containers_are_immutable_list_to_tuple() -> None:
    """Test conversion of lists to tuples."""
    data = {"items": [1, 2, 3]}
    result = ensure_containers_are_immutable(data)
    assert isinstance(result["items"], tuple)
    assert result["items"] == (1, 2, 3)


def test_ensure_containers_are_immutable_nested_list() -> None:
    """Test conversion of nested lists to tuples."""
    data = {"items": [[1, 2], [3, 4]]}
    result = ensure_containers_are_immutable(data)
    assert isinstance(result["items"], tuple)
    assert isinstance(result["items"][0], tuple)
    assert result["items"] == ((1, 2), (3, 4))


def test_ensure_containers_are_immutable_set_to_frozenset() -> None:
    """Test conversion of sets to frozensets."""
    data = {"items": {1, 2, 3}}
    result = ensure_containers_are_immutable(data)
    assert isinstance(result["items"], frozenset)
    assert result["items"] == frozenset({1, 2, 3})


def test_ensure_containers_are_immutable_already_immutable() -> None:
    """Test that already immutable containers are preserved."""
    data = frozendict({"a": (1, 2), "b": frozenset({3, 4})})
    result = ensure_containers_are_immutable(data)
    assert isinstance(result, frozendict)
    assert isinstance(result["a"], tuple)
    assert isinstance(result["b"], frozenset)


def test_ensure_containers_are_immutable_mixed() -> None:
    """Test conversion of mixed nested structures."""
    data = {
        "dict": {"nested": 1},
        "list": [1, 2],
        "set": {3, 4},
        "scalar": 5,
    }
    result = ensure_containers_are_immutable(data)
    assert isinstance(result, frozendict)
    assert isinstance(result["dict"], frozendict)
    assert isinstance(result["list"], tuple)
    assert isinstance(result["set"], frozenset)
    assert result["scalar"] == 5


def test_find_duplicates_singe_container_no_duplicates() -> None:
    assert find_duplicates([1, 2, 3, 4, 5]) == set()


def test_find_duplicates_single_container_with_duplicates() -> None:
    assert find_duplicates([1, 2, 3, 4, 5, 5]) == {5}


def test_find_duplicates_multiple_containers_no_duplicates() -> None:
    assert find_duplicates([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) == set()


def test_find_duplicates_multiple_containers_with_duplicates() -> None:
    assert find_duplicates([1, 2, 3, 4, 5, 5], [6, 7, 8, 9, 10, 5]) == {5}


def test_values_in_order_follows_the_names_not_the_mapping() -> None:
    mapping = frozendict(a=1, b=2, c=3)

    assert values_in_order(mapping=mapping, names=("c", "a", "b")) == (3, 1, 2)


def test_values_in_order_rejects_a_missing_name() -> None:
    with pytest.raises(KeyError, match="d"):
        values_in_order(mapping=frozendict(a=1, b=2), names=("a", "d"))


@pytest.mark.parametrize(
    "names",
    [pytest.param(("a",), id="key-outside-names"), pytest.param(("a", "a"), id="dup")],
)
def test_values_in_order_requires_names_to_be_exactly_the_keys(
    names: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError, match="exactly"):
        values_in_order(mapping=frozendict(a=1, b=2), names=names)


def test_key_by_names_pairs_values_with_names_in_order() -> None:
    result = key_by_names(names=("z", "a"), values=(1, 2))

    assert result == frozendict(z=1, a=2)
    assert isinstance(result, frozendict)


def test_key_by_names_rejects_a_length_mismatch() -> None:
    with pytest.raises(ValueError, match="zip"):
        key_by_names(names=("a", "b"), values=(1,))


def test_a_shared_cache_pickles_and_copies_as_an_empty_cache() -> None:
    """A cache belongs to the process that filled it, never to a copy or pickle."""
    cache: SharedCache[str, int] = SharedCache()
    cache.get_or_build(key="a", build=partial(int, 1))
    for copied in (
        pickle.loads(pickle.dumps(cache)),
        cloudpickle.loads(cloudpickle.dumps(cache)),
        copy.copy(cache),
        copy.deepcopy(cache),
    ):
        assert copied is not cache
        assert copied.entries == frozendict()
    assert cache.entries == frozendict({"a": 1})


def _rank(value: str) -> int:
    return {"low": 0, "mid": 1, "high": 2}[value]


def test_values_by_position_orders_by_position_not_by_insertion() -> None:
    mapping = frozendict({"c": "high", "a": "low", "b": "mid"})
    assert values_by_position(mapping=mapping, position=_rank) == (
        "low",
        "mid",
        "high",
    )


def test_values_by_position_refuses_a_shared_position() -> None:
    with pytest.raises(ValueError, match="assigned more than once"):
        values_by_position(mapping=frozendict({"a": "low", "b": "low"}), position=_rank)
