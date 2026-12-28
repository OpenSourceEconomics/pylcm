import copy
import operator
import pickle
import subprocess
import sys
import threading
from collections.abc import Callable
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
from lcm._solver_api.shared_cache import SharedCache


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
    assert find_duplicates((1, 2, 3, 4, 5)) == set()


def test_find_duplicates_single_container_with_duplicates() -> None:
    assert find_duplicates((1, 2, 3, 4, 5, 5)) == {5}


def test_find_duplicates_multiple_containers_no_duplicates() -> None:
    assert find_duplicates((1, 2, 3, 4, 5), (6, 7, 8, 9, 10)) == set()


def test_find_duplicates_multiple_containers_with_duplicates() -> None:
    assert find_duplicates((1, 2, 3, 4, 5, 5), (6, 7, 8, 9, 10, 5)) == {5}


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


def test_a_bounded_shared_cache_keeps_the_most_recently_used_entries() -> None:
    """With `max_entries`, a hit moves its key last and a build evicts the oldest."""
    cache: SharedCache[str, int] = SharedCache(max_entries=2)
    cache.get_or_build(key="a", build=partial(int, 1))
    cache.get_or_build(key="b", build=partial(int, 2))
    cache.get_or_build(key="a", build=partial(int, 9))
    cache.get_or_build(key="c", build=partial(int, 3))
    assert tuple(cache.entries.items()) == (("a", 1), ("c", 3))


def test_a_bounded_shared_cache_replaces_a_rejected_entry() -> None:
    """An entry `accept` rejects is built again and stored under its key."""
    cache: SharedCache[str, int] = SharedCache(max_entries=2)
    cache.get_or_build(key="a", build=partial(int, 1))
    rebuilt = cache.get_or_build(key="a", build=partial(int, 2), accept=_is_two)
    assert (rebuilt, cache.entries) == (2, frozendict({"a": 2}))


def _is_two(value: int) -> bool:
    return value == 2


@pytest.mark.parametrize("max_entries", [0, -1, True])
def test_a_shared_cache_refuses_a_bound_that_is_no_positive_count(
    max_entries: int,
) -> None:
    """A bound must be a positive integer."""
    with pytest.raises(ValueError, match="max_entries"):
        SharedCache(max_entries=max_entries)


def test_a_bounded_shared_cache_copies_as_an_empty_cache_of_the_same_bound() -> None:
    """A copy starts empty and keeps the bound."""
    cache: SharedCache[str, int] = SharedCache(max_entries=1)
    cache.get_or_build(key="a", build=partial(int, 1))
    copied = pickle.loads(pickle.dumps(cache))
    copied.get_or_build(key="b", build=partial(int, 2))
    copied.get_or_build(key="c", build=partial(int, 3))
    assert copied.entries == frozendict({"c": 3})


def _length(value: str) -> int:
    return len(value)


def test_a_weight_bounded_shared_cache_drops_the_least_recently_used_weight() -> None:
    """With `max_weight`, the oldest entries go until the kept weights fit."""
    cache: SharedCache[str, str] = SharedCache(max_weight=5, weight=_length)
    cache.get_or_build(key="a", build=partial(str, "xx"))
    cache.get_or_build(key="b", build=partial(str, "yy"))
    cache.get_or_build(key="a", build=partial(str, "never"))
    cache.get_or_build(key="c", build=partial(str, "zz"))
    assert tuple(cache.entries.items()) == (("a", "xx"), ("c", "zz"))


def test_an_entry_heavier_than_the_bound_is_returned_and_not_kept() -> None:
    """A value that cannot fit is handed to its caller; the cache ends empty."""
    cache: SharedCache[str, str] = SharedCache(max_weight=2, weight=_length)
    cache.get_or_build(key="a", build=partial(str, "x"))
    assert cache.get_or_build(key="b", build=partial(str, "yyy")) == "yyy"
    assert cache.entries == frozendict()


def test_both_bounds_of_a_shared_cache_hold_together() -> None:
    """The count bound and the weight bound each evict the oldest entry."""
    cache: SharedCache[str, str] = SharedCache(
        max_entries=2, max_weight=3, weight=_length
    )
    for key, value in (("a", "x"), ("b", "y"), ("c", "z"), ("d", "www")):
        cache.get_or_build(key=key, build=partial(str, value))
    assert tuple(cache.entries.items()) == (("d", "www"),)


@pytest.mark.parametrize(
    ("max_weight", "weight"), [(4, None), (None, _length), (0, _length)]
)
def test_a_shared_cache_refuses_half_a_weight_bound(
    *, max_weight: int | None, weight: Callable[[str], int] | None
) -> None:
    """A weight bound is a positive integer together with its weight function."""
    with pytest.raises(ValueError, match="max_weight"):
        SharedCache(max_weight=max_weight, weight=weight)


def test_a_weight_bounded_shared_cache_copies_as_an_empty_cache_of_its_bounds() -> None:
    """A copy starts empty and keeps the weight bound."""
    cache: SharedCache[str, str] = SharedCache(max_weight=2, weight=_length)
    cache.get_or_build(key="a", build=partial(str, "x"))
    copied = pickle.loads(pickle.dumps(cache))
    assert copied.entries == frozendict()
    copied.get_or_build(key="b", build=partial(str, "yy"))
    copied.get_or_build(key="c", build=partial(str, "zz"))
    assert copied.entries == frozendict({"c": "zz"})


def _starts_with_a(key: str) -> bool:
    return key.startswith("a")


@pytest.mark.parametrize("max_entries", [None, 3])
def test_a_shared_cache_discards_the_entries_of_selected_keys(
    max_entries: int | None,
) -> None:
    """`discard` drops the selected entries and keeps the order of use of the rest."""
    cache: SharedCache[str, int] = SharedCache(max_entries=max_entries)
    for key in ("a1", "b", "a2", "c"):
        cache.get_or_build(key=key, build=partial(int, 1))
    cache.discard(selected=_starts_with_a)
    assert cache.entries == frozendict({"b": 1, "c": 1})
    cache.get_or_build(key="d", build=partial(int, 2))
    cache.get_or_build(key="e", build=partial(int, 3))
    expected = (
        {"b": 1, "c": 1, "d": 2, "e": 3}
        if max_entries is None
        else {"c": 1, "d": 2, "e": 3}
    )
    assert cache.entries == frozendict(expected)


def test_a_build_outside_the_lock_does_not_make_another_key_wait() -> None:
    """A second key is built and kept while the first key's build is blocked."""
    cache: SharedCache[str, str] = SharedCache()
    started = threading.Event()
    release = threading.Event()

    def blocked() -> str:
        started.set()
        release.wait(timeout=30)
        return "slow"

    first = threading.Thread(
        target=partial(cache.get_or_build_outside_lock, key="a", build=blocked)
    )
    first.start()
    assert started.wait(timeout=5)
    second = threading.Thread(
        target=partial(
            cache.get_or_build_outside_lock, key="b", build=partial(str, "y")
        )
    )
    second.start()
    second.join(timeout=5)
    finished_while_first_was_blocked = not second.is_alive()
    release.set()
    first.join(timeout=5)
    second.join(timeout=5)

    assert finished_while_first_was_blocked
    assert cache.entries == frozendict({"b": "y", "a": "slow"})


def test_two_builds_of_one_key_outside_the_lock_keep_the_first_published() -> None:
    """The later builder drops its own value and returns the kept one."""
    cache: SharedCache[str, list[str]] = SharedCache()
    started = threading.Event()
    release = threading.Event()
    results: list[list[str]] = []

    def blocked() -> list[str]:
        started.set()
        release.wait(timeout=30)
        return ["late"]

    def request(*, build: Callable[[], list[str]]) -> None:
        results.append(cache.get_or_build_outside_lock(key="a", build=build))

    first = threading.Thread(target=partial(request, build=blocked))
    first.start()
    assert started.wait(timeout=5)
    kept = cache.get_or_build_outside_lock(key="a", build=partial(list, ("early",)))
    release.set()
    first.join(timeout=5)

    assert kept == ["early"]
    assert results[0] is kept
    assert len(cache) == 1


def test_an_entry_turned_down_outside_the_lock_is_built_again_and_replaced() -> None:
    cache: SharedCache[str, str] = SharedCache()
    cache.get_or_build_outside_lock(key="a", build=partial(str, "old"))

    assert (
        cache.get_or_build_outside_lock(
            key="a", build=partial(str, "new"), accept=partial(operator.eq, "new")
        )
        == "new"
    )
    assert cache.entries == frozendict({"a": "new"})


def test_a_hit_outside_the_lock_is_a_use_and_does_not_build() -> None:
    """A hit moves the key to the most recently used end without building."""
    cache: SharedCache[str, str] = SharedCache(max_entries=2)
    for key in ("a", "b"):
        cache.get_or_build_outside_lock(key=key, build=partial(str, key))

    assert cache.get_or_build_outside_lock(key="a", build=_never_built) == "a"
    cache.get_or_build_outside_lock(key="c", build=partial(str, "c"))

    assert cache.entries == frozendict({"a": "a", "c": "c"})


def _never_built() -> str:
    raise AssertionError("a hit must not build")


def test_a_build_outside_the_lock_respects_the_weight_bound() -> None:
    """The least recently used weight goes; a too-heavy entry is not kept."""
    cache: SharedCache[str, str] = SharedCache(max_weight=3, weight=_length)
    for key, value in (("a", "x"), ("b", "yy"), ("c", "z")):
        cache.get_or_build_outside_lock(key=key, build=partial(str, value))

    assert cache.entries == frozendict({"b": "yy", "c": "z"})
    assert cache.get_or_build_outside_lock(key="d", build=partial(str, "wwww")) == (
        "wwww"
    )
    assert "d" not in cache.entries


@pytest.mark.parametrize(
    ("setup", "expected"),
    [
        # The import of `lcm` may add a handler to the root logger.
        ("", ("once", "WARNING:lcm:once")),
        ("root.handlers.clear()", ("once",)),
        (
            "root.handlers.clear(); logging.basicConfig(format='mine %(message)s')",
            ("mine once",),
        ),
        ("root.handlers.clear(); lcm_logger.propagate = False", ("once",)),
        (
            "root.handlers.clear(); lcm_logger.addHandler(logging.StreamHandler())",
            ("once",),
        ),
    ],
)
def test_script_prints_each_log_message_once(
    *, setup: str, expected: tuple[str, ...]
) -> None:
    """One line per message; the program's own handlers and settings stay."""
    script = f"""
import logging
import lcm
from _lcm.utils.logging import get_logger

root, lcm_logger = logging.getLogger(), logging.getLogger("lcm")
{setup}
before = (tuple(root.handlers), root.level, lcm_logger.propagate)
for _ in range(2):
    logger = get_logger(log_level="warning")
logger.warning("once")
assert before == (tuple(root.handlers), root.level, lcm_logger.propagate)
"""
    result = subprocess.run(  # noqa: S603 - the script is the literal above
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = tuple(line for line in result.stderr.splitlines() if line.endswith("once"))
    assert len(lines) == 1
    assert lines[0] in expected
