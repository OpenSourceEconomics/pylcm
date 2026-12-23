"""Container helpers the engine uses to keep its own data immutable.

`ensure_containers_are_immutable` converts nested mappings and sequences into
their frozen forms. `values_in_order` and `key_by_names` move between a
mapping and positions, taking the order from an explicit tuple of names: a
mapping carries names and no order, and JAX returns one sorted by key. The
remaining helpers — `find_duplicates`, `invert_regime_ids`, `first_non_none`,
`in_message_order` —
are the small lookups several build stages share.
"""

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping
from typing import Protocol, TypeVar, cast, overload, runtime_checkable

from _lcm.typing import FrozenJSONValue, JSONValue
from lcm.params import LeafEntry, UserLeafEntry, UserMappingLeaf, UserSequenceLeaf
from lcm.phased import Phased
from lcm.typing import ScalarInt

T = TypeVar("T")

# Items in the order their owner declared: a tuple, or the keys of a frozen
# mapping with any values.
type ItemsInOrder[Item, Value] = tuple[Item, ...] | frozendict[Item, Value]

# Items whose order a helper does not read: it orders them itself.
type ItemsAnyOrder[Item, Value] = (
    tuple[Item, ...] | frozenset[Item] | frozendict[Item, Value]
)

# A value inside a nested container: a leaf the caller stores, such as a grid, a
# function, an array or a params leaf, or a container of such values.
type _ContainerValue = object  # noqa: PAN001 - callers nest any leaf, and the conversion changes the container type at every level


@runtime_checkable
class _Items[K, V](Protocol):
    """The input boundary needs only the supplied key-value pairs."""

    def items(self) -> Iterable[tuple[K, V]]: ...


def ensure_containers_are_immutable[K, V](
    value: _Items[K, V],
) -> frozendict[K, V]:
    """Recursively convert mutable containers to immutable equivalents.

    Conversions:
        - dict/Mapping -> frozendict
        - list -> tuple
        - set -> frozenset

    This utility ensures deep immutability of nested data structures. Values that
    are already immutable throughout are returned as-is.

    Args:
        value: Any Mapping to convert.

    Returns:
        A frozendict containing the mapping's items, with all nested containers
        converted to their immutable equivalents.

    """
    frozen = frozendict((k, cast("V", _make_immutable(v))) for k, v in value.items())
    if isinstance(value, frozendict) and all(
        child is value[key] for key, child in frozen.items()
    ):
        return value
    return frozen


def freeze_json(value: _Items[str, JSONValue]) -> frozendict[str, FrozenJSONValue]:
    """Snapshot a decoded JSON object, including nested arrays and objects."""
    return frozendict((key, _freeze_json_value(child)) for key, child in value.items())


def thaw_json(value: JSONValue) -> JSONValue:
    """Return a JSON value with frozen objects and arrays as `dict` and `list`.

    A message that quotes a decoded value reads the same whether the reader
    froze it or not.
    """
    if isinstance(value, frozendict):
        return {key: thaw_json(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(child) for child in value]
    return value


def _freeze_json_value(value: JSONValue) -> FrozenJSONValue:
    if value is None or isinstance(value, str | int | float):
        return value
    if isinstance(value, _Items):
        return freeze_json(value)
    return tuple(_freeze_json_value(child) for child in value)


def by_position[Item, Value](
    *,
    items: ItemsAnyOrder[Item, Value],
    position: Callable[[Item], int | ScalarInt | tuple[int, ...]],
) -> tuple[Item, ...]:
    """Collect items by a unique position such as a regime ID.

    Ties would make a stable sort depend on the input traversal.

    Raises:
        ValueError: Two items were assigned the same position.
    """
    indexed: dict[tuple[int, ...], Item] = {}
    for item in items:
        rank = position(item)
        index = rank if isinstance(rank, tuple) else (int(rank),)
        if index in indexed:
            msg = f"Position {index} is assigned more than once."
            raise ValueError(msg)
        indexed[index] = item
    return tuple(indexed[index] for index in sorted(indexed))


def values_by_position[Key, Item](
    *,
    mapping: frozendict[Key, Item],
    position: Callable[[Item], int | ScalarInt | tuple[int, ...]],
) -> tuple[Item, ...]:
    """Collect a mapping's values by a unique position such as a regime ID.

    The mapping's own order is never read.

    Raises:
        ValueError: Two values were assigned the same position.
    """
    return tuple(
        mapping[key]
        for key in by_position(
            items=frozenset(mapping), position=lambda key: position(mapping[key])
        )
    )


def in_message_order[Item, Value](
    items: ItemsAnyOrder[Item, Value],
) -> tuple[Item, ...]:
    """Return items in the order a message lists them.

    A mapping carries no order, so a message that walks one takes its order from
    here. Strings sort as themselves. Any other item sorts by its type name and
    its `repr`, which keeps the order total for the mixed key types a validator
    has yet to report, where a bare `sorted` would raise `TypeError`.
    """
    return tuple(sorted(items, key=_message_order_key))


def _message_order_key[Item](item: Item) -> tuple[str, str]:
    return type(item).__qualname__, item if isinstance(item, str) else repr(item)


def unique_in_order[Item: Hashable, Value](
    items: ItemsInOrder[Item, Value],
) -> tuple[Item, ...]:
    """Keep the first occurrence of each item in a declared sequence."""
    seen: set[Item] = set()
    result: list[Item] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return tuple(result)


def values_in_order[K, V](
    *, mapping: frozendict[K, V], names: tuple[K, ...]
) -> tuple[V, ...]:
    """Return the values of `mapping` in the order of `names`.

    Args:
        mapping: Mapping whose values are wanted.
        names: Tuple of names that fixes the positions; exactly the keys of
            `mapping`, each once.

    Returns:
        Tuple of the values, one per name.

    Raises:
        KeyError: If a name is not a key of `mapping`.
        ValueError: If `mapping` has a key outside `names` or a name repeats.

    """
    values = tuple(mapping[name] for name in names)
    if len(mapping) != len(names) or len(set(names)) != len(names):
        # Shown in a message: sorted at the message boundary, by repr as keys
        # need not be orderable.
        keys = sorted(mapping, key=repr)  # noqa: MOR002 - message; repr order
        raise ValueError(
            f"names {names} must be exactly the mapping's keys {keys}, each once"
        )
    return values


def key_by_names[K, V](
    *, names: tuple[K, ...], values: tuple[V, ...]
) -> frozendict[K, V]:
    """Key positional `values` by the name at the same position of `names`.

    Raises:
        ValueError: If `values` and `names` differ in length.

    """
    return frozendict(zip(names, values, strict=True))


def without_key[K, V](*, mapping: frozendict[K, V], key: K) -> frozendict[K, V]:
    """Return `mapping` without `key`, which it must hold."""
    if key not in mapping:
        raise KeyError(key)
    return frozendict({name: value for name, value in mapping.items() if name != key})


def find_duplicates(*containers: tuple[T, ...]) -> frozenset[T]:
    """Return elements that appear more than once across all containers."""
    counts = Counter(*container for container in containers)
    return frozenset(v for v, count in counts.items() if count > 1)


def invert_regime_ids[K](
    mapping: frozendict[K, ScalarInt],
) -> frozendict[int, K]:
    """Return the inverse of a regime-name → id mapping, with Python-`int` keys.

    `@categorical` assigns `jnp.int32` scalars to class attributes, so
    `regime_names_to_ids` values are 0-d jax arrays — which aren't
    hashable and therefore can't serve as `dict` keys. This helper
    coerces each value to a Python `int` so the inverted lookup
    (`id → name`) is usable wherever JAX promotion isn't already
    happening.
    """
    return frozendict({int(v): k for k, v in mapping.items()})


def first_non_none(*args: T | None) -> T:
    """Return the first non-None argument.

    Args:
        *args: Arguments to check.

    Returns:
        The first non-None argument.

    Raises:
        ValueError: If all arguments are None.

    """
    for arg in args:
        if arg is not None:
            return arg
    raise ValueError("All arguments are None")


@overload
def _make_immutable(value: UserLeafEntry) -> LeafEntry: ...
@overload
def _make_immutable(value: _ContainerValue) -> _ContainerValue: ...
def _make_immutable(value: _ContainerValue) -> _ContainerValue:
    """Recursively convert a value to its immutable equivalent.

    A frozen params leaf entry is again a leaf entry: mappings become
    `frozendict`, lists become tuples, and leaves are returned as they are.
    """
    if isinstance(value, (UserMappingLeaf, UserSequenceLeaf)):
        return value  # already immutable by construction
    if isinstance(value, Phased):
        solve = _make_immutable(value.solve)
        simulate = (
            solve if value.simulate is value.solve else _make_immutable(value.simulate)
        )
        return (
            value
            if solve is value.solve and simulate is value.simulate
            else Phased(solve=solve, simulate=simulate)
        )
    if isinstance(value, Mapping):
        children = {key: _make_immutable(child) for key, child in value.items()}
        unchanged = isinstance(value, frozendict) and all(
            child is value[key] for key, child in children.items()
        )
        return value if unchanged else frozendict(children)
    if type(value) is tuple or isinstance(value, list):
        items = tuple(_make_immutable(child) for child in value)
        return (
            value
            if type(value) is tuple
            and all(child is value[i] for i, child in enumerate(items))
            else items
        )
    if isinstance(value, set):
        return frozenset(_make_immutable(v) for v in value)
    return value
