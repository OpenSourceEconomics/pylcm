"""Check the structure of a JAX output before the engine relies on it.

JAX returns program outputs, compiled output descriptors and traced values as a
general pytree. Each function here checks one expected container shape at run
time and returns the value typed as that shape, so a program that publishes
another structure fails here instead of further on.
"""

# A program output, a compiled output descriptor, a traced value or a placed operand.
type _Output = object  # noqa: PAN001 - any value; each function checks the shape it returns


def tuple_of[L](
    *, value: _Output, leaf: type[L], length: int | None = None
) -> tuple[L, ...]:
    """Return `value` as a tuple whose items are all `leaf`, of `length` if given."""
    items = _items_of(value=value, leaf=leaf)
    if items is None or (length is not None and len(items) != length):
        msg = (
            f"Expected a tuple of {length or 'any number of'} {leaf.__name__} "
            f"items, got {type(value).__name__}."
        )
        raise TypeError(msg)
    return items


def mapping_of[L](*, value: _Output, leaf: type[L]) -> frozendict[str, L]:
    """Return `value` as a frozendict from names to `leaf` items."""
    entries = _entries_of(value=value, leaf=leaf)
    if entries is None:
        msg = (
            f"Expected a frozendict of {leaf.__name__} items, "
            f"got {type(value).__name__}."
        )
        raise TypeError(msg)
    return entries


def nested_mapping_of[L](
    *, value: _Output, leaf: type[L]
) -> frozendict[str, frozendict[str, L]]:
    """Return `value` as a frozendict of frozendicts from names to `leaf` items."""
    nested = _nested_entries_of(value=value, leaf=leaf)
    if nested is None:
        msg = (
            f"Expected a frozendict of frozendicts of {leaf.__name__} items, "
            f"got {type(value).__name__}."
        )
        raise TypeError(msg)
    return nested


def tree_tuple[T](value: T | tuple[T, ...]) -> tuple[T, ...]:
    """Return a pytree value that must be a tuple node as that tuple."""
    if not isinstance(value, tuple):
        msg = f"Expected a tuple output, got {type(value).__name__}."
        raise TypeError(msg)
    return value


def tree_mapping[T](value: T | frozendict[str, T]) -> frozendict[str, T]:
    """Return a pytree value that must be a named mapping node as that mapping."""
    if not isinstance(value, frozendict):
        msg = f"Expected a frozendict output, got {type(value).__name__}."
        raise TypeError(msg)
    return value


def holds_nested_mapping_of[L](*, value: _Output, leaf: type[L]) -> bool:
    """Whether `value` is a frozendict of frozendicts from names to `leaf` items."""
    return _nested_entries_of(value=value, leaf=leaf) is not None


def _items_of[L](*, value: _Output, leaf: type[L]) -> tuple[L, ...] | None:
    """Return the items of a tuple of `leaf` items, or `None` for anything else."""
    if not isinstance(value, tuple):
        return None
    items = tuple(item for item in value if isinstance(item, leaf))
    return items if len(items) == len(value) else None


def _entries_of[L](*, value: _Output, leaf: type[L]) -> frozendict[str, L] | None:
    """Return a frozendict from names to `leaf` items, or `None` for anything else."""
    if not isinstance(value, frozendict):
        return None
    entries = frozendict(
        {
            key: item
            for key, item in value.items()
            if isinstance(key, str) and isinstance(item, leaf)
        }
    )
    return entries if len(entries) == len(value) else None


def _nested_entries_of[L](
    *, value: _Output, leaf: type[L]
) -> frozendict[str, frozendict[str, L]] | None:
    """Return a frozendict of `_entries_of` frozendicts, or `None` for anything else."""
    if not isinstance(value, frozendict):
        return None
    nested = frozendict(
        {
            key: inner
            for key, raw in value.items()
            if isinstance(key, str)
            and (inner := _entries_of(value=raw, leaf=leaf)) is not None
        }
    )
    return nested if len(nested) == len(value) else None
