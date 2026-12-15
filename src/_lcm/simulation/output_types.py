"""Check the structure of a JAX output before the engine relies on it.

JAX returns program outputs, compiled output descriptors and traced values as a
general pytree. Each function here checks one expected container shape at run
time and returns the value typed as that shape, so a program that publishes
another structure fails here instead of further on.
"""

from typing import TypeIs

# A program output, a compiled output descriptor, a traced value or a placed operand.
type _Output = object  # noqa: PAN001 - any value; each function checks the shape it returns


# keyword-only-exempt: primary-argument=value
def tuple_of[L](
    value: _Output, *, leaf: type[L], length: int | None = None
) -> tuple[L, ...]:
    """Return `value` as a tuple whose items are all `leaf`, of `length` if given."""
    if not _is_tuple_of(value, leaf=leaf) or (
        length is not None and len(value) != length
    ):
        msg = (
            f"Expected a tuple of {length or 'any number of'} {leaf.__name__} "
            f"items, got {type(value).__name__}."
        )
        raise TypeError(msg)
    return value


# keyword-only-exempt: primary-argument=value
def mapping_of[L](value: _Output, *, leaf: type[L]) -> frozendict[str, L]:
    """Return `value` as a frozendict from names to `leaf` items."""
    if not _is_mapping_of(value, leaf=leaf):
        msg = (
            f"Expected a frozendict of {leaf.__name__} items, "
            f"got {type(value).__name__}."
        )
        raise TypeError(msg)
    return value


# keyword-only-exempt: primary-argument=value
def nested_mapping_of[L](
    value: _Output, *, leaf: type[L]
) -> frozendict[str, frozendict[str, L]]:
    """Return `value` as a frozendict of frozendicts from names to `leaf` items."""
    if not is_nested_mapping_of(value, leaf=leaf):
        msg = (
            f"Expected a frozendict of frozendicts of {leaf.__name__} items, "
            f"got {type(value).__name__}."
        )
        raise TypeError(msg)
    return value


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


# keyword-only-exempt: primary-argument=value
def is_nested_mapping_of[L](
    value: _Output, *, leaf: type[L]
) -> TypeIs[frozendict[str, frozendict[str, L]]]:
    """Whether `value` is a frozendict of frozendicts from names to `leaf` items."""
    return isinstance(value, frozendict) and all(
        isinstance(key, str) and _is_mapping_of(inner, leaf=leaf)
        for key, inner in value.items()
    )


# keyword-only-exempt: primary-argument=value
def _is_tuple_of[L](value: _Output, *, leaf: type[L]) -> TypeIs[tuple[L, ...]]:
    return isinstance(value, tuple) and all(isinstance(item, leaf) for item in value)


# keyword-only-exempt: primary-argument=value
def _is_mapping_of[L](value: _Output, *, leaf: type[L]) -> TypeIs[frozendict[str, L]]:
    return isinstance(value, frozendict) and all(
        isinstance(key, str) and isinstance(item, leaf) for key, item in value.items()
    )
