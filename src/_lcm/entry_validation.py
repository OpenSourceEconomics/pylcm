"""Check every entry of a container a caller hands to a public entry point.

beartype checks a `Mapping[K, V]` argument by its first entry only, and a
`tuple[T, ...]` or `Sequence[T]` argument by one item drawn at random; a
`frozendict[K, V]` annotation it checks for the container type alone
(beartype/beartype#783). A wrong entry elsewhere passes the annotation and
surfaces later, if at all, as a failure inside the engine. The functions here
hold every entry, at every depth of nested mappings and tuples, to the
annotation the entry point declares, and describe each one that misses it, so
the entry point can refuse the input with its own error type.

What depends on the annotation alone is resolved once per annotation into a
`_Plan`: its plain-class alternatives, tested with one `isinstance`, its
container alternatives, whose entries are walked, and the rest, which
`beartype.door.is_bearable` decides. Every call still checks every entry.
"""

import dataclasses
import functools
import inspect
import re
from abc import ABCMeta
from collections.abc import Callable, ItemsView, Iterator, Mapping, Sequence
from enum import EnumType
from types import NoneType, UnionType
from typing import (
    Annotated,
    Any,
    Protocol,
    TypeAliasType,
    Union,
    get_args,
    get_origin,
    no_type_check,
    runtime_checkable,
)

import numpy as np
import pandas as pd
from beartype.door import is_bearable
from jaxtyping._array_types import _MetaAbstractArray

from _lcm.beartype_conf import PUBLIC_CONF
from _lcm.utils.error_messages import format_messages
from lcm._solver_api.shared_cache import SharedCache
from lcm.phased import Phased
from lcm.typing import DataclassInstance
lazy from lcm.params import UserMappingLeaf, UserSequenceLeaf, _parameter_errors
lazy from lcm.typing import UserParamsLeaf, UserParamsNode

_MAPPING_ORIGINS = frozenset({Mapping, dict, frozendict})
_SEQUENCE_ORIGINS = frozenset({Sequence, tuple, list})
# Metaclasses whose `isinstance` depends on the instance's type only.
_PLAIN_METACLASSES = frozenset({type, ABCMeta, EnumType})


@dataclasses.dataclass(frozen=True, kw_only=True)
class _MappingSpec:
    """A `Mapping[K, V]`-like alternative: its container type and entry plans."""

    origin: type[object]  # noqa: PAN001 - any class
    key: object  # noqa: PAN001 - an annotation object
    value: object  # noqa: PAN001 - an annotation object


@dataclasses.dataclass(frozen=True, kw_only=True)
class _PhasedSpec:
    """A `Phased[S, T]` alternative: the annotation of each phase's value."""

    solve: object  # noqa: PAN001 - an annotation object
    simulate: object  # noqa: PAN001 - an annotation object


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Field:
    """An attribute on the way to an entry, such as a `Phased` value's `solve`."""

    name: str


@dataclasses.dataclass(frozen=True, kw_only=True)
class _SequenceSpec:
    """A `tuple[T, ...]`, `tuple[A, B]` or `Sequence[T]`-like alternative."""

    origin: type[object]  # noqa: PAN001 - any class
    items: tuple[object, ...]  # noqa: PAN001 - annotation objects
    """One annotation per position of a fixed-length tuple; one for every item."""
    fixed: bool


# Compared and hashed by identity: `_plan` makes one per annotation.
@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _Plan:
    """What an annotation admits, resolved once per annotation."""

    hint: object  # noqa: PAN001 - any annotation object
    parameter_types: tuple[type[object], ...]  # noqa: PAN001 - classes with additional parameter storage checks
    plain: tuple[type[object], ...]  # noqa: PAN001 - any class
    """Classes whose instances the value's type alone decides (`_admits_type`)."""
    any_shape: tuple[type[object], ...]  # noqa: PAN001 - any class
    """jaxtyping array classes of any shape; the value's type and dtype decide them."""
    dependent: tuple[type[object], ...]  # noqa: PAN001 - any class
    """Other classes whose `isinstance` reads the value itself."""
    others: tuple[object, ...]  # noqa: PAN001 - annotation objects beartype decides
    mappings: tuple[_MappingSpec, ...]
    sequences: tuple[_SequenceSpec, ...]
    phased: tuple[_PhasedSpec, ...]


# What `_admits_array` has found, per plan, value type and dtype.
# What `_admits_array` has found, per plan, value type and dtype; bounded by the
# annotations, value types and dtypes in use.
_ARRAY_ADMITS: SharedCache[tuple[_Plan, type[object], np.dtype], bool] = (  # noqa: PAN001 - any supplied value's class
    SharedCache()
)


def mistyped_entries(*, label: str, value: object, hint: object) -> tuple[str, ...]:  # noqa: PAN001 - any supplied value and any annotation object
    """Describe each entry of `value` that misses the entry types `hint` declares.

    A value that is no mapping or tuple of a declared kind is left to the
    caller's own type check, which sees it whole.

    Args:
        label: How messages name the value, e.g. `"Model(regimes=...)"`.
        value: The supplied value.
        hint: Its declared annotation; aliases, `Annotated` and unions are
            looked through.

    Returns:
        One message per wrong entry; empty when every entry fits.

    """
    messages = _check(value=value, plan=_plan(hint), label=label, path=())
    return () if messages is None else messages


# The inner loop of every entry check; the claw's wrapper would double its cost.
@no_type_check
def _check(
    *,
    value: object,  # noqa: PAN001 - any supplied value
    plan: _Plan,
    label: str,
    path: tuple[object, ...],  # noqa: PAN001 - the keys and positions on the way
) -> tuple[str, ...] | None:
    """Describe the wrong entries of `value`; `None` if no alternative takes it."""
    if plan.parameter_types and isinstance(value, plan.parameter_types):
        return _parameter_errors(value=value, label=_label(label=label, path=path))
    if (
        _admits_type(plan=plan, kind=type(value))
        or (plan.any_shape and _admits_array(plan=plan, value=value))
        or isinstance(value, plan.dependent)
        or any(is_bearable(value, other, conf=PUBLIC_CONF) for other in plan.others)
    ):
        return ()
    # Unannotated locals: the claw would check each assignment.
    found = None
    for messages in _alternative_messages(
        value=value, plan=plan, label=label, path=path
    ):
        if not messages:
            return ()
        found = messages if found is None else found
    return found


# The inner loop of every entry check; the claw's wrapper would double its cost.
@no_type_check
def _alternative_messages(
    *,
    value: object,  # noqa: PAN001 - any supplied value
    plan: _Plan,
    label: str,
    path: tuple[object, ...],  # noqa: PAN001 - the keys and positions on the way
) -> Iterator[tuple[str, ...]]:
    """Describe the wrong entries per container alternative that takes `value`.

    Lazy: the caller stops at the first alternative that admits every entry.
    """
    for spec in plan.mappings:
        if isinstance(value, spec.origin) and isinstance(value, Mapping):
            yield _mapping_messages(
                entries=value.items(), spec=spec, label=label, path=path
            )
    if isinstance(value, tuple | list):
        for spec in plan.sequences:
            if isinstance(value, spec.origin) and (
                not spec.fixed or len(value) == len(spec.items)
            ):
                yield _sequence_messages(value=value, spec=spec, label=label, path=path)
    if isinstance(value, Phased):
        for spec in plan.phased:
            yield _phased_messages(value=value, spec=spec, label=label, path=path)


def _phased_messages(
    *,
    value: Phased,
    spec: _PhasedSpec,
    label: str,
    path: tuple[object, ...],  # noqa: PAN001 - the keys and positions on the way
) -> tuple[str, ...]:
    """Describe the wrong entries of each phase's value of `value`."""
    return tuple(
        message
        for name, hint in (("solve", spec.solve), ("simulate", spec.simulate))
        for message in _item_messages(
            item=getattr(value, name),
            plan=_plan(hint),
            label=label,
            path=(*path, _Field(name=name)),
        )
    )


# The inner loop of every entry check; the claw's wrapper would double its cost.
@no_type_check
def _mapping_messages(
    *,
    entries: ItemsView[object, object],  # noqa: PAN001 - the entries of any supplied mapping
    spec: _MappingSpec,
    label: str,
    path: tuple[object, ...],  # noqa: PAN001 - the keys and positions on the way
) -> tuple[str, ...]:
    # Resolved here, not in `_plan`: an annotation may contain itself.
    key_plan, value_plan = _plan(spec.key), _plan(spec.value)
    # Sorted once a defect is found: the walk itself stays on the fast path.
    messages: set[str] = set()
    for key, entry in entries:
        if _admits_type(plan=key_plan, kind=type(key)) and (
            _admits_type(plan=value_plan, kind=type(entry))
            or (value_plan.any_shape and _admits_array(plan=value_plan, value=entry))
        ):
            continue
        if _check(value=key, plan=key_plan, label=label, path=path) != ():
            name = _hint_name(spec.key)
            messages.add(
                f"{_label(label=label, path=path)} has the key {key!r} "
                f"({type(key).__name__}); every key must be {name}."
            )
        else:
            messages.update(
                _item_messages(
                    item=entry, plan=value_plan, label=label, path=(*path, key)
                )
            )
    return tuple(sorted(messages))


# The inner loop of every entry check; the claw's wrapper would double its cost.
@no_type_check
def _sequence_messages(
    *,
    value: tuple[object, ...] | list[object],  # noqa: IMM001, PAN001 - any supplied sequence, as supplied
    spec: _SequenceSpec,
    label: str,
    path: tuple[object, ...],  # noqa: PAN001 - the keys and positions on the way
) -> tuple[str, ...]:
    plans = tuple(_plan(item) for item in spec.items)
    messages = []
    for position, item in enumerate(value):
        plan = plans[position] if spec.fixed else plans[0]
        if _admits_type(plan=plan, kind=type(item)):
            continue
        messages.extend(
            _item_messages(item=item, plan=plan, label=label, path=(*path, position))
        )
    return tuple(messages)


# The inner loop of every entry check; the claw's wrapper would double its cost.
@no_type_check
def _item_messages(
    *,
    item: object,  # noqa: PAN001 - any supplied entry
    plan: _Plan,
    label: str,
    path: tuple[object, ...],  # noqa: PAN001 - the keys and positions on the way
) -> tuple[str, ...]:
    messages = _check(value=item, plan=plan, label=label, path=path)
    if messages is not None:
        return messages
    return (
        (
            f"{_label(label=label, path=path)} is {item!r} ({type(item).__name__}); "
            f"it must be {_hint_name(plan.hint)}."
        ),
    )


def _label(*, label: str, path: tuple[object, ...]) -> str:  # noqa: PAN001 - the keys and positions on the way
    return label + "".join(
        f".{step.name}" if isinstance(step, _Field) else f"[{step!r}]" for step in path
    )


@functools.cache
def _plan(hint: object) -> _Plan:  # noqa: PAN001 - any annotation object
    """Resolve what `hint` admits, once per annotation."""
    classes: list[type[object]] = []  # noqa: PAN001 - any class
    others: list[object] = []  # noqa: PAN001 - annotation objects beartype decides
    mappings: list[_MappingSpec] = []
    sequences: list[_SequenceSpec] = []
    members = _members(hint)
    # `Phased[S, T]`: each phase's value is held to its own annotation.
    phased = tuple(
        _PhasedSpec(solve=args[0], simulate=args[1])
        for member in members
        if get_origin(member) is Phased and len(args := get_args(member)) == 2  # noqa: PLR2004 - solve and simulate
    )
    for member in tuple(item for item in members if get_origin(item) is not Phased):
        origin = get_origin(member)
        args = get_args(member)
        if origin in _MAPPING_ORIGINS and len(args) == 2:  # noqa: PLR2004 - key and value
            mappings.append(_MappingSpec(origin=origin, key=args[0], value=args[1]))
        elif origin in _SEQUENCE_ORIGINS and args and args != ((),):
            variadic = origin is not tuple or (len(args) == 2 and args[1] is Ellipsis)  # noqa: PLR2004 - tuple[T, ...]
            sequences.append(
                _SequenceSpec(
                    origin=origin,
                    items=args[:1] if variadic else args,
                    fixed=not variadic,
                )
            )
        elif member is None or member is NoneType:
            classes.append(NoneType)
        elif member is Any:
            classes.append(object)
        elif origin is Callable:
            # beartype checks a callable annotation for callability only.
            classes.append(Callable)
        elif (
            isinstance(member, type)
            and not args
            and not getattr(member, "_is_protocol", False)
        ):
            classes.append(member)
        else:
            others.append(member)
    # The public perimeter's numeric tower: an `int` is a `float`, both a `complex`.
    if complex in classes:
        classes.extend((float, int))
    elif float in classes:
        classes.append(int)
    # These leaves need more than a type check. Keep them out of the
    # mapping and sequence fast paths when the caller supplied parameters.
    parameter_types = (
        (np.ndarray, pd.Series, UserMappingLeaf, UserSequenceLeaf)
        if hint is UserParamsLeaf or hint is UserParamsNode
        else ()
    )
    return _Plan(
        hint=hint,
        parameter_types=parameter_types,
        plain=tuple(
            item
            for item in classes
            if type(item) in _PLAIN_METACLASSES and item not in parameter_types
        ),
        any_shape=tuple(item for item in classes if _is_any_shape_array(item)),
        dependent=tuple(
            item
            for item in classes
            if type(item) not in _PLAIN_METACLASSES and not _is_any_shape_array(item)
        ),
        others=tuple(others),
        mappings=tuple(mappings),
        sequences=tuple(sequences),
        phased=phased,
    )


@functools.cache
def _admits_type(*, plan: _Plan, kind: type[object]) -> bool:  # noqa: PAN001 - any class
    """Whether the plain classes of `plan` admit every instance of `kind`."""
    return issubclass(kind, plan.plain)


# The inner loop of every entry check; the claw's wrapper would double its cost.
@no_type_check
def _admits_array(*, plan: _Plan, value: object) -> bool:  # noqa: PAN001 - any supplied value
    """Whether an any-shape jaxtyping class of `plan` admits `value`.

    jaxtyping decides such a class by the value's type and dtype alone, so the
    answer is kept per type and dtype; the value itself is checked on a miss.
    """
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        # jaxtyping reads the dtype of every value it admits.
        return False
    if not isinstance(dtype, np.dtype):
        return isinstance(value, plan.any_shape)
    key = (plan, type(value), dtype)
    known = _ARRAY_ADMITS.get(key)
    if known is not None:
        return known
    return _ARRAY_ADMITS.get_or_build(
        key=key, build=functools.partial(isinstance, value, plan.any_shape)
    )


def _is_any_shape_array(cls: type[object]) -> bool:  # noqa: PAN001 - any class
    return (
        isinstance(cls, _MetaAbstractArray) and getattr(cls, "dim_str", None) == "..."
    )


def _members(hint: object) -> tuple[object, ...]:  # noqa: PAN001 - any annotation object
    """The alternatives of `hint`, with aliases and nested unions flattened."""
    hint = _unaliased(hint)
    if get_origin(hint) in {Union, UnionType}:
        return tuple(member for arg in get_args(hint) for member in _members(arg))
    return (hint,)


def _unaliased(hint: object) -> object:  # noqa: PAN001 - any annotation object
    """Look through `type` aliases, subscripted aliases and `Annotated`."""
    while True:
        if isinstance(hint, TypeAliasType):
            hint = hint.__value__
        elif isinstance(origin := get_origin(hint), TypeAliasType):
            hint = origin.__value__[get_args(hint)]
        elif origin is Annotated:
            hint = get_args(hint)[0]
        else:
            return hint


def _hint_name(hint: object) -> str:  # noqa: PAN001 - any annotation object
    """Spell an annotation the way a reader of the signature knows it."""
    hint = _unaliased(hint)
    name = getattr(hint, "__name__", None)
    if isinstance(name, str) and not get_args(hint):
        return name
    return re.sub(r"\b(?:\w+\.)+(\w+)", r"\1", repr(hint))


@runtime_checkable
class EntryCheck(Protocol):
    """A check of a call's bound arguments, run before the call itself."""

    def __call__(
        self,
        *,
        arguments: frozendict[str, object],  # noqa: PAN001 - the bound arguments, any values
        signature: inspect.Signature,
    ) -> None:
        """Raise on a wrong entry of `arguments`, read against `signature`."""


def checked_first[**P, R](
    check: EntryCheck,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Run `check` on a call's bound arguments before the call itself.

    Placed above `@beartype`, the check sees every entry before beartype's
    wrapper samples one item and refuses it with its own message.

    Args:
        check: Receives the bound arguments by parameter name and the decorated
            function's own signature, read once here, and raises on a wrong
            entry.

    Returns:
        A decorator for the function whose calls `check` precedes.

    """

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        signature = inspect.signature(function)

        # The call it forwards to is checked; the claw must not sample first.
        @no_type_check
        @functools.wraps(function)
        def call_checked_first(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                arguments = frozendict(signature.bind(*args, **kwargs).arguments)
            except TypeError:
                # A call the signature cannot take raises its own error below.
                return function(*args, **kwargs)
            check(arguments=arguments, signature=signature)
            return function(*args, **kwargs)

        return call_checked_first

    return decorate


def check_fields_first[C: type[DataclassInstance]](
    *, fields: tuple[str, ...], error: type[Exception]
) -> Callable[[C], C]:
    """Refuse a wrong entry of the named dataclass fields before `__init__` runs.

    Decorate the class above its `@beartype`. A supplied value is held to the
    field's annotation; a default is the library's own.

    Args:
        fields: Names of the mapping or tuple fields to check.
        error: The exception to raise, naming every wrong entry.

    Returns:
        The class decorator.

    """

    def decorate(cls: C) -> C:
        def check(
            *,
            arguments: frozendict[str, object],  # noqa: PAN001 - any supplied values
            signature: inspect.Signature,
        ) -> None:
            del signature  # the fields' annotations are the declared types
            fail_if_fields_mistyped(
                cls=cls, fields=fields, arguments=arguments, error=error
            )

        # ty reads the decorated `__init__` as a plain callable of the same signature.
        cls.__init__ = checked_first(check)(cls.__init__)  # ty: ignore[invalid-assignment]
        return cls

    return decorate


def fail_if_fields_mistyped(
    *,
    cls: type[DataclassInstance],
    fields: tuple[str, ...],
    arguments: frozendict[str, object],  # noqa: PAN001 - any supplied values
    error: type[Exception],
) -> None:
    """Raise `error` naming every wrong entry of the named fields of `cls`.

    Each supplied field value is held to the field's annotation; a field missing
    from `arguments` is not checked.
    """
    hints = _field_hints(cls)
    if messages := tuple(
        message
        for name in fields
        if name in arguments
        for message in mistyped_entries(
            label=f"{cls.__name__}.{name}", value=arguments[name], hint=hints[name]
        )
    ):
        raise error(format_messages(messages))


@functools.cache
def _field_hints(cls: type[DataclassInstance]) -> frozendict[str, object]:  # noqa: PAN001 - annotation objects
    """The annotation of each field of the dataclass `cls`, read once per class."""
    return frozendict({item.name: item.type for item in dataclasses.fields(cls)})


def fail_if_arguments_mistyped(
    *,
    signature: inspect.Signature,
    label: str,
    error: type[Exception],
    arguments: frozendict[str, object],  # noqa: PAN001 - any supplied argument
) -> None:
    """Raise `error` naming every wrong entry of the given call arguments.

    Each argument is held to the annotation of the same-named parameter in
    `signature`, that of the callable receiving it as the user wrote it; the
    messages are sorted by parameter name.
    """
    parameters = signature.parameters
    if unknown := frozenset(arguments) - frozenset(parameters):
        msg = f"{label} has no parameter {sorted(unknown)}"
        raise TypeError(msg)
    messages: list[str] = []
    for name in sorted(arguments):
        messages.extend(
            mistyped_entries(
                label=f"{label}({name}=...)",
                value=arguments[name],
                hint=parameters[name].annotation,
            )
        )
    if messages:
        raise error(format_messages(tuple(messages)))


def fail_if_mistyped(
    *,
    label: str,
    value: object,  # noqa: PAN001 - any supplied value
    hint: object,  # noqa: PAN001 - any annotation object
    error: type[Exception],
) -> None:
    """Raise `error` naming every entry of `value` that misses `hint`."""
    if messages := mistyped_entries(label=label, value=value, hint=hint):
        raise error(format_messages(messages))
