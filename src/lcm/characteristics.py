"""Characteristics of the categories of a discrete variable.

Some discrete variables have categories that are combinations of characteristics:
a labour-market status is "employed", "on disability insurance for one year", and
so on, and each status fixes whether the person has a job, receives benefits and
for how long. `characteristics` checks a table that lists every category's
characteristics against its categorical class and returns one array per
characteristic, indexed by code. `category_with` maps characteristics back to a code.
"""

from collections.abc import Mapping

import jax.numpy as jnp
import numpy as np
from beartype import beartype

from _lcm.beartype_conf import CATEGORICAL_CONF
from _lcm.entry_validation import fail_if_mistyped
from _lcm.grids.categorical import get_category_codes, validate_category_class
from _lcm.grids.discrete import MISSING_CAT_CODE
from _lcm.typing import DataclassInstance
from _lcm.utils.containers import unique_in_order, values_by_position
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import CategoricalDefinitionError
from lcm.typing import IntND, ValueND

# The value of one characteristic of one category, as written in the table.
type CharacteristicValue = int | bool | float

_INT32_MIN = int(np.iinfo(np.int32).min)
_INT32_MAX = int(np.iinfo(np.int32).max)
_FLOAT32_MAX = float(np.finfo(np.float32).max)


# The table frozen at entry: category name to its row of characteristics.
type _CategoryRows = frozendict[str, frozendict[str, CharacteristicValue]]


@beartype(conf=CATEGORICAL_CONF)
def characteristics(
    *,
    category_class: type[DataclassInstance],
    # Model authors can use dictionary literals for the table and each row.
    by_category: (
        dict[str, dict[str, CharacteristicValue] | frozendict[str, CharacteristicValue]]  # noqa: IMM001 - a dictionary literal as a user writes it; the result is frozen
        | frozendict[
            str, dict[str, CharacteristicValue] | frozendict[str, CharacteristicValue]  # noqa: IMM001 - a dictionary literal as a user writes it; the result is frozen
        ]
    ),
) -> frozendict[str, np.ndarray]:
    """Check a table of category characteristics and return it by code.

    Example:
        @categorical(ordered=False)
        class Status:
            employed: ScalarInt
            di_1: ScalarInt
            di_2: ScalarInt

        STATUS = characteristics(
            category_class=Status,
            by_category={
                "employed": {"has_job": True, "di_years": 0},
                "di_1": {"has_job": False, "di_years": 1},
                "di_2": {"has_job": False, "di_years": 2},
            },
        )
        STATUS["di_years"]  # array([0, 1, 2], dtype=int32)

    Args:
        category_class: The categorical class whose categories the table
            describes.
        by_category: Mapping of every category name, in any order, to its
            characteristics. Every category sets the same characteristics,
            in any order, each to a Python `int`, `bool` or `float`; a float
            is finite and within the float32 range.
            Each characteristic has one type throughout the table, and no two
            categories set all characteristics to the same values.

    Returns:
        A read-only mapping from each characteristic, by name,
        to a read-only 1-d array indexed by category code: `bool` for bool
        characteristics, `int32` for integer characteristics, and `float64`
        for float characteristics.

    Raises:
        CategoricalDefinitionError: If the table does not describe exactly the
            categories of `category_class`, the categories set
            different characteristics, a value is not a Python `int`, `bool` or
            `float`, a float is not finite or leaves the float32 range, an
            integer leaves the allowed int32 range, a
            characteristic mixes types, or two categories share all characteristics.

    """
    # Each row must be a mapping with string keys: a row of pairs would drop a
    # repeated key. The values get the table's own messages below.
    fail_if_mistyped(
        label="characteristics(by_category=...)",
        value=by_category,
        hint=Mapping[str, Mapping[str, object]],
        error=CategoricalDefinitionError,
    )
    class_errors = validate_category_class(category_class)
    if class_errors:
        raise CategoricalDefinitionError(format_messages(class_errors))

    rows: _CategoryRows = frozendict(
        {case: frozendict(row) for case, row in by_category.items()}
    )
    codes = get_category_codes(category_class)
    cases = tuple(sorted(codes, key=lambda name: int(codes[name])))
    if set(cases) != set(rows):
        raise CategoricalDefinitionError(
            f"The table must list exactly the categories {list(cases)}, "
            f"but lists {sorted(rows)}."
        )
    # At the table boundary, canonicalize labels independently of row order.
    names = tuple(sorted(rows[cases[0]]))
    errors = _check_rows(by_category=rows, cases=cases, names=names)
    if errors:
        raise CategoricalDefinitionError(format_messages(errors))

    columns = {}
    for name in names:
        values = [rows[case][name] for case in cases]
        dtype = bool if isinstance(values[0], bool) else np.int32
        if isinstance(values[0], float):
            dtype = np.float64
        column = np.asarray(values, dtype=dtype)
        column.flags.writeable = False
        columns[name] = column
    return frozendict(columns)


@beartype(conf=CATEGORICAL_CONF)
def category_with(
    columns: frozendict[str, np.ndarray], /, **query: ValueND | int
) -> IntND:
    """Return the code of the category with the given characteristics.

    The given characteristics must tell all categories apart; this is checked
    from `columns` before any value is read, so it holds for every value and
    raises at trace time. Queried columns must have bool or signed-integer
    dtype; float properties can be read by code but cannot be queried.
    Values are Python ints or bools, or bool or
    signed-integer arrays, traced or not, and broadcast against each other.

    Example:
        category_with(STATUS, has_job=False, di_years=years + 1)

    Args:
        columns: The table `characteristics` returns.
        **query: Values of some or all characteristics.

    Returns:
        The int32 code of the matching category at every broadcast position,
        or the missing-category code (the int32 minimum) where no category has
        these characteristics, including every Python int outside int32.

    Raises:
        CategoricalDefinitionError: If no characteristic is given, one is not a
            column, a queried column is neither bool nor signed-integer, two
            categories share the given characteristics, or a query value is
            neither a Python int/bool nor a bool/signed-integer array.

    """
    # Plain checks: a model function calls this, and its fingerprint reads the code.
    for name, column in columns.items():
        if not isinstance(name, str):
            msg = f"category_with(columns=...) has the key {name!r}; keys are str."
            raise CategoricalDefinitionError(msg)
        if not isinstance(column, np.ndarray):
            msg = (
                f"category_with(columns=...)[{name!r}] is {column!r}; it must be "
                "a NumPy array, as `characteristics` returns it."
            )
            raise CategoricalDefinitionError(msg)
    names = _get_identifying_names(columns=columns, given=tuple(sorted(query)))
    values = tuple(
        (name, _prepare_value(name=name, value=query[name])) for name in names
    )
    shape = jnp.broadcast_shapes(
        *(value.shape for _, value in values if value is not None)
    )
    n_categories = len(columns[names[0]])
    category_axis = (n_categories,) + (1,) * len(shape)
    matches = jnp.ones((n_categories, *shape), dtype=bool)
    for name, value in values:
        if value is None:
            matches = jnp.zeros_like(matches)
            continue
        column = jnp.asarray(columns[name]).reshape(category_axis)
        matches = matches & (column == value)
    return jnp.where(
        jnp.any(matches, axis=0),
        jnp.argmax(matches, axis=0).astype(jnp.int32),
        jnp.int32(MISSING_CAT_CODE),
    )


def _prepare_value(*, name: str, value: ValueND | int) -> ValueND | None:
    """Return `value` as an array that compares by its integer value.

    - A Python int that int32 holds, other than the missing-category code, is
      used as it is; any other Python int matches nothing and returns `None`.
    - A signed-integer array keeps its own dtype and loses weak typing. A
      weakly typed int64 compared with an int32 column would be narrowed to
      int32 first, so a wide value could equal a stored one in its low 32
      bits; a strongly typed int64 widens the column instead.
    - Bools compare as they are. Unsigned and float arrays raise: with x64 off
      JAX compares uint32 with int32 in int32.
    """
    if isinstance(value, bool):
        return jnp.asarray(value)
    if isinstance(value, int):
        if _INT32_MIN < value <= _INT32_MAX:
            return jnp.asarray(value)
        return None
    if value.dtype.kind == "b":
        return value
    if value.dtype.kind != "i":
        raise CategoricalDefinitionError(
            f"category_with takes bool or signed integer values, but `{name}` has "
            f"dtype {value.dtype}."
        )
    return jnp.asarray(value, dtype=value.dtype)


def _check_rows(
    *,
    by_category: _CategoryRows,
    cases: tuple[str, ...],
    names: tuple[str, ...],
) -> tuple[str, ...]:
    """Return every inconsistency among the rows of the table."""
    first_name = cases[0]
    if not names:
        return ("Every category needs at least one characteristic.",)

    error_messages = [
        f"Category `{case}` sets the characteristics {sorted(row)}, but `{first_name}` "
        f"sets {list(names)}; every category sets the same characteristics."
        for case in cases
        if set(row := by_category[case]) != set(names)
    ]
    if error_messages:
        return tuple(error_messages)

    for name in names:
        values = tuple((case, by_category[case][name]) for case in cases)
        invalid = [
            f"`{case}.{name}` is {value!r}; characteristics take a Python int, bool "
            "or finite float."
            for case, value in values
            if type(value) not in {int, bool, float}
        ]
        error_messages.extend(invalid or _check_column(name=name, values=values))
    if error_messages:
        return tuple(error_messages)

    groups: dict[tuple[CharacteristicValue, ...], list[str]] = {}
    for case in cases:
        row = by_category[case]
        groups.setdefault(tuple(row[name] for name in names), []).append(case)
    error_messages.extend(
        f"Categories {', '.join(f'`{case}`' for case in group)} have the same "
        f"characteristics; every category needs a combination of its own."
        for group in values_by_position(
            mapping=frozendict(groups), position=lambda group: cases.index(group[0])
        )
        if len(group) > 1
    )
    return tuple(error_messages)


def _check_column(
    *, name: str, values: tuple[tuple[str, CharacteristicValue], ...]
) -> tuple[str, ...]:
    """Return the problems of one characteristic's values."""
    if len({type(value) for _, value in values}) > 1:
        types = ", ".join(
            unique_in_order(tuple(type(value).__name__ for _, value in values))
        )
        return (f"Characteristic `{name}` mixes {types} values.",)
    if type(values[0][1]) is float:
        return tuple(
            f"`{case}.{name}` is {value!r}; float characteristics must be finite "
            f"and within the float32 range, magnitude at most {_FLOAT32_MAX:g}, so "
            f"they stay finite at either precision."
            for case, value in values
            if not abs(value) <= _FLOAT32_MAX
        )
    return tuple(
        (
            f"`{case}.{name}` is {value}, the missing-category code, which no "
            f"characteristic may take."
            if value == _INT32_MIN
            else f"`{case}.{name}` is {value}, outside the int32 range of category "
            f"codes."
        )
        for case, value in values
        if not _INT32_MIN < value <= _INT32_MAX
    )


def _get_identifying_names(
    *, columns: frozendict[str, np.ndarray], given: tuple[str, ...]
) -> tuple[str, ...]:
    """Return the given characteristics if they tell all categories apart."""
    if not given:
        raise CategoricalDefinitionError(
            f"category_with needs at least one characteristic; the columns are "
            f"{sorted(columns)}."
        )
    unknown = [name for name in given if name not in columns]
    if unknown:
        raise CategoricalDefinitionError(
            f"category_with got characteristics {unknown} that are not columns; the "
            f"columns are {sorted(columns)}."
        )
    names = given
    unsupported = [name for name in names if columns[name].dtype.kind not in {"b", "i"}]
    if unsupported:
        raise CategoricalDefinitionError(
            f"category_with takes only bool or signed-integer columns; "
            f"float or other unsupported columns were given: {unsupported}."
        )
    ties = _get_ties(columns=columns, names=names)
    if ties:
        details = "; ".join(f"codes {list(codes)}" for codes in ties)
        queryable = tuple(
            name for name in sorted(columns) if columns[name].dtype.kind in {"b", "i"}
        )
        if _get_ties(columns=columns, names=queryable):
            floats = [name for name in sorted(columns) if name not in queryable]
            advice = (
                f"The remaining columns {floats} are float properties and cannot "
                f"identify a category; add an integer or bool characteristic, or use "
                f"the class constant."
            )
        else:
            advice = "Pass more characteristics, or use the class constant."
        raise CategoricalDefinitionError(
            f"The characteristics {list(names)} do not tell all categories apart: "
            f"{details} share them. {advice}"
        )
    return names


def _get_ties(
    *, columns: frozendict[str, np.ndarray], names: tuple[str, ...]
) -> tuple[tuple[int, ...], ...]:
    """Return the groups of codes that share their values in all `names` columns."""
    groups: dict[tuple[CharacteristicValue, ...], list[int]] = {}
    rows = zip(*(np.asarray(columns[name]).tolist() for name in names), strict=True)
    for code, row in enumerate(rows):
        groups.setdefault(row, []).append(code)
    return tuple(sorted(tuple(codes) for codes in groups.values() if len(codes) > 1))
