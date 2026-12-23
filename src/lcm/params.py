"""Public params helpers — the JAX-pytree leaf wrappers.

`as_leaf` wraps a `Mapping` or `Sequence` of parameters as a single JAX-pytree
leaf. The user leaf classes are defined here, where a model author's data
enters; the canonical leaves the engine casts them to (`MappingLeaf`,
`SequenceLeaf`) live in `_lcm.params` and are re-exported here.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, overload

import jax
import numpy as np
import pandas as pd
from beartype import beartype

from _lcm.beartype_conf import PARAMS_CONF
from lcm.temporal import (
    TimeVarying,
    UnlabelledTimeParameterWarning,
    time_varying_params,
)
lazy import lcm.typing as public_typing
lazy from _lcm.entry_validation import mistyped_entries
lazy from _lcm.params.mapping_leaf import MappingLeaf
lazy from _lcm.params.sequence_leaf import SequenceLeaf
lazy from _lcm.typing import read_only_host_array
lazy from _lcm.utils.containers import _make_immutable
lazy from _lcm.utils.error_messages import format_messages
lazy from lcm.exceptions import InvalidParamsError

if TYPE_CHECKING:
    from _lcm.typing import PytreeChild
    from lcm.typing import UserParamsLeaf, UserParamsNode

    # One entry of a params leaf as a model author writes it, before
    # `_make_immutable` freezes it.
    type UserLeafEntry = (
        UserParamsNode
        | PytreeChild
        | Mapping[str, UserLeafEntry]
        | Sequence[UserLeafEntry]
    )
    # One entry of a params leaf as a leaf stores it: mappings are `frozendict`,
    # lists are tuples.
    type LeafEntry = (
        UserParamsLeaf
        | PytreeChild
        | frozendict[str, LeafEntry]
        | tuple[LeafEntry, ...]
    )
else:
    # `lcm.typing` imports this module before it defines `UserParamsLeaf`, and
    # `as_leaf` is decorated at import; the canonical dtype cast refuses an
    # unsupported entry. JAX can reconstruct a leaf with opaque placeholder
    # children.
    type UserParamsLeaf = object  # noqa: PAN001 - runtime fallback, explained in the comment above
    type UserLeafEntry = object  # noqa: PAN001 - runtime fallback, explained in the comment above
    type LeafEntry = object  # noqa: PAN001 - runtime fallback, explained in the comment above


class UserMappingLeaf:
    """A Mapping wrapper that is a JAX pytree but not itself a Mapping.

    Holds the boundary leaf type — accepts the same wide value union as
    `Model.solve` / `Model.simulate` parameters (Python scalars, numpy
    arrays, `pd.Series`, JAX arrays, nested `UserMappingLeaf` /
    `UserSequenceLeaf`).

    Direct construction freezes the containers and preserves the children JAX
    provides when rebuilding the tree. Use `as_leaf` to take an independent
    snapshot of NumPy arrays and Series.

    Prevents `flatten_regime_namespace` from recursing into contents while
    allowing JAX to trace through array values. The `data` attribute is
    deep-converted to immutable containers (`frozendict`, `tuple`,
    `frozenset`) on construction; instances themselves are not hashable
    (`__hash__ = None`), since the data can hold arrays.

    """

    __slots__ = ("_data",)
    _data: Mapping[str, LeafEntry]  # noqa: IMM001 - a frozendict, or the solver's read-only constant-key probe (`_ConstantKeyMapping`)

    @property
    def data(self) -> Mapping[str, LeafEntry]:  # noqa: IMM001 - a frozendict, or the solver's read-only constant-key probe
        """Frozen named entries, or the engine's constant probe."""
        return self._data

    def __init__(self, data: Mapping[str, UserLeafEntry]) -> None:
        self._data = frozendict(
            {key: _make_immutable(value) for key, value in data.items()}
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}({dict(self.data)!r})"

    __hash__ = None  # the data can hold arrays, which are not hashable

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UserMappingLeaf):
            return NotImplemented
        return self.data == other.data


class UserSequenceLeaf:
    """A Sequence wrapper that is a JAX pytree but not itself a Sequence.

    Holds the boundary leaf type — accepts the same wide value union as
    `Model.solve` / `Model.simulate` parameters (Python scalars, numpy
    arrays, `pd.Series`, JAX arrays, nested `UserMappingLeaf` /
    `UserSequenceLeaf`).

    Direct construction freezes the containers and preserves the children JAX
    provides when rebuilding the tree. Use `as_leaf` to take an independent
    snapshot of NumPy arrays and Series.

    Prevents `flatten_regime_namespace` from recursing into contents while
    allowing JAX to trace through array values. Data is frozen to
    immutable containers on construction.

    """

    __slots__ = ("_data",)

    @property
    def data(self) -> tuple[LeafEntry, ...]:
        """The immutable sequence captured at construction."""
        return self._data

    def __init__(self, data: Sequence[UserLeafEntry]) -> None:
        self._data = tuple(_make_immutable(v) for v in data)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({list(self.data)!r})"

    def __hash__(self) -> int:
        return hash(self.data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UserSequenceLeaf):
            return NotImplemented
        return self.data == other.data


# Keep the entire frozen payload as one child. JAX supplies key paths and
# reconstructs the native dictionary without a parallel sequence of keys.
jax.tree_util.register_dataclass(UserMappingLeaf, data_fields=("data",), meta_fields=())
jax.tree_util.register_dataclass(
    UserSequenceLeaf, data_fields=("data",), meta_fields=()
)


@overload
def as_leaf(data: Mapping[str, UserParamsLeaf]) -> UserMappingLeaf: ...


@overload
def as_leaf(data: Sequence[UserParamsLeaf]) -> UserSequenceLeaf: ...


@beartype(conf=PARAMS_CONF)
def as_leaf(
    data: Mapping[str, UserParamsLeaf] | Sequence[UserParamsLeaf],
) -> UserMappingLeaf | UserSequenceLeaf:
    """Wrap a Mapping or Sequence as a JAX-pytree leaf.

    Returns the boundary (`User...Leaf`) variant — accepts Python scalars,
    numpy arrays, `pd.Series`, JAX arrays, and nested leaves. The
    canonical narrowed variants (`MappingLeaf` / `SequenceLeaf`) are the
    output of `cast_params_to_canonical_dtypes`.

    """
    if isinstance(data, Mapping):
        wrapped = UserMappingLeaf(data)
    elif isinstance(data, Sequence):
        wrapped = UserSequenceLeaf(data)
    else:
        msg = f"as_leaf() expects a Mapping or Sequence, got {type(data).__name__}"
        raise TypeError(msg)
    if errors := _parameter_errors(value=wrapped, label="as_leaf(data=...)"):
        raise InvalidParamsError(format_messages(errors))
    return _snapshot_parameter_values(wrapped)


def _snapshot_parameter_values[Tree](tree: Tree) -> Tree:
    """Detach caller storage once per distinct host leaf at declaration time.

    JAX also calls the wrapper constructors with abstract children when it
    reconstructs a tree. Keep storage capture at the two public boundaries.
    """
    leaves, structure = jax.tree.flatten(tree)
    sources = frozendict(
        {id(leaf): leaf for leaf in leaves if isinstance(leaf, np.ndarray | pd.Series)}
    )
    if not sources:
        return tree
    copies = frozendict(
        {
            key: _copy_series(source)
            if isinstance(source, pd.Series)
            else read_only_host_array(value=source)
            for key, source in sources.items()
        }
    )
    return structure.unflatten(tuple(copies.get(id(leaf), leaf) for leaf in leaves))


def _copy_series(source: pd.Series) -> pd.Series:
    """A deep Series copy can still share its index's underlying array."""
    copied = source.copy(deep=True)
    copied.index = source.index.copy(deep=True)
    return copied


def _parameter_errors(
    *, value: UserMappingLeaf | UserSequenceLeaf | np.ndarray | pd.Series, label: str
) -> tuple[str, ...]:
    """Validate parameter storage when its Python class alone is insufficient.

    Only the public entry walk checks these contents. JAX can still rebuild
    the wrappers with opaque children.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ("b", "i", "u", "f"):
            return ()
        return (
            f"{label} has array dtype {value.dtype} (expected bool / int / float).",
        )
    if isinstance(value, pd.Series):
        if value.dtype != np.dtype("O"):
            return ()
        return tuple(
            f"{label}[{index}] is an array in a Series cell. Use a scalar value."
            for index, cell in enumerate(value)
            if isinstance(cell, np.ndarray | jax.Array)
        )
    if type(value) not in (
        UserMappingLeaf,
        UserSequenceLeaf,
        MappingLeaf,
        SequenceLeaf,
    ):
        msg = (
            f"{label} has unsupported wrapper {type(value).__name__}. "
            "Use as_leaf(data=...) with a tuple or dict."
        )
        return (msg,)
    leaf = public_typing.UserParamsLeaf
    return mistyped_entries(
        label=label, value=value.data, hint=Mapping[str, leaf] | Sequence[leaf]
    )


__all__ = [
    "MappingLeaf",
    "SequenceLeaf",
    "TimeVarying",
    "UnlabelledTimeParameterWarning",
    "UserMappingLeaf",
    "UserSequenceLeaf",
    "as_leaf",
    "time_varying_params",
]
