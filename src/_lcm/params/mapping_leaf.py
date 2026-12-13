"""A Mapping wrapper that is a JAX pytree but not itself a Mapping."""

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

import jax

lazy from _lcm.utils.containers import ensure_containers_are_immutable

if TYPE_CHECKING:
    from _lcm.typing import PytreeChild
    from lcm.typing import UserParamsNode
else:
    # JAX unflattens with opaque object() placeholders. An arbitrary child
    # subsumes user parameter nodes at runtime, including during lcm.typing import.
    type PytreeChild = object
    type UserParamsNode = PytreeChild

# A value a leaf wraps on construction: a user params leaf, a child JAX hands
# `unflatten`, or a nested mapping or sequence of those, which construction freezes.
type LeafEntry = (
    UserParamsNode
    | PytreeChild
    | dict[str, LeafEntry]
    | frozendict[str, LeafEntry]
    | Sequence[LeafEntry]
)


class _ConstantKeyMapping[V](Mapping[str, V]):
    """Mapping answering every key with the same value.

    Which keys a grouped param carries is a property of the params, which arrive
    long after the kernels are built, so the probe cannot enumerate them and
    answers whatever the model's own code asks for. It reports itself as empty,
    since there is no key set to iterate.
    """

    def __init__(self, value: V) -> None:
        self._value = value

    def __getitem__(self, key: str) -> V:
        return self._value

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0


class UserMappingLeaf:
    """A Mapping wrapper that is a JAX pytree but not itself a Mapping.

    Holds the boundary leaf type — accepts the same wide value union as
    `Model.solve` / `Model.simulate` parameters (Python scalars, numpy
    arrays, `pd.Series`, JAX arrays, nested `UserMappingLeaf` /
    `UserSequenceLeaf`).

    Prevents `flatten_regime_namespace` from recursing into contents while
    allowing JAX to trace through array values. The `data` attribute is
    deep-converted to immutable containers (`frozendict`, `tuple`,
    `frozenset`) on construction; instances themselves are not hashable
    (`__hash__ = None`), since the data can hold arrays.

    """

    __slots__ = ("_data",)
    _data: frozendict[str, LeafEntry] | _ConstantKeyMapping[LeafEntry]

    @property
    def data(self) -> frozendict[str, LeafEntry] | _ConstantKeyMapping[LeafEntry]:
        """Frozen named entries or the solver's constant probe."""
        return self._data

    def __init__(self, data: dict[str, LeafEntry] | frozendict[str, LeafEntry]) -> None:
        self._data = ensure_containers_are_immutable(data)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({dict(self.data)!r})"

    __hash__ = None  # the data can hold arrays, which are not hashable

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UserMappingLeaf):
            return NotImplemented
        return self.data == other.data


class MappingLeaf(UserMappingLeaf):
    """Mapping leaf carrying only canonical-dtype values.

    Output of `cast_params_to_canonical_dtypes`. Every value is either a
    canonical JAX array (`FloatND` / `IntND` / `BoolND`) or another
    canonical leaf (`MappingLeaf` / `SequenceLeaf`).

    Subclasses `UserMappingLeaf`, so any code that accepts the wide user
    form via `isinstance(_, UserMappingLeaf)` also accepts the canonical
    form. Code requiring canonical values uses the narrower `MappingLeaf`
    type explicitly.

    """

    __slots__ = ()


# Keep the entire frozen payload as one child. JAX supplies key paths and
# reconstructs the native dictionary without a parallel sequence of keys.
jax.tree_util.register_dataclass(UserMappingLeaf, data_fields=("data",), meta_fields=())
jax.tree_util.register_dataclass(MappingLeaf, data_fields=("data",), meta_fields=())
