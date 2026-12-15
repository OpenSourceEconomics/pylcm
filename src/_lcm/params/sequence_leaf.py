"""A Sequence wrapper that is a JAX pytree but not itself a Sequence."""

from collections.abc import Sequence

import jax

from _lcm.params.mapping_leaf import LeafEntry
lazy from _lcm.utils.containers import _make_immutable


class UserSequenceLeaf:
    """A Sequence wrapper that is a JAX pytree but not itself a Sequence.

    Holds the boundary leaf type — accepts the same wide value union as
    `Model.solve` / `Model.simulate` parameters (Python scalars, numpy
    arrays, `pd.Series`, JAX arrays, nested `UserMappingLeaf` /
    `UserSequenceLeaf`).

    Prevents `flatten_regime_namespace` from recursing into contents while
    allowing JAX to trace through array values. Data is frozen to
    immutable containers on construction.

    """

    __slots__ = ("_data",)

    @property
    def data(self) -> tuple[LeafEntry, ...]:
        """The immutable sequence captured at construction."""
        return self._data

    def __init__(self, data: Sequence[LeafEntry]) -> None:  # noqa: IMM001 - user params input, frozen right here
        self._data = tuple(_make_immutable(v) for v in data)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({list(self.data)!r})"

    def __hash__(self) -> int:
        return hash(self.data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UserSequenceLeaf):
            return NotImplemented
        return self.data == other.data


class SequenceLeaf(UserSequenceLeaf):
    """Sequence leaf carrying only canonical-dtype values.

    Output of `cast_params_to_canonical_dtypes`. Every value is either a
    canonical JAX array (`FloatND` / `IntND` / `BoolND`) or another
    canonical leaf (`MappingLeaf` / `SequenceLeaf`).

    Subclasses `UserSequenceLeaf`, so any code that accepts the wide user
    form via `isinstance(_, UserSequenceLeaf)` also accepts the canonical
    form. Code requiring canonical values uses the narrower `SequenceLeaf`
    type explicitly.

    """

    __slots__ = ()


jax.tree_util.register_dataclass(
    UserSequenceLeaf, data_fields=("data",), meta_fields=()
)
jax.tree_util.register_dataclass(SequenceLeaf, data_fields=("data",), meta_fields=())
