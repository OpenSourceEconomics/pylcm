"""The canonical mapping leaf and the solver's constant-key probe mapping."""

from collections.abc import Iterator, Mapping

import jax

from lcm.params import UserLeafEntry, UserMappingLeaf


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


class MappingLeaf(UserMappingLeaf):
    """Mapping leaf carrying only canonical-dtype values.

    Output of `cast_params_to_canonical_dtypes`. Every value is either a
    canonical JAX array (`FloatND` / `IntND` / `BoolND`) or another
    canonical leaf (`MappingLeaf` / `SequenceLeaf`).

    Subclasses the public `UserMappingLeaf`, so any code that accepts the wide
    user form via `isinstance(_, UserMappingLeaf)` also accepts the canonical
    form. Code requiring canonical values uses the narrower `MappingLeaf`
    type explicitly. It is built from frozen data only.

    """

    __slots__ = ()

    def __init__(self, data: frozendict[str, UserLeafEntry]) -> None:
        super().__init__(data)


jax.tree_util.register_dataclass(MappingLeaf, data_fields=("data",), meta_fields=())
