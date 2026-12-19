"""The canonical sequence leaf."""

import jax

from lcm.params import UserLeafEntry, UserSequenceLeaf


class SequenceLeaf(UserSequenceLeaf):
    """Sequence leaf carrying only canonical-dtype values.

    Output of `cast_params_to_canonical_dtypes`. Every value is either a
    canonical JAX array (`FloatND` / `IntND` / `BoolND`) or another
    canonical leaf (`MappingLeaf` / `SequenceLeaf`).

    Subclasses the public `UserSequenceLeaf`, so any code that accepts the wide
    user form via `isinstance(_, UserSequenceLeaf)` also accepts the canonical
    form. Code requiring canonical values uses the narrower `SequenceLeaf`
    type explicitly. It is built from frozen data only.

    """

    __slots__ = ()

    def __init__(self, data: tuple[UserLeafEntry, ...]) -> None:
        super().__init__(data)


jax.tree_util.register_dataclass(SequenceLeaf, data_fields=("data",), meta_fields=())
