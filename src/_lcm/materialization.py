"""Structural interface to the existing call-owned numeric allocation boundary.

No budget, cache or alternative allocation policy is defined here. The entry
owner already admits host uploads and compiler-profiled pure array producers.
"""

from collections.abc import Callable
from typing import Protocol, Self, runtime_checkable

import jax

from _lcm.dtypes import CanonicalArrayWriter
from _lcm.grids import Grid
from _lcm.typing import PytreeValue
from lcm.typing import Float1D, Int1D, ReferenceName


@runtime_checkable
class DatedGenerationMaterializer(CanonicalArrayWriter, Protocol):
    """Borrow the same owner for validated uploads and real template producers."""

    def with_copied_leaf(
        self, *, leaf: jax.Array, label: str
    ) -> tuple[jax.Array, Self]:
        """Admit one independent original-layout device copy; return its owner."""
        ...

    def with_materialized_grid(
        self, *, spec: Grid, placeholder: bool = False
    ) -> tuple[Float1D | Int1D, Self]:
        """Admit original grid producers; return the grid and its owner."""
        ...

    def with_validation[T: PytreeValue](
        self,
        *,
        function: Callable[..., T],
        arguments: frozendict[ReferenceName, PytreeValue],
    ) -> tuple[T, Self]:
        """Admit each original eager primitive; return the result and its owner."""
        ...

    def with_produced[T: PytreeValue](
        self,
        *,
        function: Callable[..., T],
        arguments: frozendict[ReferenceName, PytreeValue],
    ) -> tuple[T, Self]:
        """Admit the enclosing executable; return its leaves and their owner."""
        ...
