"""The machinery behind `lcm.grids.DiscreteGrid`, one discrete variable's outcomes.

A grid holds either a category class, whose codes index the variable's axis, or
a strictly ascending sequence of numbers, whose positions are the codes. Stochastic
movement over the codes is declared with `StochasticTransition`, not here.
"""

import functools
import itertools
import math
from fractions import Fraction
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from jaxtyping import Int

from _lcm.dtypes import canonical_float_dtype
from _lcm.grids.base import Grid, UserVector, fail_if_not_a_numeric_vector
from _lcm.grids.categorical import (
    DataclassInstance,
    _validate_discrete_grid,
    get_category_codes,
)
from lcm._solver_api.shared_cache import SharedCache
from lcm.exceptions import GridInitializationError
from lcm.typing import (
    BoolND,
    Float1D,
    FloatND,
    Int1D,
    IntND,
    ValueND,
)

# The code of a value off a value grid, equal to the simulation's sentinel for
# a categorical state missing from initial conditions. int32 min stays
# out of bounds after JAX normalizes a negative index by adding the axis length,
# so a fill-mode read cannot wrap it onto the last node the way `-1` would.
MISSING_CAT_CODE = jnp.iinfo(jnp.int32).min

# A code array of any integer width; with x64 enabled, `jnp.array([0])` is int64.
type _CodeIndex = Int[Array, "..."]

# A value grid's declared values, all of the declaring array's one numeric kind.
type _DeclaredValues = tuple[int, ...] | tuple[float, ...]


class _DiscreteGrid(Grid):
    """Storage and reads of a discrete grid; `lcm.grids.DiscreteGrid` constructs it.

    The public class parses its arguments and calls one of the two initializers
    below, so a grid is either a category-class grid or a value grid.
    """

    def __init__(
        self,
        *,
        category_class: type[DataclassInstance] | None,
        values: UserVector | None,
        tolerance: float,
    ) -> None:
        """Build a category-class grid or a value grid, never both."""
        if values is not None:
            if category_class is not None:
                raise GridInitializationError(
                    "DiscreteGrid takes either `category_class` or `values`, not both."
                )
            self._init_from_values(values=values, tolerance=tolerance)
            return
        if category_class is None:
            msg = "DiscreteGrid requires either `category_class` or `values`."
            raise TypeError(msg)
        if tolerance != 0.0:
            raise GridInitializationError(
                "`tolerance` applies only to a grid declared with float `values`."
            )
        self._init_from_category_class(category_class)

    def _init_from_category_class(
        self, category_class: type[DataclassInstance]
    ) -> None:
        """Validate and store a category class's names, codes and ordering."""
        _validate_discrete_grid(category_class)
        category_codes = get_category_codes(category_class)
        self.__categories = tuple(
            sorted(category_codes, key=lambda name: int(category_codes[name]))
        )
        # Coerce `ScalarInt` codes to Python `int` for the `codes` property.
        # `codes` is the Python-side API (the tuple flows into dict/set
        # operations that need hashable members); the JAX-side representation
        # comes from `to_jax()`.
        self.__codes = tuple(int(category_codes[name]) for name in self.__categories)
        self.__ordered: bool = getattr(category_class, "_ordered", False)
        self.__values: _DeclaredValues | None = None
        self.__nodes_by_dtype: SharedCache[np.dtype, _Nodes] = SharedCache()
        self.__tolerance = 0.0
        self.__holds_integers = False

    def _init_from_values(
        self,
        *,
        values: UserVector,
        tolerance: float,
    ) -> None:
        """Validate and store a value grid's numbers and tolerance."""
        fail_if_not_a_numeric_vector(
            value=values,
            argument="values",
            example="DiscreteGrid(values=jnp.array([0, 5, 10]))",
        )
        host_values = np.asarray(values)
        is_integer = bool(np.issubdtype(host_values.dtype, np.integer))
        declared = _validate_values(
            scalars=tuple(int(value) for value in host_values.tolist())
            if is_integer
            else tuple(float(value) for value in host_values.tolist()),
            is_integer=is_integer,
        )
        self.__values = declared
        self.__tolerance = tolerance
        self.__holds_integers = is_integer
        self.__nodes_by_dtype = SharedCache()
        # Validated at the precision in force now; `values_to_jax` and every
        # other read build and validate the nodes again at a later precision.
        self.__nodes()
        self.__categories = tuple(repr(value) for value in declared)
        self.__codes = tuple(range(len(declared)))
        self.__ordered = True

    @property
    def categories(self) -> tuple[str, ...]:
        """Return the category names; the `repr` of each value for a value grid."""
        return self.__categories

    @property
    def codes(self) -> tuple[int, ...]:
        """Return the list of category codes."""
        return self.__codes

    @property
    def materialized_array_roots(self) -> tuple[_Nodes, ...]:
        """Expose only already materialized dtype-specific numerical cache roots."""
        return tuple(self.__nodes_by_dtype.entries.values())  # noqa: MOR002 - buffer roots for memory accounting

    @property
    def ordered(self) -> bool:
        """Return whether the categories have a meaningful ordering."""
        return self.__ordered

    @property
    def values(self) -> _DeclaredValues | None:
        """Return the declared values, or `None` for a category-class grid."""
        return self.__values

    @property
    def tolerance(self) -> float:
        """Return the absolute distance within which a float matches a node."""
        return self.__tolerance

    @property
    def materialized_values(self) -> Int1D | Float1D | None:
        """Observe the current-precision cache without creating nodes or midpoints."""
        dtype = np.dtype(
            jnp.int32 if self.__holds_integers else canonical_float_dtype()
        )
        nodes = self.__nodes_by_dtype.get(dtype)
        return None if nodes is None else nodes.values

    def to_jax(self) -> Int1D:
        """Convert the grid to a Jax array.

        Discrete state/action codes are pinned to `int32` regardless of the
        ambient `jax_enable_x64` setting. A single integer dtype across
        transitions, V-array indexing, and action lookups keeps the JIT cache
        unsplit and lets AOT-compiled programs ship one signature. `int32`
        accommodates any realistic category count and matches the
        `MISSING_CAT_CODE` sentinel.
        """
        return jnp.array(self.codes, dtype=jnp.int32)

    def values_to_jax(self) -> Int1D | Float1D:
        """Return the values of a value grid, int32 or at the canonical float dtype.

        The float dtype is the one in force when this is called, not when the grid
        was built, so a grid built before x64 is enabled holds float64 values in a
        float64 model.

        Raises:
            GridInitializationError: If the grid is declared with a category class.

        """
        return self.__nodes().values

    def encode(self, value: ArrayLike) -> IntND:
        """Return the code of the node each value names, else `MISSING_CAT_CODE`.

        An integer grid takes integers and matches by equality. A float grid
        compares at its own dtype and matches the nearest node within
        `tolerance`. NaN never matches.

        Raises:
            TypeError: If an integer grid receives non-integer values.

        """
        nodes, midpoints = self.__nodes()
        if midpoints is None:
            value = _as_int32(value)
            index = jnp.clip(
                jnp.searchsorted(nodes, value, side="left"), 0, nodes.shape[0] - 1
            )
            matches = nodes[index] == value
        else:
            value = _as_float_query(value=value, dtype=nodes.dtype)
            index = _nearest_index(midpoints=midpoints, value=value)
            matches = _within_tolerance(
                value=value, node=nodes[index], tolerance=self.__tolerance
            )
        return jnp.where(matches, index, MISSING_CAT_CODE).astype(jnp.int32)

    def decode(self, code: ArrayLike) -> ValueND:
        """Return the value each code indexes.

        A code outside `0..n-1`, including `MISSING_CAT_CODE` and `-1`, reads NaN
        on a float grid and `MISSING_CAT_CODE` on an integer grid. Nothing is
        clamped or wrapped onto a node.
        """
        nodes = self.__nodes().values
        codes = _as_int32(code)
        n_nodes = nodes.shape[0]
        index = jnp.where((codes >= 0) & (codes < n_nodes), codes, n_nodes)
        return nodes.at[index].get(
            mode="fill",
            # Integers have no NaN, so an off-grid code reads the sentinel there.
            fill_value=MISSING_CAT_CODE if self.__holds_integers else math.nan,
            wrap_negative_indices=False,
        )

    def nearest(self, value: ArrayLike) -> FloatND:
        """Return the node of a float grid closest to each value, the lower on a tie.

        Use it in a law that computes a value by arithmetic and means the node it
        lands next to. NaN stays NaN, so `encode` still flags it.

        Raises:
            TypeError: If the grid holds integer values, which laws return exactly.

        """
        nodes, midpoints = self.__nodes()
        if midpoints is None:
            msg = (
                "`nearest` snaps floats onto a float value grid. An integer value "
                "grid matches the integers a law returns exactly."
            )
            raise TypeError(msg)
        value = _as_float_query(value=value, dtype=nodes.dtype)
        snapped = nodes[_nearest_index(midpoints=midpoints, value=value)]
        return jnp.where(jnp.isnan(value), jnp.nan, snapped)

    def __nodes(self) -> _Nodes:
        """Return the nodes at the canonical precision, validating them there once."""
        if self.__values is None:
            raise GridInitializationError(
                "Only a DiscreteGrid declared with `values` has values; this grid "
                f"has the categories {self.categories}."
            )
        dtype = np.dtype(
            jnp.int32 if self.__holds_integers else canonical_float_dtype()
        )
        # An unpickled grid has no nodes yet, and its first reader can be a function
        # that JAX is tracing.
        with jax.ensure_compile_time_eval():
            return self.__nodes_by_dtype.get_or_build(
                key=dtype,
                build=functools.partial(
                    _build_nodes,
                    declared=self.__values,
                    tolerance=self.__tolerance,
                    dtype=dtype,
                ),
            )


class _Nodes(NamedTuple):
    """A value grid's nodes at one precision."""

    values: Int1D | Float1D
    """The nodes, int32 or at one float dtype."""
    midpoints: Float1D | None
    """The downward midpoints between float nodes; `None` for integers."""


def _build_nodes(
    *, declared: _DeclaredValues, tolerance: float, dtype: np.dtype
) -> _Nodes:
    """Store the declared values at `dtype`, or raise if they do not survive it."""
    is_integer = dtype.kind == "i"
    value_array = jnp.asarray(declared, dtype=dtype)
    stored = tuple(value_array.tolist())
    # A finite declared float can overflow the canonical precision.
    if not is_integer and not all(math.isfinite(value) for value in stored):
        raise GridInitializationError(
            f"`values` must remain finite at {value_array.dtype}; got {stored}."
        )
    # Distinct floats can round to equal nodes at the canonical precision.
    collision = _value_order_error(stored)
    if collision is not None:
        raise GridInitializationError(
            f"{collision} The values collide after rounding to {value_array.dtype}."
        )
    _validate_tolerance(
        tolerance=tolerance, value_array=value_array, is_integer=is_integer
    )
    midpoints = (
        None
        if is_integer
        else jnp.asarray(
            _downward_midpoints(nodes=np.asarray(value_array)),
            dtype=value_array.dtype,
        )
    )
    return _Nodes(values=value_array, midpoints=midpoints)


def _validate_values(*, scalars: _DeclaredValues, is_integer: bool) -> _DeclaredValues:
    """Return the normalized values, or raise if they are no value grid."""
    if len(scalars) == 0:
        raise GridInitializationError("`values` must hold at least one value.")
    message = _value_kind_error(
        scalars=scalars, is_integer=is_integer
    ) or _value_order_error(scalars)
    if message is not None:
        raise GridInitializationError(message)
    return scalars


def _value_kind_error(*, scalars: _DeclaredValues, is_integer: bool) -> str | None:
    """Report integer values outside int32 or float values that are not finite."""
    if is_integer:
        out_of_range = [
            value for value in scalars if not MISSING_CAT_CODE < value < 2**31
        ]
        if out_of_range:
            return (
                "Integer `values` must lie in the int32 range above its minimum, "
                f"[{MISSING_CAT_CODE + 1}, {2**31 - 1}]; got {out_of_range}."
            )
        return None
    non_finite = [value for value in scalars if not math.isfinite(value)]
    if non_finite:
        return f"`values` must be finite; got {non_finite}."
    return None


def _value_order_error(scalars: _DeclaredValues) -> str | None:
    """Report the first pair of values that is not strictly ascending."""
    for position, (left, right) in enumerate(itertools.pairwise(scalars)):
        if not left < right:
            return (
                "`values` must be strictly ascending; "
                f"values[{position}]={left} >= values[{position + 1}]={right}."
            )
    return None


def _validate_tolerance(
    *, tolerance: float, value_array: Int1D | Float1D, is_integer: bool
) -> None:
    """Raise unless `tolerance` matches each value to at most one node."""
    if is_integer:
        if tolerance != 0.0:
            raise GridInitializationError(
                "Integer `values` always match exactly; `tolerance` applies only "
                f"to float values, got tolerance={tolerance}."
            )
        return
    if not (math.isfinite(tolerance) and tolerance >= 0):
        raise GridInitializationError(
            f"`tolerance` must be finite and >= 0, got {tolerance}."
        )
    nodes = np.asarray(value_array)
    # Compared as the dtype it is applied at, against exact rational gaps: a
    # float subtraction of distant nodes can overflow.
    stored_tolerance = Fraction(float(nodes.dtype.type(tolerance)))
    if nodes.size > 1:
        half_gap = (
            min(
                Fraction(float(right)) - Fraction(float(left))
                for left, right in itertools.pairwise(nodes)
            )
            / 2
        )
        if not stored_tolerance < half_gap:
            raise GridInitializationError(
                f"`tolerance` must be below half the smallest gap between values "
                f"({float(half_gap)}), so a value matches at most one node; got "
                f"{tolerance}."
            )
    if tolerance > 0:
        spacing = np.spacing(np.abs(nodes))
        widest = int(np.argmax(spacing))
        if tolerance < spacing[widest]:
            raise GridInitializationError(
                f"`tolerance` {tolerance} is below the float spacing "
                f"{float(spacing[widest])} at the value {float(nodes[widest])} in "
                f"{nodes.dtype}, so it admits no value near that node. Use 0 for an "
                f"exact match or a tolerance of at least that spacing."
            )


def _within_tolerance(*, value: FloatND, node: FloatND, tolerance: float) -> BoolND:
    """Return whether each value lies within `tolerance` of its node.

    XLA flushes a subnormal result to zero, so `value - node` near the smallest
    normal float can read 0 for distinct floats. A zero tolerance is therefore
    decided by equality. A flushed difference is below the smallest normal, so it
    misleads only a tolerance below that too; such a tolerance is compared after
    scaling both sides by a power of two, which is exact for nodes below 1 and
    lifts every gap between distinct floats into the normal range. Otherwise the
    distance is compared as computed, so it is exact up to its rounding at the
    grid's dtype. XLA on CPU also reads a subnormal input as zero.
    """
    if tolerance == 0.0:
        return value == node
    dtype = np.dtype(node.dtype)
    if tolerance >= np.finfo(dtype).tiny:
        return jnp.abs(value - node) <= tolerance
    scale = dtype.type(2.0 ** (np.finfo(dtype).nmant + 1))
    scaled_tolerance = float(dtype.type(tolerance) * scale)
    return jnp.where(
        jnp.abs(node) < 1,
        jnp.abs(value * scale - node * scale) <= scaled_tolerance,
        jnp.abs(value - node) <= tolerance,
    )


def _nearest_index(*, midpoints: Float1D, value: FloatND) -> IntND:
    """Return the index of the float node closest to each value, the lower on a tie.

    `midpoints` holds, for each pair of adjacent nodes, the largest float at or
    below their exact midpoint, so a value owns the upper node exactly when it
    lies above that float. A value outside the nodes, infinity included, takes
    the end node. NaN takes an arbitrary node; callers decide what NaN means.
    """
    return jnp.searchsorted(midpoints, value, side="left").astype(jnp.int32)


def _downward_midpoints(*, nodes: np.ndarray) -> np.ndarray:
    """Return the largest float of the nodes' dtype at or below each exact midpoint.

    The midpoints are compared as exact rationals, so no rounding of a distance or
    a midpoint can move a value to the wrong side.
    """
    dtype = nodes.dtype.type
    cuts = []
    for left, right in itertools.pairwise(nodes):
        midpoint = (Fraction(float(left)) + Fraction(float(right))) / 2
        cut = dtype(float(midpoint))
        while Fraction(float(cut)) > midpoint:
            cut = np.nextafter(cut, dtype(-math.inf))
        while Fraction(float(np.nextafter(cut, dtype(math.inf)))) <= midpoint:
            cut = np.nextafter(cut, dtype(math.inf))
        cuts.append(cut)
    return np.asarray(cuts, dtype=nodes.dtype)


def _as_int32(value: ArrayLike) -> IntND:
    """Return integers as `int32`; one outside the `int32` range wraps.

    Host values are converted in NumPy, so JAX never sees a 64-bit host integer
    it would refuse at single precision.

    Raises:
        TypeError: If the values are not integers.

    """
    library = jnp if isinstance(value, jax.Array) else np
    integers = library.asarray(value)
    if integers.dtype.kind not in "iu":
        msg = f"Value-grid integers and codes must be integers; got {integers.dtype}."
        raise TypeError(msg)
    return jnp.asarray(integers.astype(library.int32))


def _as_float_query(*, value: ArrayLike, dtype: np.dtype) -> FloatND:
    """Return queries at the grid's float dtype, converting host values directly."""
    if isinstance(value, jax.Array):
        return value.astype(dtype)
    return jnp.asarray(np.asarray(value).astype(dtype))


def read_at_codes(
    *, array: ValueND, positions: tuple[_CodeIndex | int | slice, ...]
) -> ValueND:
    """Return `array[positions]`, a fill value wherever a code lies off its axis.

    A code outside `0..n-1`, including `MISSING_CAT_CODE` and `-1`, reads NaN
    from a floating array and the dtype's fill value (the most negative signed
    integer, for instance) from any other. Nothing is clamped onto an end node or
    wrapped onto the last one, so a read of an off-grid next state cannot pass
    for a value.
    """
    return array.at[positions].get(mode="fill", wrap_negative_indices=False)
