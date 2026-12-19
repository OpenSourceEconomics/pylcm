"""A planner tile changes the working window, preserving the full state product."""

import functools
from collections.abc import Callable, Sequence
from typing import Protocol, TypeGuard, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.core import ShapedArray
from jax.extend.core import JaxprEqn
from numpy.testing import assert_array_equal

from _lcm.utils import dispatchers
from lcm.typing import BoolND, FloatND
from tests.conftest import assert_agrees_to_ulp


def _evaluate_grouped_cell(
    *, first: FloatND, second: FloatND, last: FloatND
) -> FloatND:
    """Expose independent nonlinear work on a coordinate prefix and final axis."""
    return jnp.sqrt(first + second) + jnp.exp(last)


class _GraphEquations(Protocol):
    @property
    def eqns(self) -> Sequence[JaxprEqn]: ...


def _has_equations[GraphValue](graph: GraphValue) -> TypeGuard[_GraphEquations]:
    return hasattr(graph, "eqns")


def _primitive_input_shapes(*, graph: object, name: str) -> list[tuple[int, ...]]:  # noqa: PAN001 - Foreign IR parameters include arbitrary non-graph metadata.
    """Collect operand shapes through nested mapping and reduction bodies."""
    if not _has_equations(graph=graph):
        if hasattr(graph, "jaxpr"):
            return _primitive_input_shapes(graph=graph.jaxpr, name=name)
        return []
    shapes = []
    for equation in graph.eqns:
        if equation.primitive.name == name:
            aval = equation.invars[0].aval
            assert isinstance(aval, ShapedArray)
            shapes.append(aval.shape)
        for parameter in equation.params.values():
            children = (
                parameter if isinstance(parameter, tuple | list) else (parameter,)
            )
            for child in children:
                shapes.extend(_primitive_input_shapes(graph=child, name=name))
    return shapes


@pytest.mark.parametrize("width", [8, 30, 40])
def test_tiled_product_limits_coordinate_only_nonlinear_work(*, width: int) -> None:
    """Grouped final-coordinate work fits its grid; flat work fits the window."""
    mapped = functools.partial(
        cast(
            "Callable[..., FloatND]",
            dispatchers.tiled_productmap(
                func=_evaluate_grouped_cell,
                variables=("first", "second", "last"),
                width_keyword="cell_width",
            ),
        ),
        cell_width=width,
    )
    traced = jax.make_jaxpr(mapped)(
        first=jnp.asarray([1.0, 2.0]),
        second=jnp.asarray([1.0, 2.0, 3.0]),
        last=jnp.asarray([0.0, 0.125, 0.25, 0.375, 0.5]),
    )
    shapes = _primitive_input_shapes(graph=traced, name="exp")
    maximum_window = 5 if width >= 10 else width
    assert (
        max((np.prod(shape) for shape in shapes), default=width + 1) <= maximum_window
    )


def test_partial_product_bounds_prefix_nonlinear_rank() -> None:
    """A partial window's prefix work adds at most one batch axis to the scalar body."""
    mapped = functools.partial(
        cast(
            "Callable[..., FloatND]",
            dispatchers.tiled_productmap(
                func=_evaluate_grouped_cell,
                variables=("first", "second", "last"),
                width_keyword="cell_width",
            ),
        ),
        cell_width=10,
    )
    traced = jax.make_jaxpr(mapped)(
        first=jnp.asarray([1.0, 2.0]),
        second=jnp.asarray([1.0, 2.0, 3.0]),
        last=jnp.asarray([0.0, 0.125, 0.25, 0.375, 0.5]),
    )
    shapes = _primitive_input_shapes(graph=traced, name="sqrt")
    assert max((len(shape) for shape in shapes), default=2) <= 1


@pytest.mark.parametrize("width", [1, 4, 8, 11, 30, 40])
def test_grouped_product_respects_combined_window(*, width: int) -> None:
    """The two independent nonlinear operand windows fit the admitted cell width."""
    mapped = functools.partial(
        cast(
            "Callable[..., FloatND]",
            dispatchers.tiled_productmap(
                func=_evaluate_grouped_cell,
                variables=("first", "second", "last"),
                width_keyword="cell_width",
            ),
        ),
        cell_width=width,
    )
    traced = jax.make_jaxpr(mapped)(
        first=jnp.asarray([1.0, 2.0]),
        second=jnp.asarray([1.0, 2.0, 3.0]),
        last=jnp.asarray([0.0, 0.125, 0.25, 0.375, 0.5]),
    )
    prefix = _primitive_input_shapes(graph=traced, name="sqrt")
    final = _primitive_input_shapes(graph=traced, name="exp")
    prefix_window = max((np.prod(shape) for shape in prefix), default=width + 1)
    final_window = max((np.prod(shape) for shape in final), default=width + 1)
    if width >= 10:
        assert prefix_window * final_window <= width
    else:
        assert max(prefix_window, final_window) <= width


@pytest.mark.parametrize("width", [1, 4, 8, 30, 40])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "variables", [("first", "second", "last"), ("last", "second", "first")]
)
def test_grouped_product_matches_scalar_enumeration(
    *, width: int, compiled: bool, variables: tuple[str, ...]
) -> None:
    """Every nonlinear output retains its declared Cartesian coordinate order."""
    arguments = {
        "first": jnp.asarray([1.0, 2.0]),
        "second": jnp.asarray([1.0, 2.0, 3.0]),
        "last": jnp.asarray([0.0, 0.125, 0.25, 0.375, 0.5]),
    }
    expected = np.asarray(
        [
            [
                [
                    np.sqrt(first + second) + np.exp(last)
                    for last in [0.0, 0.125, 0.25, 0.375, 0.5]
                ]
                for second in [1.0, 2.0, 3.0]
            ]
            for first in [1.0, 2.0]
        ],
        dtype=arguments["first"].dtype,
    )
    if variables[0] == "last":
        expected = expected.transpose((2, 1, 0))
    mapped = functools.partial(
        cast(
            "Callable[..., FloatND]",
            dispatchers.tiled_productmap(
                func=_evaluate_grouped_cell,
                variables=variables,
                width_keyword="cell_width",
            ),
        ),
        cell_width=width,
    )
    run = jax.jit(mapped) if compiled else mapped
    assert_agrees_to_ulp(got=run(**arguments), expected=expected, n_ulp=4)


def _evaluate_cell(
    *, first: FloatND, second: FloatND, offset: FloatND
) -> tuple[FloatND, BoolND]:
    """Distinguish every coordinate, a trailing value axis, and a Boolean leaf."""
    return (
        jnp.stack((10.0 * first + second + offset, first - 2.0 * second)),
        first > second,
    )


def _build_mapper(
    *,
    variables: tuple[str, ...],
    untiled_variables: tuple[str, ...] = (),
    broadcast_variables: tuple[str, ...] = (),
) -> Callable[..., tuple[FloatND, BoolND]]:
    """Obtain the new mapping boundary without hiding a missing implementation."""
    build = cast(
        "Callable[..., Callable[..., tuple[FloatND, BoolND]]]",
        dispatchers.tiled_productmap,
    )
    return build(
        func=_evaluate_cell,
        variables=variables,
        width_keyword="cell_width",
        untiled_variables=untiled_variables,
        broadcast_variables=broadcast_variables,
    )


@pytest.mark.parametrize("width", [1, 4, 6, 9])
@pytest.mark.parametrize("variables", [("first", "second"), ("second", "first")])
@pytest.mark.parametrize("compiled", [False, True])
def test_state_tiles_preserve_coordinate_order_and_output_tree(
    *, width: int, variables: tuple[str, ...], compiled: bool
) -> None:
    """Dividing, remainder, full and clamped tiles preserve every coordinate once."""
    mapped = functools.partial(_build_mapper(variables=variables), cell_width=width)
    arguments = {
        "first": jnp.asarray([1.0, 3.0]),
        "second": jnp.asarray([2.0, 4.0, 7.0]),
        "offset": jnp.asarray(5.0),
    }
    expected_values = np.asarray(
        [
            [
                [10.0 * first + second + 5.0, first - 2.0 * second]
                for second in [2.0, 4.0, 7.0]
            ]
            for first in [1.0, 3.0]
        ]
    )
    if variables[0] == "second":
        expected_values = expected_values.swapaxes(0, 1)
    run = jax.jit(mapped) if compiled else mapped
    values, _flags = run(**arguments)
    assert_agrees_to_ulp(got=values, expected=expected_values, n_ulp=4)


@pytest.mark.parametrize("width", [1, 4, 6, 9])
@pytest.mark.parametrize("variables", [("first", "second"), ("second", "first")])
@pytest.mark.parametrize("compiled", [False, True])
def test_state_tiles_preserve_exact_flags(
    *, width: int, variables: tuple[str, ...], compiled: bool
) -> None:
    """Boolean leaves keep their coordinate axes independently of value channels."""
    mapped = functools.partial(_build_mapper(variables=variables), cell_width=width)
    run = jax.jit(mapped) if compiled else mapped
    _values, flags = run(
        first=jnp.asarray([1.0, 3.0]),
        second=jnp.asarray([2.0, 4.0, 7.0]),
        offset=jnp.asarray(5.0),
    )
    expected = np.asarray([[False, False, False], [True, False, False]])
    assert_array_equal(flags, expected if variables[0] == "first" else expected.T)


def test_state_tiles_preserve_boolean_dtype() -> None:
    """Reconstruction retains a decision leaf's Boolean type."""
    _values, flags = _build_mapper(variables=("first", "second"))(
        first=jnp.asarray([1.0, 3.0]),
        second=jnp.asarray([2.0, 4.0, 7.0]),
        offset=jnp.asarray(5.0),
        cell_width=4,
    )
    assert flags.dtype == jnp.bool_


def test_an_empty_product_adds_no_output_axis() -> None:
    """A scalar cell function remains scalar over an empty product of variables."""
    values, _flags = _build_mapper(variables=())(
        first=jnp.asarray(2.0), second=jnp.asarray(3.0), offset=jnp.asarray(5.0)
    )
    assert_array_equal(values, np.asarray([28.0, -4.0]))


def test_singleton_coordinates_retain_their_axes() -> None:
    """A one-cell product still publishes one axis per declared coordinate."""
    values, _flags = _build_mapper(variables=("first", "second"))(
        first=jnp.asarray([2.0]), second=jnp.asarray([3.0]), offset=jnp.asarray(5.0)
    )
    assert_array_equal(values, np.asarray([[[28.0, -4.0]]]))


def test_flat_cell_indices_cannot_overflow_int32() -> None:
    """Oversized products fail before allocating or indexing the flat cell vector."""
    mapped = functools.partial(
        _build_mapper(variables=("first", "second")), cell_width=4
    )
    with pytest.raises(ValueError, match="int32 index range"):
        jax.eval_shape(
            mapped,
            first=jax.ShapeDtypeStruct((50_000,), jnp.float32),
            second=jax.ShapeDtypeStruct((50_000,), jnp.float32),
            offset=jax.ShapeDtypeStruct((), jnp.float32),
        )


@pytest.mark.parametrize(("width", "expected_lengths"), [(1, [6]), (4, [1]), (6, [])])
def test_state_width_changes_the_actual_compiled_loop(
    *, width: int, expected_lengths: list[int]
) -> None:
    """Small windows scan flat cells; two final-coordinate groups vectorize here."""
    mapped = functools.partial(
        _build_mapper(variables=("first", "second")), cell_width=width
    )
    traced = jax.make_jaxpr(mapped)(
        first=jnp.asarray([1.0, 3.0]),
        second=jnp.asarray([2.0, 4.0, 7.0]),
        offset=jnp.asarray(5.0),
    )
    lengths = [
        equation.params["length"]
        for equation in traced.jaxpr.eqns
        if equation.primitive.name == "scan"
    ]
    assert lengths == expected_lengths


@pytest.mark.parametrize("untiled", [("first",), ("second",)])
@pytest.mark.parametrize("width", [1, 2, 3])
def test_untiled_outer_axes_restore_canonical_product_order(
    *, untiled: tuple[str, ...], width: int
) -> None:
    """An outer axis can follow a tiled axis in the published coordinate order."""
    mapped = _build_mapper(
        variables=("first", "second"),
        untiled_variables=untiled,
    )
    values, _flags = jax.jit(functools.partial(mapped, cell_width=width))(
        first=jnp.asarray([1.0, 3.0]),
        second=jnp.asarray([2.0, 4.0, 7.0]),
        offset=jnp.asarray(5.0),
    )
    assert_agrees_to_ulp(
        got=values,
        expected=np.asarray(
            [
                [[17.0, -3.0], [19.0, -7.0], [22.0, -13.0]],
                [[37.0, -1.0], [39.0, -5.0], [42.0, -11.0]],
            ]
        ),
        n_ulp=4,
    )


@pytest.mark.parametrize("untiled", [("first",), ("second",)])
def test_untiled_outer_axes_restore_exact_flag_order(
    *, untiled: tuple[str, ...]
) -> None:
    mapped = _build_mapper(
        variables=("first", "second"),
        untiled_variables=untiled,
    )
    _values, flags = jax.jit(functools.partial(mapped, cell_width=2))(
        first=jnp.asarray([1.0, 3.0]),
        second=jnp.asarray([2.0, 4.0, 7.0]),
        offset=jnp.asarray(5.0),
    )
    assert_array_equal(flags, np.asarray([[False, False, False], [True, False, False]]))


def _primitive_count(*, graph: object, name: str) -> int:  # noqa: PAN001 - Foreign IR parameters include arbitrary non-graph metadata.
    """Count one primitive across nested mapping and reduction bodies."""
    if not _has_equations(graph=graph):
        if hasattr(graph, "jaxpr"):
            return _primitive_count(graph=graph.jaxpr, name=name)
        return 0
    total = 0
    for equation in graph.eqns:
        total += equation.primitive.name == name
        for parameter in equation.params.values():
            children = (
                parameter if isinstance(parameter, tuple | list) else (parameter,)
            )
            total += sum(_primitive_count(graph=child, name=name) for child in children)
    return total


@pytest.mark.parametrize(
    ("variables", "width", "expected_gathers"),
    [
        # One coordinate, one tile: the whole grid is the window.
        (("first",), 2, 0),
        # Two coordinates, one tile: a single-grid prefix and a whole final axis.
        (("first", "second"), 6, 0),
        # A window narrower than the final grid still decodes a flat index.
        (("first", "second"), 2, 2),
        # Three coordinates, one tile: every grid is its own window.
        (("first", "second", "last"), 30, 0),
        # Three coordinates, a partial tile: the prefix keeps its flat decode.
        (("first", "second", "last"), 10, 2),
    ],
)
def test_whole_coordinate_windows_read_their_grid_without_an_index_gather(
    *, variables: tuple[str, ...], width: int, expected_gathers: int
) -> None:
    """A window covering a grid maps that grid, instead of gathering from it.

    A gather of every element of a period-invariant grid is an identity that the
    compiler cannot see through: it hides the grid behind a computed operand and
    changes how the backend partitions the consuming fusions. A window that covers
    the grid therefore vectorizes over the grid itself.
    """
    grids = {
        "first": jnp.asarray([1.0, 2.0]),
        "second": jnp.asarray([1.0, 2.0, 3.0]),
        "last": jnp.asarray([0.0, 0.125, 0.25, 0.375, 0.5]),
    }
    arguments = {
        name: grid if name in variables else jnp.asarray(0.5)
        for name, grid in grids.items()
    }
    mapped = functools.partial(
        cast(
            "Callable[..., FloatND]",
            dispatchers.tiled_productmap(
                func=_evaluate_grouped_cell,
                variables=variables,
                width_keyword="cell_width",
            ),
        ),
        cell_width=width,
    )
    traced = jax.make_jaxpr(mapped)(**arguments)
    assert _primitive_count(graph=traced, name="gather") == expected_gathers


@pytest.mark.parametrize("variables", [("first", "second"), ("second", "first")])
@pytest.mark.parametrize("width", [1, 2, 3, 6, 12])
def test_whole_coordinate_windows_do_not_move_a_single_bit(
    *, variables: tuple[str, ...], width: int
) -> None:
    """Every tile width returns exactly the untiled product, bit for bit."""
    arguments = {
        "first": jnp.asarray([1.0, 2.0]),
        "second": jnp.asarray([1.0, 2.0, 3.0]),
        "last": jnp.asarray([0.25]),
    }
    mapped = cast(
        "Callable[..., FloatND]",
        dispatchers.tiled_productmap(
            func=_evaluate_grouped_cell,
            variables=variables,
            width_keyword="cell_width",
        ),
    )
    untiled = cast(
        "Callable[..., FloatND]",
        dispatchers.productmap(
            func=_evaluate_grouped_cell,
            variables=variables,
            batch_sizes=frozendict.fromkeys(variables, 0),
        ),
    )
    got = mapped(**arguments, cell_width=width)
    assert_array_equal(np.asarray(got), np.asarray(untiled(**arguments)))


@pytest.mark.parametrize("broadcast", [("first",), ("second",)])
@pytest.mark.parametrize("width", [1, 2, 3, 6])
def test_broadcast_axes_restore_canonical_product_order(
    *, broadcast: tuple[str, ...], width: int
) -> None:
    """A broadcast axis keeps its declared position in every output leaf."""
    mapped = _build_mapper(variables=("first", "second"), broadcast_variables=broadcast)
    values, _flags = jax.jit(functools.partial(mapped, cell_width=width))(
        first=jnp.asarray([1.0, 3.0]),
        second=jnp.asarray([2.0, 4.0, 7.0]),
        offset=jnp.asarray(5.0),
    )
    assert_agrees_to_ulp(
        got=values,
        expected=np.asarray(
            [
                [[17.0, -3.0], [19.0, -7.0], [22.0, -13.0]],
                [[37.0, -1.0], [39.0, -5.0], [42.0, -11.0]],
            ]
        ),
        n_ulp=4,
    )


def _evaluate_first_blind_work(
    *, first: FloatND, second: FloatND, last: FloatND
) -> FloatND:
    """Mix work reading every coordinate (`sqrt`) with work blind to `first` (`exp`)."""
    return jnp.sqrt(first + second + last) + jnp.exp(second * last)


def _max_operand_size(*, width: int, broadcast: tuple[str, ...], primitive: str) -> int:
    """Largest operand of `primitive` in the traced 2 x 3 x 5 product."""
    mapped = functools.partial(
        cast(
            "Callable[..., FloatND]",
            dispatchers.tiled_productmap(
                func=_evaluate_first_blind_work,
                variables=("first", "second", "last"),
                width_keyword="cell_width",
                broadcast_variables=broadcast,
            ),
        ),
        cell_width=width,
    )
    traced = jax.make_jaxpr(mapped)(
        first=jnp.asarray([1.0, 2.0]),
        second=jnp.asarray([1.0, 2.0, 3.0]),
        last=jnp.asarray([0.0, 0.125, 0.25, 0.375, 0.5]),
    )
    return int(
        max(
            np.prod(shape)
            for shape in _primitive_input_shapes(graph=traced, name=primitive)
        )
    )


@pytest.mark.parametrize(
    ("broadcast", "width", "expected"),
    [((), 10, 10), (("first",), 10, 5), ((), 30, 15), (("first",), 30, 15)],
)
def test_broadcast_axis_leaves_work_blind_to_it_unbatched(
    *, broadcast: tuple[str, ...], width: int, expected: int
) -> None:
    """Work that never reads a broadcast coordinate runs once per remaining cell.

    A window covering the whole product maps the named grids, which leaves such work
    unbatched along the coordinate it never reads even without a broadcast axis.
    """
    assert (
        _max_operand_size(width=width, broadcast=broadcast, primitive="exp") == expected
    )


@pytest.mark.parametrize("width", [2, 6, 10, 30])
def test_broadcast_axis_counts_toward_the_window(*, width: int) -> None:
    """Work reading every coordinate stays within the width in product points."""
    assert (
        _max_operand_size(width=width, broadcast=("first",), primitive="sqrt") <= width
    )


@pytest.mark.parametrize("width", [1, 3, 5])
def test_broadcast_mapper_fills_a_window_that_is_not_a_broadcast_multiple(
    *, width: int
) -> None:
    """At a width that is not a multiple of the broadcast extent, the window holds
    exactly `width` points, with the broadcast coordinate in the flat cell."""
    assert (
        _max_operand_size(width=width, broadcast=("first",), primitive="sqrt") == width
    )
