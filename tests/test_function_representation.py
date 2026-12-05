from dataclasses import make_dataclass
from functools import partial
from types import MappingProxyType
from typing import cast

import jax.numpy as jnp
import pytest

from _lcm.grids import ContinuousGrid
from _lcm.regime_building.V import (
    VInterpolationInfo,
    _fail_if_interpolation_axes_are_not_last,
    _get_coordinate_finder,
    _get_interpolator,
    _get_lookup_function,
    get_V_interpolator,
)
from _lcm.typing import DataclassInstance
from _lcm.utils.dispatchers import productmap
from lcm import LinSpacedGrid
from lcm.grids import DiscreteGrid
from lcm.typing import ContinuousState, DiscreteState, FloatND, ScalarInt


@pytest.fixture
def binary_discrete_grid() -> DiscreteGrid:
    # `make_dataclass` is typed as returning a bare `type`.
    cls = cast(
        "type[DataclassInstance]",
        make_dataclass("BinaryCategory", [("a", ScalarInt), ("b", ScalarInt)]),
    )
    type.__setattr__(cls, "a", jnp.int32(0))
    type.__setattr__(cls, "b", jnp.int32(1))
    return DiscreteGrid(category_class=cls)


@pytest.fixture
def dummy_continuous_grid() -> LinSpacedGrid:
    return LinSpacedGrid(start=0, stop=1, n_points=2)


def test_function_evaluator_with_one_continuous_variable() -> None:
    wealth_grid = LinSpacedGrid(start=-3, stop=3, n_points=7)

    v_interpolation_info = VInterpolationInfo(
        state_names=("wealth",),
        discrete_states=MappingProxyType({}),
        continuous_states=MappingProxyType(
            {
                "wealth": wealth_grid,
            }
        ),
    )

    next_V_arr = jnp.pi * wealth_grid.to_jax() + 2

    # create the evaluator
    evaluator = get_V_interpolator(
        v_interpolation_info=v_interpolation_info,
        state_prefix="next_",
        V_arr_name="next_V_arr",
    )

    # partial the function values into the evaluator
    func = partial(evaluator, next_V_arr=next_V_arr)

    # test the evaluator
    got = func(next_wealth=jnp.asarray(0.5))
    expected = 0.5 * jnp.pi + 2
    assert jnp.allclose(got, expected)


def test_function_evaluator_with_one_discrete_variable(
    binary_discrete_grid: DiscreteGrid,
) -> None:
    next_V_arr = jnp.array([1, 2])

    v_interpolation_info = VInterpolationInfo(
        state_names=("working",),
        discrete_states=MappingProxyType({"working": binary_discrete_grid}),
        continuous_states=MappingProxyType({}),
    )

    # create the evaluator
    evaluator = get_V_interpolator(
        v_interpolation_info=v_interpolation_info,
        state_prefix="next_",
        V_arr_name="next_V_arr",
    )

    # partial the function values into the evaluator
    func = partial(evaluator, next_V_arr=next_V_arr)

    # test the evaluator
    assert func(next_working=0) == 1
    assert func(next_working=1) == 2


def test_function_evaluator(binary_discrete_grid: DiscreteGrid) -> None:
    """Test get_precalculated_function_evaluator in simple example.

    - One discrete state variable: retired (True, False)
    - One discrete action variable: insured ("yes", "no")
    - Two continuous state variables:
        - wealth (linspace(100, 1100, 6))
        - human_capital (linspace(-3, 3, 7))

    The utility function is wealth + human_capital + c. c takes a different
    value for each discrete state action combination.

    The setup of v_interpolation_info here is quite long. Usually these inputs will be
    generated from a model specification.

    """
    # create a value function array
    discrete_part = jnp.arange(4).repeat(6 * 7).reshape((2, 2, 6, 7)) * 100

    cont_func = productmap(
        func=lambda x, y: x + y,
        variables=("x", "y"),
        batch_sizes=dict.fromkeys(("x", "y"), 0),
    )
    cont_part = cont_func(x=jnp.linspace(100, 1100, 6), y=jnp.linspace(-3, 3, 7))

    next_V_arr = discrete_part + cont_part

    # create info on discrete variables
    discrete_vars = {
        "retired": binary_discrete_grid,
        "insured": binary_discrete_grid,
    }

    # create info on continuous grids
    continuous_vars: dict[str, ContinuousGrid] = {
        "wealth": LinSpacedGrid(start=100, stop=1100, n_points=6),
        "human_capital": LinSpacedGrid(start=-3, stop=3, n_points=7),
    }

    # create info on axis of value function array
    var_names = ("retired", "insured", "wealth", "human_capital")

    v_interpolation_info = VInterpolationInfo(
        state_names=var_names,
        discrete_states=MappingProxyType(discrete_vars),
        continuous_states=MappingProxyType(continuous_vars),
    )

    # create the evaluator
    evaluator = get_V_interpolator(
        v_interpolation_info=v_interpolation_info,
        state_prefix="next_",
        V_arr_name="next_V_arr",
    )

    out = evaluator(
        next_retired=1,
        next_insured=0,
        next_wealth=jnp.asarray(600.0),
        next_human_capital=jnp.asarray(1.5),
        next_V_arr=next_V_arr,
    )

    assert jnp.allclose(out, 801.5)


def test_get_lookup_function() -> None:
    array = jnp.arange(6).reshape(3, 2)
    func = _get_lookup_function(array_name="my_array", axis_names=["a", "b"])

    pure_lookup_func = partial(func, my_array=array)
    calculated = pure_lookup_func(a=2, b=0)
    assert calculated == 4


def test_get_coordinate_finder() -> None:
    find_coordinate = _get_coordinate_finder(
        in_name="wealth",
        grid=LinSpacedGrid(start=0, stop=10, n_points=21),
    )
    find_coordinate = partial(find_coordinate)
    calculated = find_coordinate(wealth=jnp.asarray(5.75))
    assert calculated == 11.5


def test_get_interpolator() -> None:
    interpolate = _get_interpolator(
        name_of_values_on_grid="vf",
        axis_names=["wealth", "working"],
    )

    def _utility(*, wealth: ContinuousState, working: DiscreteState) -> FloatND:
        return 2 * wealth - working

    prod_utility = productmap(
        func=_utility,
        variables=("wealth", "working"),
        batch_sizes=dict.fromkeys(("wealth", "working"), 0),
    )

    values = prod_utility(
        wealth=jnp.arange(4, dtype=float),
        working=jnp.arange(3, dtype=float),
    )

    calculated = interpolate(vf=values, wealth=2.5, working=2)

    assert calculated == 3


@pytest.mark.illustrative
def test_get_function_evaluator_illustrative() -> None:
    a_grid = LinSpacedGrid(start=0, stop=1, n_points=3)

    v_interpolation_info = VInterpolationInfo(
        state_names=("a",),
        discrete_states=MappingProxyType({}),
        continuous_states=MappingProxyType(
            {
                "a": a_grid,
            }
        ),
    )

    values = jnp.pi * a_grid.to_jax() + 2

    # create the evaluator
    evaluator = get_V_interpolator(
        v_interpolation_info=v_interpolation_info,
        V_arr_name="values_name",
        state_prefix="prefix_",
    )

    # partial the function values into the evaluator
    f = partial(evaluator, values_name=values)

    got = f(prefix_a=jnp.asarray(0.25))
    expected = jnp.pi * 0.25 + 2

    assert jnp.allclose(got, expected)


@pytest.mark.illustrative
def test_get_lookup_function_illustrative() -> None:
    values = jnp.array([0, 1, 4])
    func = _get_lookup_function(array_name="xyz", axis_names=["a"])
    pure_lookup_func = partial(func, xyz=values)

    assert pure_lookup_func(a=2) == 4


@pytest.mark.illustrative
def test_get_coordinate_finder_illustrative() -> None:
    find_coordinate = _get_coordinate_finder(
        in_name="a",
        grid=LinSpacedGrid(start=0, stop=1, n_points=3),
    )
    assert find_coordinate(a=jnp.asarray(0.0)) == 0
    assert find_coordinate(a=jnp.asarray(0.5)) == 1
    assert find_coordinate(a=jnp.asarray(1.0)) == 2
    assert find_coordinate(a=jnp.asarray(0.25)) == 0.5


@pytest.mark.illustrative
def test_get_interpolator_illustrative() -> None:
    interpolate = _get_interpolator(
        name_of_values_on_grid="test_name",
        axis_names=["a", "b"],
    )

    def f(*, a: FloatND, b: FloatND) -> FloatND:
        return a - b

    prod_f = productmap(
        func=f, variables=("a", "b"), batch_sizes=dict.fromkeys(("a", "b"), 0)
    )

    values = prod_f(a=jnp.arange(2, dtype=float), b=jnp.arange(3, dtype=float))

    assert interpolate(test_name=values, a=0.5, b=0) == 0.5
    assert interpolate(test_name=values, a=0.5, b=1) == -0.5
    assert interpolate(test_name=values, a=0, b=0.5) == -0.5
    assert interpolate(test_name=values, a=0.5, b=1.5) == -1


@pytest.mark.illustrative
def test_fail_if_interpolation_axes_are_not_last_illustrative(
    dummy_continuous_grid: LinSpacedGrid,
) -> None:
    # Empty intersection of var_names and continuous_vars

    v_interpolation_info = VInterpolationInfo(
        state_names=("a", "b"),
        continuous_states=MappingProxyType(
            {
                "c": dummy_continuous_grid,
            }
        ),
        discrete_states=MappingProxyType({}),
    )

    _fail_if_interpolation_axes_are_not_last(v_interpolation_info)  # does not fail

    # Non-empty intersection but correct order

    v_interpolation_info = VInterpolationInfo(
        state_names=("a", "b", "c"),
        continuous_states=MappingProxyType(
            {
                "b": dummy_continuous_grid,
                "c": dummy_continuous_grid,
                "d": dummy_continuous_grid,
            }
        ),
        discrete_states=MappingProxyType({}),
    )

    _fail_if_interpolation_axes_are_not_last(v_interpolation_info)  # does not fail

    # Non-empty intersection and in-correct order

    v_interpolation_info = VInterpolationInfo(
        state_names=("b", "c", "a"),  # "b", "c" are not last anymore
        continuous_states=MappingProxyType(
            {
                "b": dummy_continuous_grid,
                "c": dummy_continuous_grid,
                "d": dummy_continuous_grid,
            }
        ),
        discrete_states=MappingProxyType({}),
    )

    with pytest.raises(ValueError, match="Continuous variables need to be the last"):
        _fail_if_interpolation_axes_are_not_last(v_interpolation_info)


def test_function_evaluator_performs_linear_extrapolation() -> None:
    wealth_grid = LinSpacedGrid(start=0, stop=3, n_points=7)

    v_interpolation_info = VInterpolationInfo(
        state_names=("wealth",),
        discrete_states=MappingProxyType({}),
        continuous_states=MappingProxyType(
            {
                "wealth": wealth_grid,
            }
        ),
    )

    next_V_arr = jnp.pi * wealth_grid.to_jax() + 2

    # create the evaluator
    evaluator = get_V_interpolator(
        v_interpolation_info=v_interpolation_info,
        state_prefix="next_",
        V_arr_name="next_V_arr",
    )

    # partial the function values into the evaluator
    func = partial(evaluator, next_V_arr=next_V_arr)

    # test the evaluator on values outside the grid
    wealth_outside_of_grid = [-0.5, 3.5, 10.0]
    # We expect linear extrapolation
    expected = jnp.pi * jnp.array(wealth_outside_of_grid) + 2

    got = jnp.array([func(next_wealth=jnp.asarray(w)) for w in wealth_outside_of_grid])
    assert jnp.allclose(got, expected)
