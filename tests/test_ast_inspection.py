"""Tests for AST-based array parameter indexing detection."""

from dataclasses import dataclass

import pytest

from _lcm.regime_building.schedules import _period_masked
from _lcm.regime_building.transition_support import (
    _SupportedStochasticTransition,
)
from _lcm.utils.ast_inspection import _get_func_indexing_params
from lcm.typing import FloatND, UserFunction


def _good_multi(*, period: int, health: int, probs_array: FloatND) -> FloatND:
    return probs_array[period, health]


def _good_single(*, health: int, probs_array: FloatND) -> FloatND:
    return probs_array[health]


def _good_three(
    *, period: int, work: int, partner: int, probs_array: FloatND
) -> FloatND:
    return probs_array[period, work, partner]


def test_get_func_indexing_params_multi() -> None:
    assert _get_func_indexing_params(
        func=_good_multi, array_param_name="probs_array"
    ) == ("period", "health")


def test_get_func_indexing_params_single() -> None:
    assert _get_func_indexing_params(
        func=_good_single, array_param_name="probs_array"
    ) == ("health",)


def test_get_func_indexing_params_three() -> None:
    assert _get_func_indexing_params(
        func=_good_three, array_param_name="probs_array"
    ) == ("period", "work", "partner")


def _swapped(*, period: int, health: int, probs_array: FloatND) -> FloatND:
    return probs_array[health, period]


def test_get_func_indexing_params_detects_actual_order() -> None:
    """AST returns the ACTUAL subscript order, not signature order."""
    assert _get_func_indexing_params(func=_swapped, array_param_name="probs_array") == (
        "health",
        "period",
    )


def _computed_index(*, period: int, health: int, probs_array: FloatND) -> FloatND:
    return probs_array[period - 1, health]


def _mixed_bare_and_computed(
    *, period: int, health: int, probs_array: FloatND
) -> FloatND:
    return probs_array[period, health - 1]


@pytest.mark.parametrize("func", [_computed_index, _mixed_bare_and_computed])
def test_computed_index_raises(func: UserFunction) -> None:
    """Computed indices raise ValueError with recipe for fix."""
    with pytest.raises(ValueError, match="computed indices"):
        _get_func_indexing_params(func=func, array_param_name="probs_array")


def _aliased_variable(*, period: int, health: int, probs_array: FloatND) -> FloatND:
    idx = period
    return probs_array[idx, health]


def test_aliased_variable_detected_by_ast() -> None:
    """Aliased variable `idx` is not a function param — raises ValueError."""
    with pytest.raises(ValueError, match="not function parameters"):
        _get_func_indexing_params(
            func=_aliased_variable, array_param_name="probs_array"
        )


def _no_subscript(*, period: int, health: int, probs_array: FloatND) -> FloatND:  # noqa: ARG001
    return probs_array


def test_no_subscript_returns_empty() -> None:
    """Array param without subscript — no indexing params."""
    assert (
        _get_func_indexing_params(func=_no_subscript, array_param_name="probs_array")
        == ()
    )


def _no_probs_param(*, period: int, health: int) -> int:
    return period + health


def test_scalar_function_returns_empty() -> None:
    assert (
        _get_func_indexing_params(func=_no_probs_param, array_param_name="nonexistent")
        == ()
    )


def test_lambda_raises() -> None:
    """Lambda functions raise TypeError."""
    func = lambda health, probs_array: probs_array[health]  # noqa: E731
    with pytest.raises(TypeError, match="lambda"):
        _get_func_indexing_params(func=func, array_param_name="probs_array")


def _custom_array(*, period: int, health: int, wage_grid: FloatND) -> FloatND:
    return wage_grid[period, health]


def test_non_probs_array_param() -> None:
    """Work with array param names other than probs_array."""
    assert _get_func_indexing_params(
        func=_custom_array, array_param_name="wage_grid"
    ) == ("period", "health")


def _custom_array_wrong_order(
    *, period: int, health: int, wage_grid: FloatND
) -> FloatND:
    return wage_grid[health, period]


def test_non_probs_array_param_actual_order() -> None:
    """AST returns actual subscript order for non-probs_array params."""
    assert _get_func_indexing_params(
        func=_custom_array_wrong_order, array_param_name="wage_grid"
    ) == ("health", "period")


def _dict_subscript(
    *, config: dict[str, float], period: int, probs_array: FloatND
) -> FloatND:
    threshold = config["threshold"]  # noqa: F841
    return probs_array[period]


def test_dict_subscript_not_confused_with_array() -> None:
    """Dict subscripts (string keys) are not mistaken for array indexing."""
    assert _get_func_indexing_params(
        func=_dict_subscript, array_param_name="probs_array"
    ) == ("period",)


def _param_subscripted_before_array(
    *, lookup: FloatND, period: int, health: int, arr: FloatND
) -> FloatND:
    threshold = lookup[period]  # noqa: F841
    return arr[period, health]


def test_array_param_name_skips_false_positive() -> None:
    """Named array_param_name avoids false positive from earlier subscripts."""
    assert _get_func_indexing_params(
        func=_param_subscripted_before_array, array_param_name="arr"
    ) == ("period", "health")


def _multiple_subscripts(*, period: int, health: int, probs_array: FloatND) -> FloatND:
    x = probs_array[period]
    return probs_array[period, health] + x


def test_multiple_subscripts_raises() -> None:
    """Multiple subscripts of the same array raise ValueError."""
    with pytest.raises(ValueError, match="multiple"):
        _get_func_indexing_params(
            func=_multiple_subscripts, array_param_name="probs_array"
        )


@dataclass(frozen=True, kw_only=True)
class _CallableMulti:
    """A callable object whose `__call__` indexes an array parameter."""

    def __call__(self, *, period: int, health: int, probs_array: FloatND) -> FloatND:
        return probs_array[period, health]


@dataclass(frozen=True, kw_only=True)
class _CallableScalar:
    """A callable object that never subscripts its array parameter."""

    def __call__(self, *, period: int, probs_array: FloatND) -> FloatND:
        return probs_array * period


def test_callable_object_indexing_params_match_the_equivalent_function() -> None:
    """A callable object is inspected through its `__call__`."""
    assert _get_func_indexing_params(
        func=_CallableMulti(), array_param_name="probs_array"
    ) == ("period", "health")


def test_callable_object_without_a_subscript_returns_empty() -> None:
    """A callable object that does not index its array parameter is scalar."""
    assert (
        _get_func_indexing_params(
            func=_CallableScalar(), array_param_name="probs_array"
        )
        == ()
    )


def test_uninspectable_callable_object_names_its_class() -> None:
    """The error for an uninspectable callable object names the class, not a lambda."""
    namespace: dict[str, object] = {}  # noqa: PAN001 - exec inserts a builtins dictionary beside the dynamic class
    exec(  # noqa: S102
        "class _Dynamic:\n"
        "    def __call__(self, health, probs_array):\n"
        "        return probs_array[health]\n",
        namespace,
    )
    dynamic_class = namespace["_Dynamic"]
    assert isinstance(dynamic_class, type)
    with pytest.raises(TypeError, match="_Dynamic"):
        _get_func_indexing_params(func=dynamic_class(), array_param_name="probs_array")


def test_get_func_indexing_params_reads_through_a_dated_law() -> None:
    """A law lowered from an age schedule is indexed like the law it wraps."""
    masked = _period_masked(
        cell=_good_three,
        periods=(0, 1),
        names=("period", "work", "partner", "probs_array"),
    )
    assert _get_func_indexing_params(func=masked, array_param_name="probs_array") == (
        "period",
        "work",
        "partner",
    )


def test_get_func_indexing_params_reads_through_a_dated_markov_law() -> None:
    """A dated law wrapped as a `StochasticTransition` is indexed like its source."""
    masked = _period_masked(
        cell=_good_three,
        periods=(0, 1),
        names=("period", "work", "partner", "probs_array"),
    )
    assert _get_func_indexing_params(
        func=_SupportedStochasticTransition(func=masked, targets=("a",)),
        array_param_name="probs_array",
    ) == ("period", "work", "partner")
