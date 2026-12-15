import inspect
import re
from functools import partial

import jax.numpy as jnp
import numpy as np
import pytest
from jax import vmap
from numpy.testing import assert_array_almost_equal as aaae

from _lcm.utils.functools import (
    ComposedProjection,
    _split_bound_arguments,
    all_as_kwargs,
    allow_args,
    allow_only_kwargs,
    convert_kwargs_to_args,
    get_union_of_args,
)
from lcm.typing import FloatND, IntND


def test_positional_forwarding_follows_the_signature() -> None:
    signature = inspect.Signature(
        [
            inspect.Parameter("z", inspect.Parameter.POSITIONAL_ONLY),
            inspect.Parameter("a", inspect.Parameter.POSITIONAL_ONLY),
            inspect.Parameter(
                "optional", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=0
            ),
        ]
    )
    bound = inspect.BoundArguments(signature, {"a": 2, "z": 7})
    args, kwargs = _split_bound_arguments(
        bound=bound,
        n_positional=2,
        original_signature=signature,
        adapted_signature=signature,
    )
    assert args == (7, 2)
    assert not kwargs


def test_get_union_of_args() -> None:
    def f(*, a: int, b: int) -> None:
        pass

    def g(*, b: int, c: int) -> None:
        pass

    got = get_union_of_args(f, g)
    assert got == {"a", "b", "c"}


def test_get_union_of_args_no_args() -> None:
    def f() -> None:
        pass

    got = get_union_of_args(f)
    assert got == set()


def test_get_union_of_args_returns_a_frozen_set() -> None:
    """The union of argument names is an immutable set."""

    def f(*, a: int, b: int) -> None:
        pass

    assert isinstance(get_union_of_args(f), frozenset)


def test_all_as_kwargs() -> None:
    got = all_as_kwargs(
        args=(1, 2),
        kwargs=frozendict({"c": 3}),
        arg_names=(
            "a",
            "b",
            "c",
        ),
    )
    assert got == {"a": 1, "b": 2, "c": 3}


def test_all_as_kwargs_empty_args() -> None:
    got = all_as_kwargs(
        args=(),
        kwargs=frozendict({"a": 1, "b": 2, "c": 3}),
        arg_names=(
            "a",
            "b",
            "c",
        ),
    )
    assert got == {"a": 1, "b": 2, "c": 3}


def test_all_as_kwargs_empty_kwargs() -> None:
    got = all_as_kwargs(
        args=(1, 2, 3),
        kwargs=frozendict({}),
        arg_names=(
            "a",
            "b",
            "c",
        ),
    )
    assert got == {"a": 1, "b": 2, "c": 3}


def test_all_as_kwargs_returns_a_read_only_mapping() -> None:
    """The keyword view of the arguments cannot be mutated."""
    got = all_as_kwargs(
        args=(1,),
        kwargs=frozendict({"b": 2}),
        arg_names=(
            "a",
            "b",
        ),
    )
    assert isinstance(got, frozendict)


def test_convert_kwargs_to_args() -> None:
    kwargs = frozendict({"a": 1, "b": 2, "c": 3})
    parameters = ("c", "a", "b")
    exp = (3, 1, 2)
    got = convert_kwargs_to_args(kwargs=kwargs, arg_names=parameters)
    assert got == exp


def test_allow_only_kwargs() -> None:
    # keyword-only-exempt: library-callback=_lcm.utils.functools.allow_only_kwargs
    def f(a: int, /, b: int) -> int:
        # a is positional-only
        return a + b

    with pytest.raises(TypeError):
        f(a=1, b=2)  # ty: ignore[positional-only-parameter-as-kwarg]

    assert allow_only_kwargs(func=f)(a=1, b=2) == 3


def test_allow_only_kwargs_with_keyword_only_args() -> None:
    # keyword-only-exempt: library-callback=_lcm.utils.functools.allow_only_kwargs
    def f(a: int, /, *, b: int) -> int:
        return a + b

    with pytest.raises(TypeError):
        f(a=1, b=2)  # ty: ignore[positional-only-parameter-as-kwarg]

    assert allow_only_kwargs(func=f)(a=1, b=2) == 3


def test_allow_only_kwargs_too_many_args() -> None:
    # keyword-only-exempt: library-callback=_lcm.utils.functools.allow_only_kwargs
    def f(a: int, /, b: int) -> int:
        return a + b

    too_many_match = re.escape("Expected arguments: ['a', 'b'], got extra: {'c'}")
    with pytest.raises(ValueError, match=too_many_match):
        allow_only_kwargs(func=f)(a=1, b=2, c=3)


def test_allow_only_kwargs_too_few_args() -> None:
    # keyword-only-exempt: library-callback=_lcm.utils.functools.allow_only_kwargs
    def f(a: int, /, b: int) -> int:
        return a + b

    too_few_match = re.escape("Expected arguments: ['a', 'b'], missing: {'b'}")
    with pytest.raises(ValueError, match=too_few_match):
        allow_only_kwargs(func=f)(a=1)


def test_allow_only_kwargs_signature_change() -> None:
    # keyword-only-exempt: library-callback=_lcm.utils.functools.allow_only_kwargs
    def f(a: int, /, b: int, *, c: int) -> None:
        pass

    decorated = allow_only_kwargs(func=f)
    parameters = inspect.signature(decorated).parameters

    assert parameters["a"].kind == inspect.Parameter.KEYWORD_ONLY
    assert parameters["b"].kind == inspect.Parameter.KEYWORD_ONLY
    assert parameters["c"].kind == inspect.Parameter.KEYWORD_ONLY


def test_allow_args() -> None:
    # keyword-only-exempt: library-callback=_lcm.utils.functools.allow_args
    def f(a: int, *, b: int) -> int:
        # b is keyword-only
        return a + b

    with pytest.raises(TypeError):
        f(1, 2)  # ty: ignore[missing-argument,too-many-positional-arguments]

    assert allow_args(f)(1, 2) == 3
    assert allow_args(f)(1, b=2) == 3
    assert allow_args(f)(b=2, a=1) == 3


@pytest.mark.parametrize("error_type", [TypeError, ValueError])
def test_allow_args_returns_callable_when_signature_is_unavailable(
    *, error_type: type[Exception]
) -> None:
    class UninspectableCallable:
        @property
        def __signature__(self) -> inspect.Signature:
            raise error_type("signature unavailable")

        def __call__(self, value: int) -> int:
            return value + 1

    func = UninspectableCallable()

    assert allow_args(func) is func


def test_allow_args_honors_defaulted_keyword_only_parameter() -> None:
    def active(*, age: int, final_age: int = 75) -> bool:
        return age < final_age

    adapted = allow_args(partial(active, final_age=65))

    assert adapted(20)
    assert not adapted(70)
    with pytest.raises(ValueError, match=r"Not all arguments provided\."):
        adapted()
    with pytest.raises(ValueError, match=r"Too many arguments provided\."):
        adapted(20, 65, 80)


def test_allow_args_different_kwargs_order() -> None:
    # keyword-only-exempt: library-callback=_lcm.utils.functools.allow_args
    def f(a: int, b: int, c: int, *, d: int) -> int:
        return a + b + c + d

    with pytest.raises(TypeError):
        f(1, 2, 3, 4)  # ty: ignore[missing-argument,too-many-positional-arguments]

    assert allow_args(f)(1, 2, 3, 4) == 10
    assert allow_args(f)(1, 2, d=4, c=3) == 10


def test_allow_args_too_many_args() -> None:
    # keyword-only-exempt: library-callback=_lcm.utils.functools.allow_args
    def f(a: int, *, b: int) -> int:
        return a + b

    with pytest.raises(ValueError, match=r"Too many arguments provided."):
        allow_args(f)(1, 2, b=3)


def test_allow_args_too_few_args() -> None:
    # keyword-only-exempt: library-callback=_lcm.utils.functools.allow_args
    def f(a: int, *, b: int) -> int:
        return a + b

    with pytest.raises(ValueError, match=r"Not all arguments provided."):
        allow_args(f)(1)


def test_allow_args_with_vmap() -> None:
    # keyword-only-exempt: library-callback=jax.vmap
    def f(a: IntND, *, b: IntND) -> IntND:
        # b is keyword-only
        return a + b

    f_vmapped = vmap(f, in_axes=(0, 0))
    f_allow_args_vmapped = vmap(allow_args(f), in_axes=(0, 0))

    a = jnp.arange(2)
    b = jnp.arange(2)

    with pytest.raises(TypeError):
        # TypeError since b is keyword-only
        f_vmapped(a, b)  # ty: ignore[missing-argument, too-many-positional-arguments]

    with pytest.raises(ValueError, match="vmap in_axes must be an int"):
        # ValueError since vmap doesn't support keyword arguments
        f_vmapped(a, b=b)

    aaae(f_allow_args_vmapped(a, b), jnp.array([0, 2]))


def test_allow_args_signature_change() -> None:
    # keyword-only-exempt: library-callback=_lcm.utils.functools.allow_args
    def f(a: int, /, b: int, *, c: int) -> None:
        pass

    decorated = allow_args(f)
    parameters = inspect.signature(decorated).parameters

    assert parameters["a"].kind == inspect.Parameter.POSITIONAL_ONLY
    assert parameters["b"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parameters["c"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD


def _double_wealth(*, wealth: FloatND, shock: FloatND) -> FloatND:
    return 2 * wealth + shock


def _wealth_from_state(*, state: FloatND) -> FloatND:
    return state


def _projection() -> ComposedProjection:
    return ComposedProjection(
        projection=frozendict({"wealth": _wealth_from_state}),
        function=_double_wealth,
        source="producer",
        context_argument="physical_contexts",
    )


def test_composed_projection_reads_its_source_physical_frame() -> None:
    result = _projection()(
        state=jnp.asarray(1.0),
        physical_contexts=frozendict(
            {"producer": frozendict({"shock": jnp.asarray(0.5)})}
        ),
    )
    np.testing.assert_array_equal(np.asarray(result), 2.5)


def test_composed_projection_refuses_contexts_that_are_not_frozen_frames() -> None:
    with pytest.raises(TypeError, match="must map each producing query"):
        _projection()(
            state=jnp.asarray(1.0),
            # A frame must be a frozendict of operands; a tuple of them is not.
            physical_contexts=frozendict({"producer": (jnp.asarray(0.5),)}),
        )
