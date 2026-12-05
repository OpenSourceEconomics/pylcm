"""Literal scalar call oracle for captured-source dependencies."""

from collections.abc import Callable
import inspect


class WrappedUnary:
    """Same effective/raw-signature distinction as an array-library wrapper."""

    __signature__ = inspect.Signature(
        [inspect.Parameter("x", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    )

    def __call__(self, *args: float, **kwargs: float) -> float:
        value = args[0] if args else kwargs["x"]
        return value * value + 1


def literal_transitive(history: float, *, shift: float = 0, scale: float = 1) -> float:
    derived = shift + scale * history
    return WrappedUnary()(derived)


def varies_in_history(
    function: Callable[[float], float],
    values: tuple[float, ...] = (-3, -1, 0, 2, 5),
) -> bool:
    outputs = [function(value) for value in values]
    return any(value != outputs[0] for value in outputs[1:])
