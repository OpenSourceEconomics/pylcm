"""Publish the named outputs of composed DAGs as immutable tables."""

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from dags import concatenate_functions

from _lcm.typing import PytreeValue
from lcm.typing import FunctionName


@dataclass(frozen=True, eq=False)
class _FrozenOutputs[T]:
    """Keep the generated DAG signature available to outer DAGs and JAX."""

    function: Callable[..., dict[str, T]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "__signature__", inspect.signature(self.function))
        object.__setattr__(
            self, "__annotations__", inspect.get_annotations(self.function)
        )

    def __call__(self, *args: PytreeValue, **kwargs: PytreeValue) -> frozendict[str, T]:
        return frozendict(self.function(*args, **kwargs))


def concatenate_frozen_functions[F: Callable[..., PytreeValue], T](
    *,
    functions: dict[str, F] | frozendict[str, F],
    targets: Sequence[FunctionName],
    enforce_signature: bool = True,
    set_annotations: bool = False,
) -> Callable[..., frozendict[str, T]]:
    """Compile a multi-target DAG and freeze each result before returning it.

    The chosen targets determine the result type. Intermediate functions in the
    same pool can return other types, so callers specify the result at the use site.
    """
    return _FrozenOutputs(
        concatenate_functions(
            functions=functions,
            targets=targets,
            return_type="dict",
            enforce_signature=enforce_signature,
            set_annotations=set_annotations,
        )
    )
