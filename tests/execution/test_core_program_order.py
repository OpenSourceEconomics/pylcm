"""A kernel names the order of its programs; its mapping's written order means nothing.

The programs of one kernel are planned and dispatched in topological order, and
programs that do not depend on each other keep the order the kernel declares
through `core_program_order()`. A kernel with one program may omit it.
"""

from collections.abc import Mapping

import jax.numpy as jnp
import pytest

from _lcm.execution.core_program import (
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    core_program_graph,
    core_program_order,
)
from _lcm.execution.internal_outputs import topological_program_order
from _lcm.execution.output_layout import VALUE
from _lcm.typing import PytreeValue


def _identity(*, value: PytreeValue) -> PytreeValue:
    return value


def _arguments(_context: CoreBuildContext) -> frozendict[str, PytreeValue]:
    return frozendict({"value": jnp.asarray(1.0)})


def _program(name: str) -> CoreProgram:
    return CoreProgram(
        name=name,
        function=_identity,
        argument_builder=_arguments,
        requirements=CoreExecutionRequirements(),
        output_roles=VALUE,
        disposition=CoreExecutionDisposition.DENSE,
        disposition_reason="test_dense_route",
    )


class _OrderedKernel:
    def __init__(
        self, *, programs: Mapping[str, CoreProgram], order: tuple[str, ...]
    ) -> None:
        self.programs = programs
        self.order = order

    def core_programs(self) -> Mapping[str, CoreProgram]:
        return self.programs

    def core_program_order(self) -> tuple[str, ...]:
        return self.order


class _UnorderedKernel:
    def __init__(self, *, programs: Mapping[str, CoreProgram]) -> None:
        self.programs = programs

    def core_programs(self) -> Mapping[str, CoreProgram]:
        return self.programs


def test_independent_programs_are_planned_in_the_declared_order() -> None:
    """A mapping written back to front is planned in the order the kernel names."""
    kernel = _OrderedKernel(
        programs=frozendict({"second": _program("second"), "first": _program("first")}),
        order=("first", "second"),
    )
    graph = core_program_graph(kernel=kernel)
    order = core_program_order(kernel=kernel)

    assert order == ("first", "second")
    assert topological_program_order(graph=graph, order=order) == order


def test_a_kernel_with_one_program_need_not_name_the_order() -> None:
    kernel = _UnorderedKernel(programs=frozendict({"main": _program("main")}))
    assert core_program_order(kernel=kernel) == ("main",)


def test_a_kernel_with_several_programs_must_name_the_order() -> None:
    kernel = _UnorderedKernel(
        programs=frozendict({"b": _program("b"), "a": _program("a")})
    )
    with pytest.raises(ValueError, match="core_program_order"):
        core_program_graph(kernel=kernel)


@pytest.mark.parametrize(
    ("order", "message"),
    [
        (("a",), "misses"),
        (("a", "b", "c"), "unknown"),
        (("a", "b", "a"), "more than once"),
    ],
)
def test_the_declared_order_names_each_program_once(
    *, order: tuple[str, ...], message: str
) -> None:
    kernel = _OrderedKernel(
        programs=frozendict({"b": _program("b"), "a": _program("a")}), order=order
    )
    with pytest.raises(ValueError, match=message):
        core_program_graph(kernel=kernel)
