"""Typed outputs one program of a graph hands to another at dispatch.

A producer declares the subtrees of its raw output that other programs of the
same graph may consume; a consumer names one of them per argument. The engine
lowers the consumer against the producer's abstract output, so the consumer sees
the exact shapes, dtypes and weak typing it will receive instead of a stand-in.
"""

import dataclasses
import functools
from collections.abc import Callable
from typing import cast

import jax

from _lcm.execution.core_program import (
    CoreProgram,
    InternalOutputSpec,
    MaterializedCoreProgram,
    ResolvedCoreProgram,
    _topological_program_order,
)
from _lcm.typing import PytreeValue, ShapeDtypePytree
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import ReferenceName
lazy from _lcm.solution.feasibility import BoundedResult

# Shape, dtype name and weak typing of one array leaf: what a consumer traces against.
type _LeafSignature = tuple[tuple[int, ...], str, bool]

# Pytree structure and ordered leaf metadata, independent of container equality.
type _SignatureTree = tuple[jax.tree_util.PyTreeDef, tuple[_LeafSignature, ...]]


# The ordering lives beside the graph validation that needs it, and `core_program`
# cannot import this module, so the public name is a delegate rather than a copy.
def topological_program_order(
    *, graph: frozendict[str, CoreProgram], order: tuple[str, ...]
) -> tuple[str, ...]:
    """Return graph keys so every producer precedes its consumers.

    `order`, the kernel's declared order of exactly the graph's programs, breaks
    ties, so a graph without internal edges keeps that order. A graph whose
    internal inputs cannot be ordered is refused.
    """
    return _topological_program_order(graph=graph, order=order)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedProducer:
    """One program's complete invocation and the abstract output it yields.

    A program is lowered from three parts: the dynamic argument tree its builder
    returned once input transfers were applied, the templates of the internal
    inputs it reads itself, and the planner-owned width bindings. A record traces
    those three together, once, so the tree its consumers read is the tree it
    will produce.
    """

    name: str
    """Graph key of the program this record describes."""

    function: Callable[..., PytreeValue]
    """The exact callable the engine lowers for this program."""

    internal_input_templates: frozendict[ReferenceName, ShapeDtypePytree]
    """Abstract subtrees the program reads from its own producers."""

    static_kwargs: frozendict[str, int]
    """Planner-owned width bindings, passed to JAX as static keyword arguments."""

    internal_outputs: tuple[InternalOutputSpec, ...]
    """Outputs another program of the same graph may name as an input."""

    abstract_output: ShapeDtypePytree
    """The complete invocation's `jax.eval_shape`, traced once."""

    def __post_init__(self) -> None:
        """Snapshot the caller-owned output declarations."""
        object.__setattr__(self, "internal_outputs", tuple(self.internal_outputs))


def resolve_producer(
    *,
    program: ResolvedCoreProgram,
    templates: frozendict[ReferenceName, ShapeDtypePytree],
) -> ResolvedProducer:
    """Trace one resolved program's complete invocation and keep its output.

    The widths are bound before tracing rather than handed over as arguments:
    `jax.eval_shape` abstracts every argument it receives, and a width that
    reaches the body as a tracer cannot size a reshape. That is the binding the
    eager dispatch path makes, so the traced body is the lowered body.
    """
    invocation = (
        functools.partial(program.function, **program.static_kwargs)
        if program.static_kwargs
        else program.function
    )
    return ResolvedProducer(
        name=program.name,
        function=program.function,
        internal_input_templates=frozendict(templates),
        static_kwargs=frozendict(program.static_kwargs),
        internal_outputs=program.internal_outputs,
        abstract_output=jax.eval_shape(invocation, **program.arguments, **templates),
    )


def internal_input_templates(
    *,
    program: MaterializedCoreProgram,
    producers: frozendict[str, ResolvedProducer],
) -> frozendict[ReferenceName, ShapeDtypePytree]:
    """Return abstract templates for one program's internal inputs.

    Each template is the subtree of the producer's abstract output that the
    producer's `InternalOutputSpec` selects, so its leaves are
    `jax.ShapeDtypeStruct`. The planner passes the top-ranked producer.
    Each subsequently bound candidate must publish the same subtree per label,
    as checked by `assert_width_invariant_internal_outputs`.
    The producer is not traced here: its abstract output was traced once, when
    its own invocation became complete. An argument the program builds itself may
    not also be declared as an internal input: the two would silently disagree at
    dispatch.
    """
    inputs = program.requirements.internal_inputs
    names = in_message_order(inputs)
    built = tuple(name for name in names if name in program.arguments)
    if built:
        msg = (
            f"Core program {program.name!r} builds arguments {built!r} that its "
            "internal inputs also declare."
        )
        raise ValueError(msg)
    templates: dict[ReferenceName, ShapeDtypePytree] = {}
    for name in names:
        ref = inputs[name]
        producer = producers[ref.producer]
        spec = _declared_output(
            producer=producer, label=ref.label, consumer=program.name
        )
        templates[name] = _select_path(
            tree=producer.abstract_output,
            path=spec.path,
            producer_name=ref.producer,
            label=ref.label,
        )
    return frozendict(templates)


def assert_internal_inputs(
    *,
    arguments: frozendict[ReferenceName, PytreeValue],
    templates: frozendict[ReferenceName, ShapeDtypePytree],
    label: str,
) -> None:
    """Fail when a handed-over internal input departs from its declared template."""
    errors = []
    for name in in_message_order(templates):
        if name not in arguments:
            errors.append(
                f"Core program {label!r} was dispatched without internal input "
                f"{name!r}."
            )
            continue
        expected = _tree_signature(tree=templates[name])
        actual = _tree_signature(tree=arguments[name])
        if expected != actual:
            errors.append(
                f"Core program {label!r} received internal input {name!r} with "
                f"{actual!r}; its producer declares {expected!r}. Each leaf reads "
                "as its shape, dtype and weak typing."
            )
    if errors:
        raise ValueError(format_messages(tuple(errors)))


def assert_width_invariant_internal_outputs(
    *, candidates: tuple[ResolvedProducer, ...]
) -> None:
    """Fail when one producer publishes different subtrees at different widths.

    A consumer is lowered against one of its producer's subtrees while the
    producer's own width is selected after its candidates are compiled and
    measured. The two decisions are independent only where the published
    subtrees do not depend on the width, which a program that streams its work
    and reduces it satisfies and one that returns its blocks does not. The second
    is refused here rather than lowered against a subtree the selection may
    invalidate.
    """
    if not candidates:
        msg = "A consumed producer must have at least one width candidate."
        raise ExecutionPlanningError(msg)
    reference = candidates[0]
    for spec in reference.internal_outputs:
        expected = _published_signature(record=reference, spec=spec)
        for record in candidates:
            actual = _published_signature(record=record, spec=spec)
            if actual == expected:
                continue
            msg = (
                f"Core program {reference.name!r} publishes internal output "
                f"{spec.label!r} as {expected!r} at widths "
                f"{dict(reference.static_kwargs)!r} and as {actual!r} at widths "
                f"{dict(record.static_kwargs)!r}, each leaf reading as its shape, "
                "dtype and weak typing. A published output may not depend on the "
                "width the planner selects."
            )
            raise ExecutionPlanningError(msg)


def consumed_producer_names(*, graph: frozendict[str, CoreProgram]) -> frozenset[str]:
    """Return the programs of one graph whose internal outputs it consumes."""
    return frozenset(
        ref.producer
        for program in graph.values()
        for ref in program.requirements.internal_inputs.values()
    )


def _declared_output(
    *, producer: ResolvedProducer, label: str, consumer: str
) -> InternalOutputSpec:
    """Return the producer's output declaration that one reference names."""
    for spec in producer.internal_outputs:
        if spec.label == label:
            return spec
    msg = (
        f"Core program {consumer!r} reads internal output {label!r} of producer "
        f"{producer.name!r}, which declares "
        f"{tuple(spec.label for spec in producer.internal_outputs)!r}."
    )
    raise ValueError(msg)


def _published_signature(
    *, record: ResolvedProducer, spec: InternalOutputSpec
) -> _SignatureTree:
    """Return the tracing-relevant array metadata tree a label publishes."""
    return _tree_signature(
        tree=_select_path(
            tree=record.abstract_output,
            path=spec.path,
            producer_name=record.name,
            label=spec.label,
        ),
    )


def _tree_signature(*, tree: PytreeValue | ShapeDtypePytree) -> _SignatureTree:
    """Return exact pytree structure and tracing metadata without rebuilding records."""
    leaves, structure = jax.tree.flatten(tree)
    return structure, tuple(_leaf_signature(leaf) for leaf in leaves)


def _leaf_signature(leaf: PytreeValue | ShapeDtypePytree) -> _LeafSignature:
    """Return shape, dtype and weak typing, which govern consumer tracing.

    Weak typing is not decoration: a weakly typed leaf takes the other operand's
    dtype in the arithmetic a consumer traces against it, while a strongly typed
    one forces its own. A leaf that carries no weak typing of its own — a NumPy
    array, say — promotes as a strongly typed one does.
    """
    shape = getattr(leaf, "shape", None)
    dtype = getattr(leaf, "dtype", None)
    if shape is None or dtype is None:
        msg = (
            "An internal input leaf must be an array carrying a shape and a dtype; "
            f"got {leaf!r}."
        )
        raise ValueError(msg)
    return (tuple(shape), str(dtype), bool(getattr(leaf, "weak_type", False)))


def _select_path(
    *,
    tree: ShapeDtypePytree,
    path: tuple[int | str, ...],
    producer_name: str,
    label: str,
) -> ShapeDtypePytree:
    """Index one abstract output tree down to the published subtree."""
    node = tree
    for step in path:
        try:
            if type(node) is BoundedResult and step == "output":
                node = cast("ShapeDtypePytree", node.output)
            else:
                node = node[step]  # ty: ignore[not-subscriptable, invalid-argument-type]
        except (IndexError, KeyError, TypeError) as error:
            msg = (
                f"Internal output {label!r} of core program {producer_name!r} declares "
                f"path {path!r}, which its abstract output does not reach: step "
                f"{step!r} is not in {node!r}."
            )
            raise ValueError(msg) from error
    return node
