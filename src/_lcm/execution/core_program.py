"""Solver-declared core programs for engine-owned lowering.

Solvers declare a core's dynamic arguments, output roles, and static execution
requirements. The engine validates the declaration and binds planner-owned choices
before lowering. Every kernel publishes its own graph: the engine plans a program
or runs it deliberately dense, and refuses a kernel that publishes no graph.
"""

import functools
import inspect
import math
import weakref
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Literal, Protocol, cast, runtime_checkable

import jax
from beartype.vale import Is

from _lcm.continuation import ContinuationPayload
from _lcm.execution.reductions import ReductionDeclaration
from _lcm.execution.value_transfer import (
    ResolvedValueTransfer,
    StoredValueTemplate,
    ValueArtifactAddress,
    ValueConsumerAddress,
    ValueInputChannel,
    ValueViewDescriptor,
    apply_value_transfer_plan,
)
from _lcm.time import TimeAxis
from _lcm.typing import (
    ActionName,
    ArgumentTree,
    CheckedFrozenDict,
    FlatEdgeParams,
    FlatRegimeParams,
    ParamsLeaf,
    PytreeValue,
    QualifiedName,
    ShapeDtypePytree,
    StateName,
    UncheckedArtifact,
    ValueTemplate,
)
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import ExecutionPlanningError
from lcm.solver_api import ArtifactKey
from lcm.typing import ReferenceName, RegimeName
lazy from _lcm.execution.output_layout import OutputRole, StateAxesLeading

_CORE_PROGRAM_VERSION = 8
_INT32_MAX = 2_147_483_647

if TYPE_CHECKING:
    from _lcm.engine import StateActionSpace
    from _lcm.execution.output_layout import OutputRoleTree
    from _lcm.solution.contract import PeriodKernel

    type _RetainedArtifactKeys = tuple[ArtifactKey, ...]
    type _RetainedArtifactPayloadTypes = frozendict[
        ArtifactKey, type[UncheckedArtifact]
    ]
else:
    lazy from _lcm import engine

    # Runtime construction deliberately reaches CoreProgram's exact, deterministic
    # validation instead of a decorator-generated annotation error.
    type _RetainedArtifactKeys = object  # noqa: PAN001 - runtime fallback, explained in the comment above
    type _RetainedArtifactPayloadTypes = object  # noqa: PAN001 - runtime fallback, explained in the comment above
    # The output layout module imports this one; as there, the claw checks no
    # role tree.
    type OutputRoleTree = object  # noqa: PAN001 - runtime fallback, explained in the comment above
    # The solver contract reaches this module through the engine at import time,
    # so a kernel is checked as the graph publisher the body requires.
    type PeriodKernel = CoreProgramGraphAware
    # The engine imports the program types, so resolve its class at call time.
    type StateActionSpace = Annotated[
        object, Is[lambda space: isinstance(space, engine.StateActionSpace)]
    ]


@dataclass(frozen=True, kw_only=True)
class ValueRead:
    """One exact stored-value read declared by a solver core.

    The target preserves artifact identity for liveness; the source preserves the
    complete dynamic-argument locator. Transfer specialization deliberately lives on
    the resolved adapter so absolute periods do not fragment executable reuse.
    """

    target: ValueArtifactAddress
    """Stored artifact this core reads, by its logical address."""

    source: ValueConsumerAddress
    """Exact core-input leaf the stored artifact enters through."""

    view: ValueViewDescriptor | None = None
    """Representation the core reads the target in; `None` reads it whole.

    The resolved transfer must carry the identical view: a read is never
    narrowed to a block, or widened to the whole value, by its plan.
    """

    requires_full_replica: bool = False
    """Each device must receive the complete requested value or selected block."""

    def __post_init__(self) -> None:
        """Require the shared, already-validated logical address types."""
        if not isinstance(self.target, ValueArtifactAddress):
            msg = "A value read's target must be a ValueArtifactAddress."
            raise TypeError(msg)
        if not isinstance(self.source, ValueConsumerAddress):
            msg = "A value read's source must be a ValueConsumerAddress."
            raise TypeError(msg)
        if self.view is not None:
            if not isinstance(self.view, ValueViewDescriptor):
                msg = "A value read's view must be a ValueViewDescriptor."
                raise TypeError(msg)
            if self.view.artifact != self.target:
                msg = (
                    f"A read of {self.target!r} cannot declare a view that addresses "
                    f"{self.view.artifact!r}."
                )
                raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class InvariantBinding:
    """The one code of an invariant state a block program evaluates.

    A regime solving a blocked state one code at a time declares one program
    per code. Each is bound here to its position on the state's grid and the
    canonical code held there, so a block holding code 2 is bound to code 2.
    The engine evaluates the program on the state's grid narrowed to that
    position and reads every continuation carrying the state through that
    code's block. Programs of one `family` differ only by their binding and
    share one executable.
    """

    state_name: StateName
    """Name of the blocked state."""

    start: int
    """Position of the bound code along the state's grid."""

    code: int
    """Canonical code at that position."""

    family: str
    """Name shared by the programs that differ only by their binding."""

    def __post_init__(self) -> None:
        """Require a named state, a non-negative position and exact integers."""
        if type(self.state_name) is not str or not self.state_name:
            msg = "An invariant binding must name its state."
            raise TypeError(msg)
        if type(self.family) is not str or not self.family:
            msg = "An invariant binding must name its program family."
            raise TypeError(msg)
        if type(self.start) is not int or type(self.code) is not int:
            msg = "An invariant binding's position and code must be exact ints."
            raise TypeError(msg)
        if self.start < 0:
            msg = f"An invariant binding's position must be non-negative: {self.start}."
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class ReducedAxis:
    """One Cartesian-product axis the planner may stream and fold with `reduction`."""

    name: str
    """Planner-visible axis name; `ExecutionConfig.axis_widths` keys match it."""

    coordinate_names: tuple[ActionName, ...]
    """Names of the grids whose product the axis enumerates."""

    coordinate_extents: tuple[int, ...]
    """Extent of each coordinate grid, in the same order."""

    canonical_order: Literal["c"]
    """Order the flat product identity counts the coordinates in."""

    reduction: ReductionDeclaration
    """Contract the fold behind this axis satisfies, by key and exactness."""

    width_keyword: str
    """Keyword the core function accepts for the compiled block width."""

    minimum_width: int = 1
    """Narrowest block the planner may propose for this axis."""

    alignment: int = 1
    """Multiple a proposed block width below the extent is rounded down to."""

    def __post_init__(self) -> None:
        """Snapshot caller-owned sequences and require a non-empty name."""
        _fail_if_axis_name_invalid(name=self.name)
        object.__setattr__(self, "coordinate_names", tuple(self.coordinate_names))
        object.__setattr__(self, "coordinate_extents", tuple(self.coordinate_extents))
        _fail_if_width_policy_invalid(
            name=self.name,
            extent=self.extent,
            minimum_width=self.minimum_width,
            alignment=self.alignment,
        )

    @property
    def extent(self) -> int:
        """Return the total number of cells in the canonical product."""
        return math.prod(self.coordinate_extents)


@dataclass(frozen=True, kw_only=True)
class TiledOutputAxis:
    """One output axis the planner may tile; tiles are concatenated, never folded."""

    name: str
    """Planner-visible axis name; `ExecutionConfig.axis_widths` keys match it."""

    state_names: tuple[StateName, ...]
    """Names of the output states the tiles of this axis run over."""

    extent: int
    """Number of cells along the axis."""

    width_keyword: str
    """Keyword the core function accepts for the compiled tile width."""

    minimum_width: int = 1
    """Narrowest tile the planner may propose for this axis."""

    alignment: int = 1
    """Multiple a proposed tile width below the extent is rounded down to."""

    preferred_alignment: int = 1
    """Multiple the core runs a faster program at; every other width stays legal.

    A width the planner proposes at or above it is rounded down onto its
    multiples, and a narrower one is kept as it is. A pinned width is never
    rounded, and neither is a width under a ceiling that is not itself such a
    multiple. Requires the default `minimum_width` and `alignment`.
    """

    halve_on_materialised_gather: bool = False
    """Whether the planner halves this axis while a compiled reduce fusion reads a
    gather table another fusion wrote to memory."""

    def __post_init__(self) -> None:
        """Require a non-empty name and a positive extent."""
        _fail_if_axis_name_invalid(name=self.name)
        object.__setattr__(self, "state_names", tuple(self.state_names))
        if type(self.extent) is not int or self.extent <= 0:
            msg = f"TiledOutputAxis {self.name!r} extent must be a positive int."
            raise ValueError(msg)
        _fail_if_width_policy_invalid(
            name=self.name,
            extent=self.extent,
            minimum_width=self.minimum_width,
            alignment=self.alignment,
        )
        if type(self.preferred_alignment) is not int or self.preferred_alignment < 1:
            msg = (
                f"TiledOutputAxis {self.name!r} preferred_alignment must be a "
                f"positive int, got {self.preferred_alignment!r}."
            )
            raise ExecutionPlanningError(msg)
        if self.preferred_alignment > 1 and (self.minimum_width, self.alignment) != (
            1,
            1,
        ):
            msg = (
                f"TiledOutputAxis {self.name!r} declares preferred_alignment "
                f"{self.preferred_alignment} beside minimum_width "
                f"{self.minimum_width} and alignment {self.alignment}; a preferred "
                "alignment needs both at their default of 1."
            )
            raise ExecutionPlanningError(msg)


@dataclass(frozen=True, kw_only=True)
class InternalOutputSpec:
    """One output a program publishes to other programs of the same graph."""

    label: str
    """Name other programs of the same graph use to request this output."""

    path: tuple[int | str, ...]
    """Pytree path into the producer's raw output selecting the published subtree."""

    def __post_init__(self) -> None:
        """Snapshot the caller-owned path and require an exact label spelling."""
        if type(self.label) is not str or not self.label:
            msg = "An InternalOutputSpec label must be a non-empty string."
            raise TypeError(msg)
        path = tuple(self.path)
        if any(isinstance(step, bool) or type(step) not in (int, str) for step in path):
            msg = (
                f"InternalOutputSpec {self.label!r} path must contain only integer "
                "and string pytree steps."
            )
            raise TypeError(msg)
        object.__setattr__(self, "path", path)


@dataclass(frozen=True, kw_only=True)
class InternalInputRef:
    """One argument a program takes from another program of the same graph."""

    producer: str
    """Graph key of the program whose output is consumed."""

    label: str
    """`InternalOutputSpec.label` declared by that producer."""

    def __post_init__(self) -> None:
        """Require an exact producer key and label spelling."""
        if type(self.producer) is not str or not self.producer:
            msg = "An InternalInputRef producer must be a non-empty string."
            raise TypeError(msg)
        if type(self.label) is not str or not self.label:
            msg = "An InternalInputRef label must be a non-empty string."
            raise TypeError(msg)


@dataclass(frozen=True, kw_only=True)
class InternalDispatch:
    """One native producer invocation and the exact generations its reader takes."""

    name: str
    generation: int
    inputs: frozendict[str, tuple[str, int]] = frozendict({})

    def __post_init__(self) -> None:
        if not self.name or type(self.generation) is not int or self.generation < 0:
            raise ValueError(
                "An internal dispatch needs a name and nonnegative generation."
            )
        inputs = {key: tuple(value) for key, value in self.inputs.items()}
        for key, (producer, generation) in inputs.items():
            if not key or not producer or type(generation) is not int or generation < 0:
                raise ValueError(
                    "An internal reader needs an exact producer generation."
                )
        object.__setattr__(self, "inputs", frozendict(inputs))

    @property
    def identity(self) -> tuple[str, int]:
        """Separate a recomputed allocation from its logical producer."""
        return self.name, self.generation


@dataclass(frozen=True, kw_only=True)
class CoreExecutionRequirements:
    """Static requirements that the execution planner must resolve for a core."""

    reduced_axes: tuple[ReducedAxis, ...] = ()
    """Axes folded by a reduction when streamed."""

    tiled_axes: tuple[TiledOutputAxis, ...] = ()
    """Axes whose tiles are concatenated when streamed."""

    value_reads: tuple[ValueRead, ...] = ()
    """Stored values this core reads across a regime-period boundary."""

    internal_inputs: frozendict[str, InternalInputRef] = frozendict({})
    """Consumer argument name to the producer output that fills it at dispatch."""

    host_axis_names: tuple[str, ...] = ()
    """Names of configurable host loops surrounding this core's dispatches.

    A host loop may surround a planned core without changing the compiled
    axes inside that core. Its extent may change between dispatches, so these
    names declare no static extent or compiled width keyword.
    """

    internal_schedule: tuple[InternalDispatch, ...] = ()
    """Closed host-owned dispatch order; validated against actual graph inputs.

    A schedule permits a generation-specific peak census instead of retaining
    every logical internal output for the whole cell. Every core of that cell
    must declare the identical schedule. Runtime must consume this same order.
    """

    host_buffers: frozendict[str, ShapeDtypePytree] = frozendict({})
    """Abstract owners kept by a host loop beside its current executable.

    Names are local to one regime-period cell. Repeated names describe the same
    owner; every leaf is an array-free shape/dtype template. These reservations
    remain resident even when the current compiler prunes their argument reads.
    """

    def __post_init__(self) -> None:
        """Snapshot the declared axes, value reads, and internal inputs."""
        object.__setattr__(self, "reduced_axes", tuple(self.reduced_axes))
        object.__setattr__(self, "tiled_axes", tuple(self.tiled_axes))
        object.__setattr__(self, "value_reads", tuple(self.value_reads))
        object.__setattr__(self, "internal_schedule", tuple(self.internal_schedule))
        object.__setattr__(
            self, "host_buffers", _snapshot_host_buffers(self.host_buffers)
        )
        host_names = tuple(self.host_axis_names)
        for name in host_names:
            if type(name) is not str or not name.strip():
                msg = "A host dispatch axis name must be a non-empty string."
                raise ValueError(msg)
        object.__setattr__(self, "host_axis_names", host_names)
        names = self.axis_names
        for name in names:
            if names.count(name) > 1:
                msg = f"Core program declares a duplicate axis name {name!r}."
                raise ValueError(msg)
        internal_inputs = frozendict(self.internal_inputs)
        errors = [
            f"An internal input must be keyed by a non-empty argument name, "
            f"not {name!r}."
            if type(name) is not str or not name
            else f"Internal input {name!r} must be an InternalInputRef."
            for name in in_message_order(internal_inputs)
            if type(name) is not str
            or not name
            or not isinstance(internal_inputs[name], InternalInputRef)
        ]
        if errors:
            raise TypeError(format_messages(tuple(errors)))
        object.__setattr__(self, "internal_inputs", internal_inputs)

    @property
    def axes(self) -> tuple[ReducedAxis | TiledOutputAxis, ...]:
        """Return every planner-visible axis, reduced first, in declaration order."""
        return (*self.reduced_axes, *self.tiled_axes)

    @property
    def axis_names(self) -> tuple[str, ...]:
        """Return compiled axis names, followed by surrounding host-loop names."""
        return (*tuple(axis.name for axis in self.axes), *self.host_axis_names)


def _snapshot_host_buffers(
    buffers: frozendict[str, ShapeDtypePytree],
) -> frozendict[str, ShapeDtypePytree]:
    """Copy abstract owners without borrowing mutable caller containers."""
    result = {}
    for name, tree in buffers.items():
        if not isinstance(name, str) or not name or not jax.tree.leaves(tree):
            raise ValueError("A host buffer needs a name and nonempty template.")
        result[name] = _snapshot_host_template(tree)
    return frozendict(result)


def _snapshot_host_template(tree: ShapeDtypePytree) -> ShapeDtypePytree:
    """Freeze an array-free host owner and validate its absolute geometry."""
    if isinstance(tree, jax.ShapeDtypeStruct):
        if any(size < 0 for size in tree.shape):
            raise ValueError("A host-buffer dimension must be nonnegative.")
        return jax.ShapeDtypeStruct(
            tree.shape,
            tree.dtype,
            sharding=tree.sharding,
            weak_type=tree.weak_type,
        )
    if isinstance(tree, Mapping):
        return frozendict(
            {key: _snapshot_host_template(value) for key, value in tree.items()}
        )
    if isinstance(tree, tuple | list):
        return tuple(_snapshot_host_template(value) for value in tree)
    raise TypeError("Host-buffer owners must use array-free templates.")


class CoreExecutionDisposition(StrEnum):
    """How the engine must execute one declared core.

    - `PLANNED`: the engine owns the width the body runs at and may stream the
      axes the program declares.
    - `DENSE`: the solver owns that width, and says why in `disposition_reason`.
    - `HOST_DRIVEN`: a host loop dispatches the compiled program a data-dependent
      number of times. The planner lowers the program like a dense one and bounds
      one dispatch; the driver that owns the loop also owns the results it caches
      between dispatches.
    """

    PLANNED = "planned"
    DENSE = "dense"
    HOST_DRIVEN = "host_driven"


class ProgramScope(StrEnum):
    """Which result retentions dispatch one declared core.

    - `ANY`: dispatched under every retention.
    - `VALUES_ONLY`: dispatched only when the solve retains no replay artifacts.
    - `REPLAY`: an alternative value-producing variant, dispatched for normal
      replay retention or when one of its exact artifact keys is selected.
    - `ARTIFACT`: an additive program dispatched only when one of its exact
      artifact keys is selected.

    A kernel publishing both scoped variants of one body lets a values-only solve
    skip the replay outputs' assembly instead of computing and discarding them.
    """

    ANY = "any"
    VALUES_ONLY = "values-only"
    REPLAY = "replay"
    ARTIFACT = "artifact"


@dataclass(frozen=True, kw_only=True)
class CoreBuildContext:
    """Immutable inputs from which a core builds its dynamic argument mapping.

    A solve binds a `SolveBuildContext`; a forward simulation binds its own
    context with the population's arguments.
    """

    next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate]
    next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload]
    flat_params: frozendict[RegimeName, FlatRegimeParams | FlatEdgeParams]
    period: int
    edge_regime_to_V_arr: frozendict[RegimeName, ValueTemplate] | None = None
    same_period_regime_to_V_arr: frozendict[RegimeName, ValueTemplate] | None = None

    def __post_init__(self) -> None:
        """Reject ambiguous period values."""
        if isinstance(self.period, bool) or not isinstance(self.period, int):
            msg = "A CoreBuildContext period must be an integer."
            raise TypeError(msg)


@dataclass(frozen=True, kw_only=True)
class SolveBuildContext(CoreBuildContext):
    """The context a solve binds: the regime's state-action space and the ages."""

    state_action_space: StateActionSpace
    ages: TimeAxis


def solve_context(context: CoreBuildContext) -> SolveBuildContext:
    """Return `context` as a solve context; refuse any other kind.

    A solve program's builder reads the state-action space and the ages, which
    only a solve binds.
    """
    if isinstance(context, SolveBuildContext):
        return context
    msg = (
        f"A solve program binds its arguments from a solve context, not from a "
        f"{type(context).__name__} (period {context.period})."
    )
    raise ExecutionPlanningError(msg)


# A core's dynamic argument tree, as a solver's argument builder returns it.
type CoreArguments = frozendict[ReferenceName, ArgumentTree]

# Builds a core's dynamic argument tree: concrete operands at dispatch, shape
# descriptors when the engine lowers against abstract inputs.
type CoreArgumentBuilder = Callable[[CoreBuildContext], CoreArguments]

_COMPILER_OPTION_ARITY = 2


def _validate_compiler_options(options: tuple[tuple[str, int], ...]) -> None:
    """Require immutable, uniquely named integer compilation choices."""
    if not isinstance(options, tuple) or any(
        not isinstance(option, tuple)
        or len(option) != _COMPILER_OPTION_ARITY
        or not isinstance(option[0], str)
        or not option[0]
        or type(option[1]) is not int
        for option in options
    ):
        msg = "compiler_options must be a tuple of (non-empty name, integer) tuples."
        raise TypeError(msg)
    if len({name for name, _value in options}) != len(options):
        msg = "compiler_options must name each compiler option only once."
        raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class _CheckedCoreVariant:
    """One checked function and its output declaration under the same program key."""

    function: Callable[..., PytreeValue]
    output_roles: OutputRoleTree
    internal_outputs: tuple[InternalOutputSpec, ...] = ()

    def __post_init__(self) -> None:
        """Require a callable, a role tree and typed internal-output locators."""
        if not callable(self.function):
            raise TypeError("A checked core variant function must be callable.")
        roles = jax.tree.leaves(self.output_roles)
        if not roles:
            raise ValueError("A checked core variant must declare output roles.")
        if any(not isinstance(role, OutputRole | StateAxesLeading) for role in roles):
            raise TypeError("A checked core variant output tree must contain roles.")
        outputs = tuple(self.internal_outputs)
        if any(not isinstance(spec, InternalOutputSpec) for spec in outputs):
            raise TypeError(
                "Checked internal outputs must be InternalOutputSpec records."
            )
        object.__setattr__(self, "internal_outputs", outputs)


@dataclass(frozen=True, kw_only=True)
class CoreProgram:
    """One authoritative, unmaterialized program in a period kernel's graph."""

    name: str
    function: Callable[..., PytreeValue]
    argument_builder: CoreArgumentBuilder
    requirements: CoreExecutionRequirements
    output_roles: OutputRoleTree
    disposition: CoreExecutionDisposition
    disposition_reason: str | None = None
    donation_candidates: tuple[str, ...] = ()
    scope: ProgramScope = ProgramScope.ANY
    retained_artifact_keys: _RetainedArtifactKeys = ()
    retained_artifact_payload_types: _RetainedArtifactPayloadTypes = frozendict({})
    replaces_program: str | None = None
    internal_outputs: tuple[InternalOutputSpec, ...] = ()
    """Outputs another program of the same graph may name as an input."""
    compiler_options: tuple[tuple[str, int], ...] = ()
    """Fixed compiler choices bound by the function, separate from its arguments."""
    invariant_binding: InvariantBinding | None = None
    """The invariant code this program evaluates, or `None` for a whole-grid program."""

    checked_variant: _CheckedCoreVariant | None = None
    """Optional checked function/roles/locators sharing all other declarations."""

    def __post_init__(self) -> None:
        """Snapshot caller-owned sequences."""
        _validate_compiler_options(self.compiler_options)
        if type(self.retained_artifact_payload_types) is not frozendict:
            msg = "CoreProgram retained_artifact_payload_types must be a frozendict."
            raise TypeError(msg)
        object.__setattr__(self, "internal_outputs", tuple(self.internal_outputs))
        object.__setattr__(self, "donation_candidates", tuple(self.donation_candidates))
        object.__setattr__(
            self, "retained_artifact_keys", tuple(self.retained_artifact_keys)
        )
        _validate_checked_variant(program=self)


def _validate_checked_variant(*, program: CoreProgram) -> None:
    """Keep unique producer labels while allowing the checked container to differ."""
    variant = program.checked_variant
    if variant is None:
        return
    if not isinstance(variant, _CheckedCoreVariant):
        raise TypeError("checked_variant must be a _CheckedCoreVariant or None.")
    if any(
        not isinstance(spec, InternalOutputSpec) for spec in program.internal_outputs
    ):
        raise TypeError("Internal outputs must be InternalOutputSpec records.")
    ordinary = tuple(spec.label for spec in program.internal_outputs)
    checked = tuple(spec.label for spec in variant.internal_outputs)
    if len(set(checked)) != len(checked) or len(set(ordinary)) != len(ordinary):
        raise ValueError("Checked and ordinary internal output labels must be unique.")
    if set(checked) != set(ordinary):
        raise ValueError("Checked internal output labels must match their producer.")


def bind_core_program_fixed_params(
    *, program: CoreProgram, params: frozendict[QualifiedName, ParamsLeaf]
) -> CoreProgram:
    """Bind the same fixed parameter pool into both stored numerical functions."""
    if not params:
        return program
    variant = program.checked_variant
    return replace(
        program,
        function=functools.partial(program.function, **params),
        checked_variant=None
        if variant is None
        else replace(variant, function=functools.partial(variant.function, **params)),
    )


@dataclass(frozen=True, kw_only=True)
class MaterializedCoreProgram:
    """A declared core paired with exact dynamic arguments for one graph node."""

    name: str
    function: Callable[..., PytreeValue]
    arguments: CoreArguments
    requirements: CoreExecutionRequirements
    output_roles: OutputRoleTree
    disposition: CoreExecutionDisposition
    donation_candidates: tuple[str, ...]
    disposition_reason: str | None = None
    scope: ProgramScope = ProgramScope.ANY
    retained_artifact_keys: tuple[ArtifactKey, ...] = ()
    replaces_program: str | None = None
    internal_outputs: tuple[InternalOutputSpec, ...] = ()
    """Outputs another program of the same graph may name as an input."""
    compiler_options: tuple[tuple[str, int], ...] = ()
    """Fixed compiler choices inherited from the declaration."""
    invariant_binding: InvariantBinding | None = None
    """The invariant code this program evaluates, inherited from the declaration."""

    def __post_init__(self) -> None:
        """Snapshot the planning containers."""
        _validate_compiler_options(self.compiler_options)
        object.__setattr__(self, "internal_outputs", tuple(self.internal_outputs))
        object.__setattr__(self, "donation_candidates", tuple(self.donation_candidates))
        object.__setattr__(
            self, "retained_artifact_keys", tuple(self.retained_artifact_keys)
        )


# A kernel's programs by name, as `core_programs()` publishes them.
type CorePrograms = frozendict[str, CoreProgram]


@runtime_checkable
class CoreProgramGraphAware(Protocol):
    """Native kernel interface publishing its complete immutable program graph."""

    def core_programs(self) -> CorePrograms:
        """Return every named program needed by one period-kernel invocation."""
        ...


@runtime_checkable
class CoreProgramOrderAware(Protocol):
    """Kernel naming the order of its programs.

    Required of a kernel with several programs; a kernel with one may omit it.
    Programs that do not read each other's internal outputs are planned and
    dispatched in this order. The order in which `core_programs()` writes its keys
    means nothing.
    """

    def core_program_order(self) -> tuple[str, ...]:
        """Return the name of every program of `core_programs()` once, in order."""
        ...


def core_program_graph(
    *, kernel: PeriodKernel | CoreProgramGraphAware
) -> frozendict[str, CoreProgram]:
    """Return one kernel's validated native graph.

    This is the only engine seam that reads ``core_programs()``. A kernel without a
    native graph is refused, as is one that also publishes a retired parallel
    declaration; a malformed declaration fails instead of falling back.
    """
    if not isinstance(kernel, CoreProgramGraphAware):
        msg = (
            f"{type(kernel).__name__} publishes no native core-program graph; a "
            "period kernel must implement core_programs()."
        )
        raise TypeError(msg)
    _reject_native_duplicate_authorities(kernel=kernel)
    return _snapshot_and_validate_graph(
        graph=kernel.core_programs(), order=_published_order(kernel)
    )


def core_program_order(
    *, kernel: PeriodKernel | CoreProgramGraphAware
) -> tuple[str, ...]:
    """Return the names of one kernel's programs in the order it declares.

    A kernel with one program that names no order gets that program's name.
    """
    if not isinstance(kernel, CoreProgramGraphAware):
        msg = (
            f"{type(kernel).__name__} publishes no native core-program graph; a "
            "period kernel must implement core_programs()."
        )
        raise TypeError(msg)
    return _resolved_order(
        names=frozenset(kernel.core_programs()), order=_published_order(kernel)
    )


def _published_order(kernel: CoreProgramGraphAware) -> tuple[str, ...]:
    """The order a kernel names, or `()` when it names none."""
    if isinstance(kernel, CoreProgramOrderAware):
        return kernel.core_program_order()
    return ()


def _resolved_order(
    *, names: frozenset[str], order: tuple[str, ...]
) -> tuple[str, ...]:
    """Require `order` to name each program once; fill it for a single program."""
    if not order and len(names) == 1:
        (only,) = names
        return (only,)
    if type(order) is not tuple:
        msg = f"core_program_order() must return a tuple; got {type(order).__name__}."
        raise TypeError(msg)
    if not order:
        msg = (
            "A kernel with several core programs must name their order: implement "
            "core_program_order() returning each of "
            f"{sorted(names)!r} once."
        )
        raise ValueError(msg)
    if missing := sorted(names - set(order)):
        msg = f"core_program_order() misses the programs {missing!r}."
        raise ValueError(msg)
    if unknown := sorted(set(order) - names):
        msg = f"core_program_order() names unknown programs {unknown!r}."
        raise ValueError(msg)
    if repeated := sorted({name for name in order if order.count(name) > 1}):
        msg = f"core_program_order() names the programs {repeated!r} more than once."
        raise ValueError(msg)
    return order


def retained_artifact_payload_type(
    *, graph: frozendict[str, CoreProgram], key: ArtifactKey
) -> type[UncheckedArtifact] | None:
    """Return the unique producer-declared payload type for one retained artifact.

    ``None`` means no program retains ``key``. A retained key without a type is
    refused when a model needs its producer description, as are conflicting type
    declarations across programs in the same graph.
    """
    producers = tuple(
        (name, graph[name])
        for name in sorted(
            graph
        )  # Only diagnostic order matters for this equality check.
        if key in graph[name].retained_artifact_keys
    )
    if not producers:
        return None
    missing = tuple(
        name
        for name, program in producers
        if key not in program.retained_artifact_payload_types
    )
    if missing:
        msg = (
            f"CorePrograms {missing!r} retain artifact {key!r} without declaring "
            "its payload type."
        )
        raise ValueError(msg)
    declarations = tuple(
        (name, program.retained_artifact_payload_types[key])
        for name, program in producers
    )
    expected = declarations[0][1]
    if any(payload_type is not expected for _name, payload_type in declarations[1:]):
        msg = (
            f"CorePrograms disagree on the payload type of retained artifact "
            f"{key!r}: {declarations!r}."
        )
        raise ValueError(msg)
    return expected


def _validate_retained_artifact_payload_type_consistency(
    *, graph: frozendict[str, CoreProgram]
) -> None:
    """Require every retained key to have one exact producer payload type."""
    keys = sorted(
        {key for program in graph.values() for key in program.retained_artifact_keys}
    )
    for key in keys:
        retained_artifact_payload_type(graph=graph, key=key)


def select_programs(
    *,
    graph: frozendict[str, CoreProgram],
    retain_replay: bool,
    selected_artifact_keys: frozenset[ArtifactKey] = frozenset(),
    collect_continuation_read_counts: bool = False,
) -> frozendict[str, CoreProgram]:
    """Keep the programs one solve dispatches under its result retention.

    Every `ANY` program is kept. Normal replay retention selects every `REPLAY`
    variant. Persistence-oriented retention instead selects only `REPLAY` and
    additive `ARTIFACT` programs whose declared artifact identities intersect the
    exact model-authoritative keys selected for this regime-period cell. If no replay
    variant is selected, `VALUES_ONLY` is the value-producing alternative. A graph
    that leaves nothing to dispatch is refused: a period without a program would
    publish no value, as is one that keeps a consumer without the producer of an
    internal input it declares.
    """
    if type(retain_replay) is not bool:
        raise TypeError("retain_replay must be an exact bool.")
    if type(collect_continuation_read_counts) is not bool:
        raise TypeError("collect_continuation_read_counts must be an exact bool.")
    if type(selected_artifact_keys) is not frozenset:
        raise TypeError("selected_artifact_keys must be an exact frozenset.")
    selected_replay_names = {
        name
        for name, program in graph.items()
        if program.scope is ProgramScope.REPLAY
        and (
            retain_replay
            or not selected_artifact_keys.isdisjoint(program.retained_artifact_keys)
        )
    }
    replaced_value_names = {
        cast("str", graph[name].replaces_program) for name in selected_replay_names
    }
    selected = frozendict(
        {
            name: program
            for name, program in graph.items()
            if program.scope is ProgramScope.ANY
            or name in selected_replay_names
            or (
                program.scope is ProgramScope.VALUES_ONLY
                and name not in replaced_value_names
            )
            or (
                program.scope is ProgramScope.ARTIFACT
                and not selected_artifact_keys.isdisjoint(
                    program.retained_artifact_keys
                )
            )
        }
    )
    if not selected:
        # Shown in a message: sorted at the message boundary, by repr as keys
        # have no order of their own.
        shown_keys = sorted(selected_artifact_keys, key=repr)  # noqa: MOR006 - message; repr order
        msg = (
            "No core program is dispatched with "
            f"retain_replay={retain_replay!r} and selected_artifact_keys="
            f"{shown_keys!r}: the graph declares scopes "
            f"{ {name: program.scope.value for name, program in graph.items()}!r}."
        )
        raise ValueError(msg)
    _validate_selected_internal_edges(selected=selected, graph=graph)
    if collect_continuation_read_counts:
        selected = frozendict(
            {
                name: program
                if program.checked_variant is None
                else replace(
                    program,
                    function=program.checked_variant.function,
                    output_roles=program.checked_variant.output_roles,
                    internal_outputs=program.checked_variant.internal_outputs,
                    checked_variant=None,
                )
                for name, program in selected.items()
            }
        )
    return selected


def _validate_selected_internal_edges(
    *, selected: frozendict[str, CoreProgram], graph: frozendict[str, CoreProgram]
) -> None:
    """Require every kept consumer's producers to survive the same selection.

    A consumer whose producer this retention deselects has no source for the
    argument it declares, so the scopes of the two programs must be chosen
    together rather than discovered at lowering.
    """
    errors = []
    for name in in_message_order(selected):
        program = selected[name]
        inputs = program.requirements.internal_inputs
        for argument_name in in_message_order(inputs):
            ref = inputs[argument_name]
            if ref.producer in selected:
                continue
            errors.append(
                f"CoreProgram {name!r} takes internal input {argument_name!r} from "
                f"{ref.producer!r}, which this retention does not dispatch: "
                f"{name!r} has scope {program.scope.value!r} and {ref.producer!r} "
                f"has scope {graph[ref.producer].scope.value!r}."
            )
    if errors:
        raise ValueError(format_messages(tuple(errors)))


def _reject_native_duplicate_authorities(*, kernel: CoreProgramGraphAware) -> None:
    """Fail when a native graph publisher retains any parallel declaration seam."""
    duplicate_names = tuple(
        name
        for name in (
            "cores",
            "core",
            "unwrapped_core",
            "streamed_core",
            "build_lower_args",
            "build_core_program",
            "value_reads",
            "output_roles",
            "core_for_output_layout",
        )
        if callable(getattr(kernel, name, None))
    )
    if duplicate_names:
        msg = (
            f"Native kernel {type(kernel).__name__} publishes duplicate execution "
            f"authorities alongside core_programs(): {duplicate_names!r}."
        )
        raise TypeError(msg)


def _snapshot_and_validate_graph(
    *, graph: CorePrograms, order: tuple[str, ...]
) -> frozendict[str, CoreProgram]:
    """Validate a graph's names, order and ownership declarations.

    The result lists the programs in `order`, the order the kernel declares.
    """
    if type(graph) is not frozendict:
        msg = "A core-program graph must be a frozendict from names to CoreProgram."
        raise TypeError(msg)
    if not graph:
        msg = "A period kernel must declare at least one core program."
        raise ValueError(msg)
    invalid_names = sorted(
        repr(name) for name in graph if not isinstance(name, str) or not name
    )
    if invalid_names:
        msg = (
            "A core-program graph name must be a non-empty string; got "
            f"{', '.join(invalid_names)}."
        )
        raise TypeError(msg)
    order = _resolved_order(names=frozenset(graph), order=order)
    snapshot = frozendict((name, graph[name]) for name in order)
    for name in order:
        program = snapshot[name]
        if not isinstance(program, CoreProgram):
            msg = f"Core-program graph entry {name!r} is not a CoreProgram."
            raise TypeError(msg)
        if program.name != name:
            msg = (
                "A core-program graph key must equal the program's declared name: "
                f"key={name!r}, program.name={program.name!r}."
            )
            raise ValueError(msg)
        _validate_program_declaration(program=program)
    _validate_replay_replacements(graph=snapshot)
    _validate_retained_artifact_payload_type_consistency(graph=snapshot)
    _validate_internal_edges(graph=snapshot, order=order)
    return snapshot


def _validate_internal_edges(
    *, graph: frozendict[str, CoreProgram], order: tuple[str, ...]
) -> None:
    """Require every internal input to name a declared output and no cycle to form."""
    errors = []
    for name in in_message_order(graph):
        labels = [spec.label for spec in graph[name].internal_outputs]
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        if duplicates:
            errors.append(
                f"CoreProgram {name!r} declares internal outputs with duplicate "
                f"labels: {tuple(duplicates)!r}."
            )
    for name in in_message_order(graph):
        inputs = graph[name].requirements.internal_inputs
        for argument_name in in_message_order(inputs):
            ref = inputs[argument_name]
            producer = graph.get(ref.producer)
            if producer is None:
                errors.append(
                    f"CoreProgram {name!r} takes internal input {argument_name!r} "
                    f"from {ref.producer!r}, which is not a program of the same "
                    f"graph: {order!r}."
                )
                continue
            declared = tuple(spec.label for spec in producer.internal_outputs)
            if ref.label not in declared:
                errors.append(
                    f"CoreProgram {name!r} takes internal input {argument_name!r} "
                    f"labelled {ref.label!r} from {ref.producer!r}, which declares "
                    f"internal outputs {declared!r}."
                )
    if errors:
        raise ValueError(format_messages(tuple(errors)))
    _topological_program_order(graph=graph, order=order)


def _topological_program_order(
    *, graph: frozendict[str, CoreProgram], order: tuple[str, ...]
) -> tuple[str, ...]:
    """Return graph keys so every producer precedes its consumers.

    `order`, the kernel's declared order of exactly the graph's programs, breaks
    ties, so a graph without internal edges keeps that order.
    """
    if len(order) != len(graph) or frozenset(order) != graph.keys():
        msg = (
            f"The program order {order!r} does not name each program of the graph "
            f"{sorted(graph)!r} once."
        )
        raise ValueError(msg)
    remaining = list(order)
    ordered: list[str] = []
    while remaining:
        ready = [
            name
            for name in remaining
            if all(
                ref.producer not in remaining
                for ref in graph[name].requirements.internal_inputs.values()
            )
        ]
        if not ready:
            msg = (
                "Core programs' internal inputs form a cycle among "
                f"{tuple(remaining)!r}."
            )
            raise ValueError(msg)
        ordered.extend(ready)
        remaining = [name for name in remaining if name not in ready]
    return tuple(ordered)


def _validate_replay_replacements(*, graph: frozendict[str, CoreProgram]) -> None:
    """Require every replay alternative to replace one distinct values program."""
    errors = []
    replays = tuple(
        name
        for name in in_message_order(graph)
        if graph[name].scope is ProgramScope.REPLAY
    )
    for name in replays:
        replaced_name = cast("str", graph[name].replaces_program)
        replaced = graph.get(replaced_name)
        if replaced is None or replaced.scope is not ProgramScope.VALUES_ONLY:
            errors.append(
                f"Replay CoreProgram {name!r} declares replacement target "
                f"{replaced_name!r}, which must name a VALUES_ONLY program in the "
                "same graph."
            )
    targets = tuple(cast("str", graph[name].replaces_program) for name in replays)
    for replaced_name in in_message_order(frozenset(targets)):
        sharing = tuple(
            name
            for name, target in zip(replays, targets, strict=True)
            if target == replaced_name
        )
        if len(sharing) > 1:
            errors.append(
                f"Replay CorePrograms {sharing!r} share replacement target "
                f"{replaced_name!r}; one values program may have only one "
                "replay alternative."
            )
    if errors:
        raise ValueError(format_messages(tuple(errors)))


def _validate_program_declaration(*, program: CoreProgram) -> None:
    """Validate declaration facts that do not depend on dynamic arguments."""
    if not callable(program.function):
        msg = f"CoreProgram {program.name!r} function must be callable."
        raise TypeError(msg)
    if not callable(program.argument_builder):
        msg = f"CoreProgram {program.name!r} argument_builder must be callable."
        raise TypeError(msg)
    if not isinstance(program.requirements, CoreExecutionRequirements):
        msg = f"CoreProgram {program.name!r} requirements have the wrong type."
        raise TypeError(msg)
    if not isinstance(program.disposition, CoreExecutionDisposition):
        msg = f"CoreProgram {program.name!r} disposition has the wrong type."
        raise TypeError(msg)
    if not isinstance(program.scope, ProgramScope):
        msg = f"CoreProgram {program.name!r} scope has the wrong type."
        raise TypeError(msg)
    _validate_retention_declaration(program=program)
    if program.output_roles is None:
        msg = f"CoreProgram {program.name!r} must declare output_roles."
        raise ValueError(msg)
    _validate_disposition_reason(program=program)
    donations = program.donation_candidates
    if len(donations) != len(set(donations)) or any(
        not isinstance(name, str) or not name for name in donations
    ):
        msg = (
            f"CoreProgram {program.name!r} donation_candidates must be unique, "
            "non-empty argument names."
        )
        raise ValueError(msg)


def _validate_retention_declaration(
    *, program: CoreProgram | MaterializedCoreProgram
) -> None:
    """Require artifact-scoped programs to name their exact retained outputs."""
    retention_keys = program.retained_artifact_keys
    if any(type(key) is not ArtifactKey for key in retention_keys):
        msg = (
            f"CoreProgram {program.name!r} retained_artifact_keys must contain exact "
            "public ArtifactKey values."
        )
        raise TypeError(msg)
    if len(retention_keys) != len(set(retention_keys)):
        msg = f"CoreProgram {program.name!r} retained_artifact_keys must be unique."
        raise ValueError(msg)
    if isinstance(program, CoreProgram):
        _validate_retained_artifact_payload_types(program=program)
    artifact_scopes = {ProgramScope.REPLAY, ProgramScope.ARTIFACT}
    if (program.scope in artifact_scopes) != bool(retention_keys):
        msg = (
            f"CoreProgram {program.name!r} must declare retained_artifact_keys "
            "exactly when its scope is REPLAY or ARTIFACT."
        )
        raise ValueError(msg)
    if program.scope is ProgramScope.REPLAY:
        if not isinstance(program.replaces_program, str) or not (
            program.replaces_program
        ):
            msg = (
                f"Replay CoreProgram {program.name!r} must name the VALUES_ONLY "
                "program it replaces."
            )
            raise ValueError(msg)
    elif program.replaces_program is not None:
        msg = (
            f"CoreProgram {program.name!r} may declare replaces_program only when "
            "its scope is REPLAY."
        )
        raise ValueError(msg)


def _validate_retained_artifact_payload_types(*, program: CoreProgram) -> None:
    """Require one exact payload type for every artifact this program retains."""
    payload_types = program.retained_artifact_payload_types
    if any(type(key) is not ArtifactKey for key in payload_types):
        msg = (
            f"CoreProgram {program.name!r} retained artifact payload types must "
            "be keyed by exact ArtifactKey values."
        )
        raise TypeError(msg)
    if any(
        not isinstance(payload_type, type) for payload_type in payload_types.values()
    ):
        msg = (
            f"CoreProgram {program.name!r} retained artifact payload values "
            "must be types."
        )
        raise TypeError(msg)
    retention_keys = set(program.retained_artifact_keys)
    unretained = sorted(payload_types.keys() - retention_keys)
    missing = sorted(retention_keys - payload_types.keys())
    if unretained:
        msg = (
            f"CoreProgram {program.name!r} declares payload types for artifacts "
            f"it does not retain: {tuple(unretained)!r}."
        )
        raise ValueError(msg)
    if missing:
        msg = (
            f"CoreProgram {program.name!r} retains artifacts without declaring "
            f"their payload types: {tuple(missing)!r}."
        )
        raise ValueError(msg)


def _validate_disposition_reason(
    *, program: CoreProgram | MaterializedCoreProgram
) -> None:
    """Require an explicit, stable explanation for every route the engine cedes.

    Only a planned program leaves the width choice to the engine; a dense or
    host-driven one takes it back and says why.
    """
    if (
        program.requirements.host_axis_names
        and program.disposition is CoreExecutionDisposition.DENSE
    ):
        msg = (
            f"Dense CoreProgram {program.name!r} cannot declare host dispatch axes; "
            "use a planned or host-driven program."
        )
        raise ValueError(msg)
    reason = program.disposition_reason
    if program.disposition is CoreExecutionDisposition.PLANNED:
        if reason is not None:
            msg = f"Planned CoreProgram {program.name!r} cannot declare a reason."
            raise ValueError(msg)
        return
    if not isinstance(reason, str) or not reason.strip():
        msg = (
            f"CoreProgram {program.name!r} with disposition "
            f"{program.disposition.value!r} must declare a non-empty "
            "disposition_reason."
        )
        raise ValueError(msg)


def build_core_arguments(
    *, program_name: str, builder: CoreArgumentBuilder, context: CoreBuildContext
) -> CheckedFrozenDict[ReferenceName, ArgumentTree]:
    """Call a solver's argument builder and refuse a result that is no argument map.

    A solver built the result, so its return hint checks an entry as well as the
    container (see `CheckedFrozenDict`).
    """
    arguments = builder(context)
    if type(arguments) is not frozendict:
        msg = f"CoreProgram {program_name!r} argument_builder must return a frozendict."
        raise TypeError(msg)
    return arguments


def materialize_core_program(
    *, program: CoreProgram, context: CoreBuildContext
) -> MaterializedCoreProgram:
    """Build and validate one program's exact dynamic argument mapping."""
    arguments = build_core_arguments(
        program_name=program.name, builder=program.argument_builder, context=context
    )
    materialized = MaterializedCoreProgram(
        name=program.name,
        function=program.function,
        arguments=arguments,
        requirements=program.requirements,
        output_roles=program.output_roles,
        disposition=program.disposition,
        donation_candidates=program.donation_candidates,
        disposition_reason=program.disposition_reason,
        scope=program.scope,
        retained_artifact_keys=program.retained_artifact_keys,
        replaces_program=program.replaces_program,
        internal_outputs=program.internal_outputs,
        compiler_options=program.compiler_options,
        invariant_binding=program.invariant_binding,
    )
    missing_donations = set(materialized.donation_candidates) - set(
        materialized.arguments
    )
    if missing_donations:
        msg = (
            f"CoreProgram {program.name!r} donation candidates are absent from its "
            f"arguments: {sorted(missing_donations)!r}."
        )
        raise ValueError(msg)
    return materialized


@dataclass(frozen=True, kw_only=True)
class ResolvedCoreProgram:
    """A core with planner-owned choices bound into its compilation identity."""

    name: str
    function: Callable[..., PytreeValue]
    arguments: frozendict[str, ArgumentTree]
    static_kwargs: frozendict[str, int]
    requirements: CoreExecutionRequirements
    output_roles: OutputRoleTree
    disposition: CoreExecutionDisposition
    donation_candidates: tuple[str, ...]
    tile_widths: frozendict[str, int]
    specialization_key: Hashable
    """Static program fragment composed into the engine's full lowering key."""
    input_transfer_plan: tuple[ResolvedValueTransfer, ...]
    disposition_reason: str | None = None
    scope: ProgramScope = ProgramScope.ANY
    retained_artifact_keys: tuple[ArtifactKey, ...] = ()
    replaces_program: str | None = None
    internal_outputs: tuple[InternalOutputSpec, ...] = ()
    """Outputs another program of the same graph may name as an input."""
    compiler_options: tuple[tuple[str, int], ...] = ()
    """Fixed compiler choices included in the engine's lowering identity."""
    invariant_binding: InvariantBinding | None = None
    """The invariant code this program evaluates; its code is a runtime operand."""

    def __post_init__(self) -> None:
        """Snapshot the planning containers."""
        _validate_compiler_options(self.compiler_options)
        object.__setattr__(self, "internal_outputs", tuple(self.internal_outputs))
        object.__setattr__(
            self, "retained_artifact_keys", tuple(self.retained_artifact_keys)
        )
        object.__setattr__(self, "input_transfer_plan", tuple(self.input_transfer_plan))
        object.__setattr__(self, "donation_candidates", tuple(self.donation_candidates))


def resolve_core_program(
    *,
    program: MaterializedCoreProgram,
    tile_widths: frozendict[str, int] | None = None,
    input_transfer_plan: tuple[ResolvedValueTransfer, ...] = (),
    abstract_inputs: bool = False,
) -> ResolvedCoreProgram:
    """Validate and bind planner-owned tile widths into program.

    Widths are static compilation choices kept separate from the dynamic lowering
    arguments. The engine supplies them as JAX static keyword arguments while retaining
    the raw core's identity, so equivalent solves reuse JAX's trace cache. A declared
    axis requires an explicit planner choice; silently using its full extent would turn
    a streaming declaration into full materialization. This runs once per program build,
    before any period dispatch, so the input transfer plan it applies here takes no
    `cache`: there is no per-period consumer to share a copy with yet.

    With `abstract_inputs=True`, every dynamic leaf must be a shape descriptor
    carrying its required destination layout. The same read, width and transfer
    metadata checks run, but no physical transfer is applied. The original source
    transfer plan remains attached to the resolved program for cost accounting.
    """
    return resolve_core_program_candidates(
        program=program,
        tile_widths=(tile_widths,),
        input_transfer_plan=input_transfer_plan,
        abstract_inputs=abstract_inputs,
    )[0]


def resolve_core_program_candidates(
    *,
    program: MaterializedCoreProgram,
    tile_widths: tuple[frozendict[str, int] | None, ...],
    input_transfer_plan: tuple[ResolvedValueTransfer, ...] = (),
    abstract_inputs: bool = False,
) -> tuple[ResolvedCoreProgram, ...]:
    """Validate one program and bind every candidate in the supplied order.

    The declaration, callable signature and abstract-input metadata are shared
    by every width of this materialized program. Validate them once for this
    call. Each candidate still checks its widths and exact transfer plan and
    keeps the original callable identity. A later call validates afresh, so
    mutable callable signatures and partial bindings remain visible.
    """
    _validate_core_program(program=program)
    if type(abstract_inputs) is not bool:
        raise TypeError("abstract_inputs must be a bool.")
    if abstract_inputs:
        _validate_abstract_inputs(program=program)
    return tuple(
        _resolve_core_program(
            program=program,
            tile_widths=widths,
            input_transfer_plan=input_transfer_plan,
            abstract_inputs=abstract_inputs,
        )
        for widths in tile_widths
    )


def _resolve_core_program(
    *,
    program: MaterializedCoreProgram,
    tile_widths: frozendict[str, int] | None,
    input_transfer_plan: tuple[ResolvedValueTransfer, ...],
    abstract_inputs: bool,
) -> ResolvedCoreProgram:
    """Bind one candidate of a validated program, preserving width-specific checks."""
    requested_widths = {} if tile_widths is None else dict(tile_widths)
    if program.disposition is CoreExecutionDisposition.PLANNED:
        (
            resolved_input_transfer_plan,
            input_transfer_specialization_key,
        ) = _resolve_input_transfer_plan(
            program=program, plan=input_transfer_plan, abstract_inputs=abstract_inputs
        )
    else:
        if input_transfer_plan:
            msg = (
                "A resolved input plan is for planned programs only; CoreProgram "
                f"{program.name!r} has disposition {program.disposition.value!r}."
            )
            raise ValueError(msg)
        resolved_input_transfer_plan = ()
        input_transfer_specialization_key = ()
    axes = program.requirements.axes
    axis_names = [axis.name for axis in axes]

    unknown_axes = requested_widths.keys() - set(axis_names)
    if unknown_axes:
        msg = f"Tile widths name an unknown execution axis: {sorted(unknown_axes)!r}."
        raise ValueError(msg)
    missing_axes = set(axis_names) - requested_widths.keys()
    if missing_axes:
        msg = f"Tile width is required for execution axes: {sorted(missing_axes)!r}."
        raise ValueError(msg)

    resolved_widths: dict[str, int] = {}
    widths_by_keyword: dict[str, int] = {}
    compilation_axes: list[Hashable] = []
    for axis in axes:
        width = _validate_tile_width(
            axis=axis,
            width=requested_widths[axis.name],
        )
        resolved_widths[axis.name] = width
        widths_by_keyword[axis.width_keyword] = width
        compilation_axes.append(
            (
                axis.name,
                axis.coordinate_names,
                axis.coordinate_extents,
                axis.canonical_order,
                axis.reduction.semantic_key,
                axis.width_keyword,
                width,
            )
            if isinstance(axis, ReducedAxis)
            else (axis.name, axis.extent, axis.width_keyword, width)
        )

    width_bindings = frozendict(widths_by_keyword)

    return ResolvedCoreProgram(
        name=program.name,
        function=program.function,
        arguments=(
            program.arguments
            if abstract_inputs
            else apply_value_transfer_plan(
                arguments=program.arguments,
                plan=resolved_input_transfer_plan,
            )
        ),
        static_kwargs=width_bindings,
        requirements=program.requirements,
        output_roles=program.output_roles,
        disposition=program.disposition,
        donation_candidates=program.donation_candidates,
        disposition_reason=program.disposition_reason,
        scope=program.scope,
        retained_artifact_keys=program.retained_artifact_keys,
        replaces_program=program.replaces_program,
        internal_outputs=program.internal_outputs,
        compiler_options=program.compiler_options,
        invariant_binding=program.invariant_binding,
        tile_widths=frozendict(resolved_widths),
        input_transfer_plan=resolved_input_transfer_plan,
        specialization_key=(
            "core-program",
            _CORE_PROGRAM_VERSION,
            # The arithmetic profile decides what the traced code computes, so an
            # executable built under one x64 setting may not answer for the other.
            ("jax_enable_x64", bool(jax.config.jax_enable_x64)),
            program.disposition.value,
            program.disposition_reason,
            program.scope.value,
            program.retained_artifact_keys,
            program.replaces_program,
            program.donation_candidates,
            tuple(compilation_axes),
            input_transfer_specialization_key,
            tuple(
                sorted(
                    (name, ref.producer, ref.label)
                    for name, ref in program.requirements.internal_inputs.items()
                )
            ),
            tuple((spec.label, spec.path) for spec in program.internal_outputs),
        ),
    )


def _validate_core_program(*, program: MaterializedCoreProgram) -> None:
    """Validate a complete declaration before planner choices inspect it."""
    _validate_materialized_declaration(program=program)
    try:
        weakref.ref(program.function)
    except TypeError as error:
        msg = (
            "CoreProgram function must be weak-referenceable so JAX can retain "
            "its raw callable identity."
        )
        raise TypeError(msg) from error

    function_type = type(program.function)
    if (
        function_type.__eq__ is not object.__eq__
        or function_type.__hash__ is not object.__hash__
    ):
        msg = (
            "CoreProgram function must use identity-based equality and hashing "
            "so JAX can use its raw callable as a compilation-cache key."
        )
        raise TypeError(msg)
    _validate_value_reads(program=program)

    axes = program.requirements.axes
    if program.disposition is not CoreExecutionDisposition.PLANNED and axes:
        msg = (
            "Execution axes are for planned programs only; CoreProgram "
            f"{program.name!r} has disposition {program.disposition.value!r} but "
            "declares execution axes."
        )
        raise ValueError(msg)
    axis_names = [axis.name for axis in axes]
    if len(axis_names) != len(set(axis_names)):
        msg = f"Core program has duplicate execution axis names: {axis_names!r}."
        raise ValueError(msg)

    width_keywords = [axis.width_keyword for axis in axes]
    if len(width_keywords) != len(set(width_keywords)):
        msg = f"Core program has duplicate planner width keywords: {width_keywords!r}."
        raise ValueError(msg)

    signature: inspect.Signature | None = None
    for axis in axes:
        _validate_axis_width_keyword(axis=axis, arguments=program.arguments)
        if isinstance(axis, ReducedAxis):
            _validate_reduced_axis(axis=axis, arguments=program.arguments)
        if signature is None:
            signature = inspect.signature(program.function)
        _validate_width_keyword(signature=signature, axis=axis)


def _validate_materialized_declaration(*, program: MaterializedCoreProgram) -> None:
    """Validate resolved authority fields independently of planner choices."""
    if not isinstance(program.name, str) or not program.name:
        msg = "A materialized CoreProgram name must be a non-empty string."
        raise TypeError(msg)
    if not callable(program.function):
        msg = f"CoreProgram {program.name!r} function must be callable."
        raise TypeError(msg)
    if not isinstance(program.requirements, CoreExecutionRequirements):
        msg = f"CoreProgram {program.name!r} requirements have the wrong type."
        raise TypeError(msg)
    if not isinstance(program.disposition, CoreExecutionDisposition):
        msg = f"CoreProgram {program.name!r} disposition has the wrong type."
        raise TypeError(msg)
    if not isinstance(program.scope, ProgramScope):
        msg = f"CoreProgram {program.name!r} scope has the wrong type."
        raise TypeError(msg)
    _validate_retention_declaration(program=program)
    if program.output_roles is None:
        msg = f"CoreProgram {program.name!r} must declare output_roles."
        raise ValueError(msg)
    _validate_disposition_reason(program=program)
    donations = program.donation_candidates
    if len(donations) != len(set(donations)) or any(
        not isinstance(name, str) or not name for name in donations
    ):
        msg = (
            f"CoreProgram {program.name!r} donation_candidates must be unique, "
            "non-empty argument names."
        )
        raise ValueError(msg)


def _resolve_input_transfer_plan(
    *,
    program: MaterializedCoreProgram,
    plan: tuple[ResolvedValueTransfer, ...],
    abstract_inputs: bool = False,
) -> tuple[tuple[ResolvedValueTransfer, ...], tuple[Hashable, ...]]:
    """Match resolved transfers to declarations and derive lowering-only identity."""
    transfers = tuple(plan)
    transfer_by_access: dict[
        tuple[ValueArtifactAddress, ValueConsumerAddress], ResolvedValueTransfer
    ] = {}
    for transfer in transfers:
        if not isinstance(transfer, ResolvedValueTransfer):
            msg = (
                "An input transfer plan may contain only ResolvedValueTransfer entries."
            )
            raise TypeError(msg)
        key = (transfer.target, transfer.source)
        if key in transfer_by_access:
            msg = f"Input transfer plan has a duplicate target/source pair: {key!r}."
            raise ValueError(msg)
        transfer_by_access[key] = transfer

    read_keys = tuple(
        (read.target, read.source) for read in program.requirements.value_reads
    )
    declared = set(read_keys)
    planned = set(transfer_by_access)
    if declared != planned:
        missing = tuple(key for key in read_keys if key not in planned)
        unexpected = tuple(
            (item.target, item.source)
            for item in transfers
            if (item.target, item.source) not in declared
        )
        msg = (
            "Input transfer plan must match every declared value read "
            f"one-to-one; missing={missing!r}, unexpected={unexpected!r}."
        )
        raise ValueError(msg)

    ordered = tuple(transfer_by_access[key] for key in read_keys)
    specialization_keys: list[Hashable] = []
    for read, transfer in zip(program.requirements.value_reads, ordered, strict=True):
        _validate_transfer_argument_metadata(
            program=program,
            read=read,
            transfer=transfer,
            abstract_inputs=abstract_inputs,
        )
        try:
            hash(transfer.specialization_key)
        except TypeError as error:
            msg = "An input transfer specialization key must be hashable."
            raise TypeError(msg) from error
        specialization_keys.append(transfer.specialization_key)
    return ordered, tuple(specialization_keys)


def _validate_value_reads(*, program: MaterializedCoreProgram) -> None:
    """Validate exact core-input locators without constraining artifact fan-out."""
    locators: set[
        tuple[ValueInputChannel, tuple[str | int, ...], ReferenceName | None]
    ] = set()
    source_node: tuple[int, str, str] | None = None
    for read in program.requirements.value_reads:
        if not isinstance(read, ValueRead):
            msg = "Core value_reads must contain ValueRead entries."
            raise TypeError(msg)

        node = (
            read.source.source_period,
            read.source.source_regime,
            read.source.core_key,
        )
        if source_node is None:
            source_node = node
        elif node != source_node:
            msg = (
                "All value reads in one CoreProgram must name the same "
                f"source period/regime/core; got {source_node!r} and {node!r}."
            )
            raise ValueError(msg)

        locator = (read.source.channel, read.source.path, read.source.argument)
        if locator in locators:
            msg = f"Core program has a duplicate value-read locator: {locator!r}."
            raise ValueError(msg)
        locators.add(locator)
        _value_read_argument_leaf(program=program, read=read)


def _value_read_argument_leaf(
    *, program: MaterializedCoreProgram, read: ValueRead
) -> StoredValueTemplate:
    """Resolve one declared consumer path to an array-like lowering leaf."""
    root = read.source.argument or read.source.channel.value
    if root not in program.arguments:
        msg = f"Value-read argument {root!r} is missing from program arguments."
        raise ValueError(msg)

    value: ArgumentTree = program.arguments[root]
    traversed: list[str | int] = []
    for segment in read.source.path:
        traversed.append(segment)
        if isinstance(value, Mapping):
            if type(segment) is not str or segment not in value:
                msg = f"Value-read argument path {(root, *traversed)!r} is missing."
                raise ValueError(msg)
            value = value[segment]
            continue
        if isinstance(value, tuple):
            if type(segment) is not int or segment >= len(value):
                msg = (
                    f"Value-read argument path {(root, *traversed)!r} does not "
                    "select an existing sequence item."
                )
                raise ValueError(msg)
            value = value[segment]
            continue
        if type(segment) is str and hasattr(value, segment):
            value = getattr(value, segment)
            continue
        msg = (
            f"Value-read argument path {(root, *traversed)!r} traverses a "
            "non-container value."
        )
        raise ValueError(msg)

    if getattr(value, "shape", None) is None or getattr(value, "dtype", None) is None:
        msg = (
            f"Value-read argument path {(root, *read.source.path)!r} must resolve to "
            "an array-like leaf with shape and dtype."
        )
        raise TypeError(msg)
    return cast("StoredValueTemplate", value)


def _validate_transfer_argument_metadata(
    *,
    program: MaterializedCoreProgram,
    read: ValueRead,
    transfer: ResolvedValueTransfer,
    abstract_inputs: bool = False,
) -> None:
    """Reject a correctly addressed transfer resolved from a stale template.

    A concrete argument holds the stored artifact, so it is checked against the
    stored shape; an abstract one describes what the core receives, so it is
    checked against the consumer shape, which a selected view makes smaller.
    """
    if read.requires_full_replica and not transfer.source_sharding.is_fully_replicated:
        msg = f"Value read at {read.source!r} requires a full replica on every device."
        raise ValueError(msg)
    if transfer.view != read.view:
        msg = (
            f"Input transfer view mismatch at {read.source!r}: the read declares "
            f"{read.view!r}, the plan carries {transfer.view!r}."
        )
        raise ValueError(msg)
    leaf = _value_read_argument_leaf(program=program, read=read)
    actual_shape = tuple(leaf.shape)
    expected_shape = (
        transfer.consumer_shape if abstract_inputs else transfer.expected_shape
    )
    if actual_shape != expected_shape:
        msg = (
            f"Input transfer shape mismatch at {read.source!r}: "
            f"argument has {actual_shape}, plan expects {expected_shape}."
        )
        raise ValueError(msg)

    actual_dtype = leaf.dtype
    if actual_dtype != transfer.expected_dtype:
        msg = (
            f"Input transfer dtype mismatch at {read.source!r}: "
            f"argument has {actual_dtype}, plan expects {transfer.expected_dtype}."
        )
        raise TypeError(msg)

    actual_sharding = getattr(leaf, "sharding", None)
    expected_sharding = (
        transfer.source_sharding if abstract_inputs else transfer.stored_sharding
    )
    if actual_sharding != expected_sharding:
        layout_role = "required" if abstract_inputs else "stored"
        msg = (
            f"Input transfer {layout_role}-sharding mismatch at {read.source!r}: "
            f"argument has {actual_sharding}, plan expects {expected_sharding}."
        )
        raise ValueError(msg)


def _validate_abstract_inputs(*, program: MaterializedCoreProgram) -> None:
    """Require explicit abstract layouts for all operands, including dead ones."""
    if any(
        not isinstance(leaf, jax.ShapeDtypeStruct)
        or not isinstance(leaf.sharding, jax.sharding.Sharding)
        for leaf in jax.tree.leaves(program.arguments)
    ):
        raise ExecutionPlanningError(
            "Abstract core inputs require only ShapeDtypeStruct leaves with "
            "explicit JAX shardings."
        )


def _fail_if_axis_name_invalid(*, name: str) -> None:
    """Require an exact, non-empty spelling for a planner-visible axis name."""
    if type(name) is not str or not name:
        msg = "An execution axis name must be a non-empty string."
        raise TypeError(msg)


def _fail_if_width_policy_invalid(
    *, name: str, extent: int, minimum_width: int, alignment: int
) -> None:
    """Require a width floor and an alignment the axis extent can actually serve.

    A non-positive extent is not this check's business: the planner seam refuses
    such an axis by itself, and comparing a floor against it would report the floor
    for a declaration whose extent is what is wrong.
    """
    if type(minimum_width) is not int or minimum_width < 1:
        msg = f"Execution axis {name!r} minimum_width must be a positive int."
        raise ExecutionPlanningError(msg)
    if type(alignment) is not int or alignment < 1:
        msg = f"Execution axis {name!r} alignment must be a positive int."
        raise ExecutionPlanningError(msg)
    if extent >= 1 and minimum_width > extent:
        msg = (
            f"Execution axis {name!r} minimum_width {minimum_width} exceeds its "
            f"extent {extent}."
        )
        raise ExecutionPlanningError(msg)


def _validate_reduced_axis(
    *,
    axis: ReducedAxis,
    arguments: CoreArguments,
) -> None:
    """Fail closed for product declarations outside the supported contract."""
    _validate_coordinate_declaration(axis=axis)
    if axis.canonical_order != "c":
        msg = f"Reduced axis {axis.name!r} canonical order must be 'c'."
        raise ValueError(msg)
    _validate_reduction_declaration(axis=axis)
    for coordinate_name, coordinate_extent in zip(
        axis.coordinate_names, axis.coordinate_extents, strict=True
    ):
        _validate_coordinate_argument(
            axis_name=axis.name,
            coordinate_name=coordinate_name,
            coordinate_extent=coordinate_extent,
            arguments=arguments,
        )


def _validate_coordinate_declaration(*, axis: ReducedAxis) -> None:
    """Validate the names, extents, and global identities of one product."""
    if len(axis.coordinate_names) != len(axis.coordinate_extents):
        msg = (
            f"Reduced axis {axis.name!r} coordinate names and extents must "
            "have the same length."
        )
        raise ValueError(msg)
    if len(axis.coordinate_names) != len(set(axis.coordinate_names)):
        msg = (
            f"Reduced axis {axis.name!r} has duplicate coordinate names: "
            f"{axis.coordinate_names!r}."
        )
        raise ValueError(msg)
    if any(
        isinstance(extent, bool) or not isinstance(extent, int)
        for extent in axis.coordinate_extents
    ):
        msg = f"Reduced axis {axis.name!r} coordinate extents must be integers."
        raise TypeError(msg)
    if any(extent <= 0 for extent in axis.coordinate_extents):
        msg = f"Reduced axis {axis.name!r} coordinate extents must be positive."
        raise ValueError(msg)
    if axis.extent > _INT32_MAX:
        msg = (
            f"Reduced axis {axis.name!r} exceeds the int32 global action "
            f"identity range: {axis.extent}."
        )
        raise ValueError(msg)


def _validate_reduction_declaration(*, axis: ReducedAxis) -> None:
    """Require a stable, hashable key and a declared exactness for the reduction."""
    if not isinstance(axis.reduction, ReductionDeclaration):
        msg = (
            f"Reduced axis {axis.name!r} reduction must expose a stable "
            "semantic_key and a declared exactness."
        )
        raise TypeError(msg)
    try:
        hash(axis.reduction.semantic_key)
    except TypeError as exc:
        msg = f"Reduced axis {axis.name!r} reduction semantic_key must be hashable."
        raise TypeError(msg) from exc


def _validate_axis_width_keyword(
    *,
    axis: ReducedAxis | TiledOutputAxis,
    arguments: CoreArguments,
) -> None:
    """Keep the planner-owned width distinct from dynamic arguments."""
    if not axis.width_keyword:
        msg = f"Execution axis {axis.name!r} must declare a width keyword."
        raise ValueError(msg)
    if axis.width_keyword in arguments:
        msg = (
            f"Execution axis {axis.name!r} width keyword "
            f"{axis.width_keyword!r} is already present in dynamic arguments."
        )
        raise ValueError(msg)


def _validate_tile_width(*, axis: ReducedAxis | TiledOutputAxis, width: int) -> int:
    """Validate one planner-selected width against its declared product."""
    if isinstance(width, bool) or not isinstance(width, int):
        msg = f"Tile width for axis {axis.name!r} must be an integer."
        raise TypeError(msg)
    if width <= 0:
        msg = f"Tile width for axis {axis.name!r} must be positive."
        raise ValueError(msg)
    if width > axis.extent:
        msg = (
            f"Tile width {width} for axis {axis.name!r} exceeds its product "
            f"extent {axis.extent}."
        )
        raise ValueError(msg)
    return width


def _validate_coordinate_argument(
    *,
    axis_name: str,
    coordinate_name: ActionName,
    coordinate_extent: int,
    arguments: CoreArguments,
) -> None:
    """Tie one declared coordinate to the exact dynamic lowering grid."""
    if coordinate_name not in arguments:
        msg = (
            f"Reduced axis {axis_name!r} coordinate {coordinate_name!r} is "
            "missing from the program arguments."
        )
        raise ValueError(msg)
    coordinate = arguments[coordinate_name]
    shape = getattr(coordinate, "shape", None)
    if shape is None or len(shape) != 1:
        msg = (
            f"Reduced axis {axis_name!r} coordinate {coordinate_name!r} must "
            "be one-dimensional."
        )
        raise ValueError(msg)
    if shape[0] == 0:
        msg = (
            f"Reduced axis {axis_name!r} coordinate {coordinate_name!r} must "
            "be non-empty."
        )
        raise ValueError(msg)
    if shape[0] != coordinate_extent:
        msg = (
            f"Reduced axis {axis_name!r} coordinate {coordinate_name!r} has "
            f"extent {shape[0]}, but the declaration says {coordinate_extent}."
        )
        raise ValueError(msg)


def _validate_width_keyword(
    *, signature: inspect.Signature, axis: ReducedAxis | TiledOutputAxis
) -> None:
    """Require the raw core to accept the planner's static width binding."""
    parameter = signature.parameters.get(axis.width_keyword)
    accepts_kwargs = any(
        item.kind is inspect.Parameter.VAR_KEYWORD
        for item in signature.parameters.values()
    )
    if parameter is None and not accepts_kwargs:
        msg = (
            f"Execution axis {axis.name!r} width keyword "
            f"{axis.width_keyword!r} is not accepted by the core function."
        )
        raise TypeError(msg)
    if parameter is not None and parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
        msg = (
            f"Execution axis {axis.name!r} width keyword "
            f"{axis.width_keyword!r} must be accepted as a keyword by the core "
            "function."
        )
        raise TypeError(msg)
