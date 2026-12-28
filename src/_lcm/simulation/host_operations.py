"""Profile exact pure forward operations against current owned device payloads.

Two entry paths share one executable cache:

- `dispatch` / `prepare_abstract` accept only module-level pure functions with
  immutable static bindings, so a process-wide instance never retains a closure or
  the values it captured.
- `admit_producer` accepts any pure callable, closures included, keyed by the
  callable's identity. An executable is determined by its callable (its code and
  captured values), the trace settings and the abstract operands, so this reuse is
  exact under JAX's purity contract; the owning instance's lifetime bounds what it
  retains.

The cache owns abstract signatures and executable code; argument arrays and
live-footprint providers belong to the calling simulation unit. No compiler options
are supplied.
"""

import dataclasses
import inspect
import itertools
import operator
import struct
import threading
from collections.abc import Callable, Hashable, Mapping
from concurrent.futures import Future
from functools import cache, partial
from types import FunctionType
from typing import cast

import jax
import numpy as np

from _lcm.current_iid import CurrentIIDDrawPlan, CurrentIIDPlan
from _lcm.engine import Regime, SimulationPhase
from _lcm.execution.core_program import CoreArguments
from _lcm.execution.workspace_planning import (
    CompilerMemoryReservation,
    compiler_memory_reservation,
    plan_axis_free_workspace,
)
from _lcm.post_decision_bound import PostDecisionBoundSpec
from _lcm.shock_registry import ShockBinding
from _lcm.simulation.operand_placement import (
    agent_operand_sharding,
    place_simulation_arguments,
)
from _lcm.simulation.program_types import SimulationPrograms
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    require_transfer_headroom,
    resident_bytes_by_device,
    union_buffer_footprints,
)
from _lcm.simulation.value_placement import simulation_value_sharding
from _lcm.solution.backward_induction import CompilationWave, _lowering_key
from _lcm.transition_plans import TargetTransitionPlan
from _lcm.typing import (
    ArgumentTree,
    ConstraintFunction,
    EconFunction,
    HostArray,
    PytreeValue,
    RegimeTransitionFunction,
    ShapeDtypePytree,
    TransitionFunction,
)
from lcm._solver_api.shared_cache import SharedCache
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import ReferenceName, RegimeName, ValueND

type StaticArgument = bool | int | float | str | tuple[StaticArgument, ...] | None

# One leaf of a placed operand: an array, a host array or scalar, or the shape and
# dtype of a leaf that is already abstract.
type _OperandLeaf = (
    ValueND | HostArray | np.generic | jax.ShapeDtypeStruct | bool | int | float
)

# A model-owned input a `built` composer reads: a regime name, or one of the
# regime's function, constraint, transition or current-draw plan and schema.
type _BuilderInput = (
    CurrentIIDDrawPlan
    | Callable[..., PytreeValue]
    | bool
    | int
    | RegimeName
    | RegimeTransitionFunction
    | tuple[ReferenceName, ...]
    | tuple[Callable[..., PytreeValue], ...]
    | tuple[int, ...]
    | tuple[tuple[str, jax.tree_util.PyTreeDef, int], ...]
    | tuple[PostDecisionBoundSpec, ...]
    | CurrentIIDPlan
    | frozendict[
        str,
        EconFunction
        | ConstraintFunction
        | TransitionFunction
        | TargetTransitionPlan
        | ShockBinding,
    ]
    | None
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ProfiledOperation:
    """One executable and its complete compiler accounting, without admission."""

    executable: jax.stages.Compiled
    memory: CompilerMemoryReservation
    """Complete compiler records, retaining raw peaks and computed reservations."""

    @property
    def peak_bytes(self) -> int:
        """Preserve the actual compiler peak independently of allocated storage."""
        return self.memory.peak_bytes

    @property
    def reservation_bytes(self) -> int:
        """Return the represented requirement used for budget admission."""
        return self.memory.reservation_bytes


def same_value[T](value: T) -> T:
    """Return `value`; the builder of a cache entry that is already made."""
    return value


def store_entry[K, V](*, cache: SharedCache[K, V], key: K, value: V) -> None:
    """Store `value` under `key`, replacing any other entry."""
    cache.get_or_build(
        key=key, build=partial(same_value, value), accept=partial(operator.is_, value)
    )


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class ProfiledSimulationOperations:
    """Reuse compiled pure operations while admitting every call independently."""

    _cache: SharedCache[Hashable, _ProfiledOperation] = dataclasses.field(
        default_factory=SharedCache, init=False, repr=False
    )
    _in_flight: SharedCache[Hashable, Future[_ProfiledOperation]] = dataclasses.field(
        default_factory=SharedCache, init=False, repr=False
    )
    _builds: SharedCache[Hashable, Callable[..., PytreeValue]] = dataclasses.field(
        default_factory=SharedCache, init=False, repr=False
    )
    """Callables composed by `built`, keyed by builder and input identities."""
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock, repr=False)
    """Makes a lookup and the registration of a compilation one step; the caches
    replace their own snapshots, and readers take one without it."""

    @property
    def cache(self) -> frozendict[Hashable, _ProfiledOperation]:
        """The compiled operations published so far."""
        return self._cache.entries

    def dispatch(
        self,
        *,
        function: Callable[..., PytreeValue],
        arguments: frozendict[ReferenceName, PytreeValue],
        agent_arg_names: tuple[ReferenceName, ...],
        devices: tuple[jax.Device, ...],
        live_footprint: Callable[[], DeviceBufferFootprint],
        budget_devices: tuple[jax.Device, ...],
        budget_bytes: int,
        static_arguments: frozendict[str, StaticArgument] = frozendict({}),
        agent_outputs: bool = False,
    ) -> PytreeValue:
        """Place once, inspect current residency, and execute the admitted code."""
        static = _validated_static_arguments(
            function=function,
            arguments=arguments,
            static_arguments=static_arguments,
            agent_outputs=agent_outputs,
        )
        if not devices or not set(devices).issubset(budget_devices):
            raise ExecutionPlanningError(
                "The operation budget omits executing devices."
            )
        # The operand tree is measured once and charged twice: the placement
        # headroom check and this dispatch's admission use the identical spans,
        # so the `unsafe_buffer_pointer` barrier over the operands is not repeated.
        argument_footprint = measure_buffer_footprint(tree=arguments)
        placed = place_simulation_arguments(
            arguments=arguments,
            agent_arg_names=agent_arg_names,
            value_reads=(),
            devices=devices,
            budget_bytes=budget_bytes,
            live_footprint=live_footprint(),
            argument_footprint=argument_footprint,
            budget_devices=budget_devices,
        )
        argument_buffers = measure_buffer_footprint(tree=placed)
        live = union_buffer_footprints(
            footprints=(live_footprint(), argument_footprint, argument_buffers),
            devices=budget_devices,
        )
        require_transfer_headroom(
            live=live,
            destination_bytes=frozendict({}),
            scratch_bytes=frozendict({}),
            budget_bytes=budget_bytes,
            devices=budget_devices,
        )
        external = resident_bytes_by_device(
            live=live, arguments=argument_buffers, devices=devices
        )
        abstract = jax.tree.map(_abstract_operand, placed)
        key = _operation_key(
            function=function,
            arguments=abstract,
            static_arguments=static,
            agent_outputs=agent_outputs,
            devices=devices,
        )
        plan = plan_axis_free_workspace(
            compile_candidate=partial(
                self.compile_candidate,
                key=key,
                function=function,
                arguments=abstract,
                static_arguments=static,
                output_sharding=(
                    agent_operand_sharding(devices=devices) if agent_outputs else None
                ),
            ),
            budget_bytes=budget_bytes,
            resident_bytes=max(external.values()),
            memory_for=_operation_memory,
        )
        result = plan.compiled.executable(**placed)
        jax.block_until_ready(result)
        return result

    def prepare_abstract(
        self,
        *,
        function: Callable[..., PytreeValue],
        arguments: CoreArguments,
        agent_arg_names: tuple[ReferenceName, ...],
        devices: tuple[jax.Device, ...],
        static_arguments: frozendict[str, StaticArgument] = frozendict({}),
        agent_outputs: bool = False,
    ) -> _ProfiledOperation:
        """Profile already-placed shape descriptors without allocating or admitting.

        Each operand must declare its exact required layout. Concrete inputs are
        refused; shared containers are canonicalized exactly as at dispatch. Only
        executable code and its complete compiler accounting enter the shared cache.
        """
        key, abstract, static, output_sharding = _abstract_operation(
            function=function,
            arguments=arguments,
            agent_arg_names=agent_arg_names,
            devices=devices,
            static_arguments=static_arguments,
            agent_outputs=agent_outputs,
        )
        return self.compile_candidate(
            key=key,
            function=function,
            arguments=abstract,
            static_arguments=static,
            output_sharding=output_sharding,
        )

    def lower_abstract(
        self,
        *,
        function: Callable[..., PytreeValue],
        arguments: CoreArguments,
        agent_arg_names: tuple[ReferenceName, ...],
        devices: tuple[jax.Device, ...],
        wave: CompilationWave,
        label: str,
    ) -> tuple[CompilationWave, ShapeDtypePytree]:
        """Lower placed shape descriptors into `wave`; return compiled descriptors.

        The wave compiles the operation off the calling thread and publishes its
        executable and compiler accounting to the shared cache when it closes. An
        operation already in the cache is not lowered again; the wave's `admit`
        still sees its memory report. The call waits for
        the compile, so the descriptors carry the shardings the compiler chose.

        Returns:
            The wave with the operation added, and its output descriptors.
        """
        key, abstract, static, output_sharding = _abstract_operation(
            function=function,
            arguments=arguments,
            agent_arg_names=agent_arg_names,
            devices=devices,
            static_arguments=frozendict({}),
            agent_outputs=False,
        )
        cached = self._cache.get(key)
        if cached is not None:
            if wave.admit is not None:
                wave.admit(name=label, memory=cached.memory)
            return wave, cached.executable.out_info
        return wave.lower(
            lowering_key=key,
            label=label,
            lower=partial(
                _lower_operation,
                function=function,
                arguments=abstract,
                static_arguments=static,
                output_sharding=output_sharding,
            ),
            read_memory=partial(compiler_memory_reservation, widths=frozendict({})),
            publish=partial(self._publish, key=key),
            wait=True,
        )

    def admit_producer(
        self,
        *,
        function: Callable[..., PytreeValue],
        arguments: frozendict[ReferenceName, ShapeDtypePytree],
        devices: tuple[jax.Device, ...],
        output_sharding: jax.sharding.Sharding | None,
        budget_bytes: int,
        resident_bytes: int,
    ) -> jax.stages.Compiled:
        """Admit one producer over placed abstract operands and return its code.

        Admission runs on every call; only the executable and its compiler
        accounting are reused for the same program, operands and placement.
        """
        static = frozendict({})
        key = _producer_key(
            function=function,
            arguments=arguments,
            devices=devices,
            output_sharding=output_sharding,
        )
        plan = plan_axis_free_workspace(
            compile_candidate=partial(
                self.compile_candidate,
                key=key,
                function=function,
                arguments=arguments,
                static_arguments=static,
                output_sharding=output_sharding,
            ),
            budget_bytes=budget_bytes,
            resident_bytes=resident_bytes,
            memory_for=_operation_memory,
        )
        return plan.compiled.executable

    def prepare_producer(
        self,
        *,
        function: Callable[..., PytreeValue],
        arguments: frozendict[ReferenceName, ShapeDtypePytree],
        devices: tuple[jax.Device, ...],
        output_sharding: jax.sharding.Sharding | None = None,
    ) -> _ProfiledOperation:
        """Profile a producer over placed abstract operands without admitting it.

        The executable is cached under the key `admit_producer` dispatches, so a
        profiled producer is not compiled again when it runs.
        """
        return self.compile_candidate(
            key=_producer_key(
                function=function,
                arguments=arguments,
                devices=devices,
                output_sharding=output_sharding,
            ),
            function=function,
            arguments=arguments,
            static_arguments=frozendict({}),
            output_sharding=output_sharding,
        )

    def built[T: Callable[..., PytreeValue]](
        self, *, builder: Callable[..., T], **inputs: _BuilderInput
    ) -> T:
        """Return the callable `builder` composes from these input objects.

        Inputs are identified by typed value where they have one and by object
        identity otherwise, so the same model-owned inputs return the same
        callable and its executables stay reusable. Every input the builder reads
        must be named, and identity stands for content only because a Model's
        regime mappings cannot change after the Model is built: they are
        `frozendict`s.
        """
        key = (
            builder,
            frozendict(
                {name: _bound_identity(value) for name, value in inputs.items()}
            ),
        )
        built = self._builds.get(key)
        if built is not None:
            return cast("T", built)
        composed = builder(**inputs)
        return cast(
            "T", self._builds.get_or_build(key=key, build=partial(same_value, composed))
        )

    def compile_candidate(
        self,
        *,
        key: Hashable,
        function: Callable[..., PytreeValue],
        arguments: frozendict[ReferenceName, ShapeDtypePytree],
        static_arguments: frozendict[ReferenceName, StaticArgument],
        output_sharding: jax.sharding.Sharding | None = None,
    ) -> _ProfiledOperation:
        """Compile an abstract signature once, without holding the cache lock."""
        with self.lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached
            future = self._in_flight.get(key)
            owns_compilation = future is None
            if future is None:
                future = Future()
                store_entry(cache=self._in_flight, key=key, value=future)
        if not owns_compilation:
            return future.result()
        try:
            executable = _lower_operation(
                function=function,
                arguments=arguments,
                static_arguments=static_arguments,
                output_sharding=output_sharding,
            ).compile()
            compiled = _ProfiledOperation(
                executable=executable,
                memory=compiler_memory_reservation(
                    compiled=executable, widths=frozendict({})
                ),
            )
        except BaseException as error:
            with self.lock:
                self._in_flight.discard(selected=partial(operator.eq, key))
                future.set_exception(error)
            raise
        with self.lock:
            store_entry(cache=self._cache, key=key, value=compiled)
            self._in_flight.discard(selected=partial(operator.eq, key))
            future.set_result(compiled)
        return compiled

    def _publish(
        self,
        *,
        executable: jax.stages.Compiled,
        memory: CompilerMemoryReservation,
        key: Hashable,
    ) -> None:
        """Cache an executable compiled by a wave, and its report, under its key."""
        compiled = _ProfiledOperation(executable=executable, memory=memory)
        self._cache.get_or_build(key=key, build=partial(same_value, compiled))


@dataclasses.dataclass(frozen=True, kw_only=True)
class _OperationCompiler:
    """Transient planner callback holding abstract operands and immutable metadata."""

    owner: ProfiledSimulationOperations
    key: Hashable
    function: Callable[..., PytreeValue]
    arguments: frozendict[ReferenceName, ShapeDtypePytree]
    static_arguments: frozendict[ReferenceName, StaticArgument]
    output_sharding: jax.sharding.Sharding | None

    def __call__(self, widths: frozendict[str, int]) -> _ProfiledOperation:
        """Compile the single, axis-free host operation."""
        if widths:
            raise ExecutionPlanningError(
                "A pure host operation declares no width axes."
            )
        return self.owner.compile_candidate(
            key=self.key,
            function=self.function,
            arguments=self.arguments,
            static_arguments=self.static_arguments,
            output_sharding=self.output_sharding,
        )


def _abstract_operation(
    *,
    function: Callable[..., PytreeValue],
    arguments: CoreArguments,
    agent_arg_names: tuple[ReferenceName, ...],
    devices: tuple[jax.Device, ...],
    static_arguments: frozendict[str, StaticArgument],
    agent_outputs: bool,
) -> tuple[
    Hashable,
    frozendict[ReferenceName, ShapeDtypePytree],
    frozendict[ReferenceName, StaticArgument],
    jax.sharding.Sharding | None,
]:
    """Canonicalize one operation's placed descriptors and derive its cache key.

    Returns:
        The cache key, the abstract operands, the validated static bindings and
        the output sharding.

    """
    static = _validated_static_arguments(
        function=function,
        arguments=arguments,
        static_arguments=static_arguments,
        agent_outputs=agent_outputs,
    )
    agent = agent_operand_sharding(devices=devices)
    shared = simulation_value_sharding(stored_sharding=agent, devices=devices)
    abstract = frozendict(
        {
            name: _abstract_operation_tree(
                tree=value,
                required=agent if name in agent_arg_names else shared,
            )
            for name, value in arguments.items()
        }
    )
    key = _operation_key(
        function=function,
        arguments=abstract,
        static_arguments=static,
        agent_outputs=agent_outputs,
        devices=devices,
    )
    return key, abstract, static, agent if agent_outputs else None


def _lower_operation(
    *,
    function: Callable[..., PytreeValue],
    arguments: frozendict[ReferenceName, ShapeDtypePytree],
    static_arguments: frozendict[ReferenceName, StaticArgument],
    output_sharding: jax.sharding.Sharding | None,
) -> jax.stages.Lowered:
    """Trace and lower one pure operation over abstract operands."""
    # Bind only validated immutable metadata. A fresh callable also keeps JAX's
    # own static-argument cache from conflating signed float zeros.
    bound = partial(function, **static_arguments)
    # Residency excludes arguments charged by the compiler reservation. Keep
    # shape-only inputs in that report while their callers own them.
    jitted = (
        jax.jit(bound, keep_unused=True)
        if output_sharding is None
        else jax.jit(bound, keep_unused=True, out_shardings=output_sharding)
    )
    return jitted.lower(**arguments)


def _abstract_operand(value: _OperandLeaf) -> jax.ShapeDtypeStruct | _OperandLeaf:
    """Preserve exact placed shape, weak type and ordered device layout."""
    if isinstance(value, jax.Array):
        return jax.ShapeDtypeStruct(
            value.shape,
            value.dtype,
            sharding=value.sharding,
            weak_type=getattr(value, "weak_type", False),
        )
    return value


@cache
def _validated_operation_function(
    function: Callable[..., PytreeValue],
) -> Callable[..., PytreeValue]:
    """Validate a profiled operation's function identity once at registration.

    Only module-level functions qualify: this entry path backs process-wide
    caches, and a closure would pin its captured values there for the life of the
    process. `inspect.unwrap`, the module-level/closure/qualname checks and the
    default values below depend only on the function object, never on a call's current
    arguments; they cannot change between calls with the same `function`. Cache
    them per function so a warm dispatch does no re-inspection, while every
    value-dependent check in `_validated_static_arguments` stays on the per-call
    path below.
    """
    original = inspect.unwrap(function)
    if (
        not isinstance(original, FunctionType)
        or original.__closure__
        or "<locals>" in original.__qualname__
    ):
        raise ExecutionPlanningError(
            "Profiled simulation operations require module-level pure functions."
        )
    for default in itertools.chain(
        original.__defaults__ or (), (original.__kwdefaults__ or {}).values()
    ):
        _static_identity(default)
    return function


def _validated_static_arguments(
    *,
    function: Callable[..., PytreeValue],
    arguments: CoreArguments,
    static_arguments: frozendict[str, StaticArgument],
    agent_outputs: bool,
) -> frozendict[ReferenceName, StaticArgument]:
    """Use one pure-function and immutable-binding contract for both entry paths."""
    if type(agent_outputs) is not bool:
        raise ExecutionPlanningError("Agent-output metadata must be a bool.")
    _validated_operation_function(function)
    if any(type(name) is not str for name in (*arguments, *static_arguments)):
        raise ExecutionPlanningError("Operation argument names must be strings.")
    for value in static_arguments.values():
        _static_identity(value)
    if arguments.keys() & static_arguments.keys():
        raise ExecutionPlanningError("Dynamic and static operation arguments overlap.")
    return static_arguments


def _operation_key(
    *,
    function: Callable[..., PytreeValue],
    arguments: frozendict[ReferenceName, ShapeDtypePytree],
    static_arguments: frozendict[ReferenceName, StaticArgument],
    agent_outputs: bool,
    devices: tuple[jax.Device, ...],
    output_sharding: jax.sharding.Sharding | None = None,
) -> Hashable:
    """Identify the same abstract executable at preparation and concrete dispatch."""
    return _lowering_key(
        program_identity=_program_identity(function),
        arguments=arguments,
        specialization_key=frozendict(
            {name: _static_identity(value) for name, value in static_arguments.items()}
        ),
        layout_key=("simulation_host_operation", agent_outputs, output_sharding),
        placement_key=devices,
    )


def _producer_key(
    *,
    function: Callable[..., PytreeValue],
    arguments: frozendict[ReferenceName, ShapeDtypePytree],
    devices: tuple[jax.Device, ...],
    output_sharding: jax.sharding.Sharding | None,
) -> Hashable:
    """Identify a producer's executable at profiling and at admission."""
    return _operation_key(
        function=function,
        arguments=arguments,
        static_arguments=frozendict({}),
        agent_outputs=False,
        devices=devices,
        output_sharding=output_sharding,
    )


def _program_identity(function: Callable[..., PytreeValue]) -> Hashable:
    """Identify a callable, resolving a `functools.partial` to its bound values.

    Equal bound values give equal identities, so a partial rebuilt per call from
    the same function and values reuses one executable. Only an exact
    `functools.partial` is resolved, keeping positional values and keyword
    insertion order, which the function can observe. Any other callable, a
    partial subclass or a `functools.wraps` wrapper included, is its own identity.
    """
    if type(function) is not partial:
        return _bound_identity(function)
    return (
        partial,
        # A partial dispatched here wraps an operation body like any other.
        _program_identity(cast("Callable[..., PytreeValue]", function.func)),
        tuple(_bound_identity(value) for value in function.args),
        tuple(
            (name, _bound_identity(value))
            for name, value in function.keywords.items()  # noqa: MOR002 - keyword insertion order is observable by the wrapped function, as the docstring states
        ),
    )


@dataclasses.dataclass(frozen=True, eq=False)
class HeldProducer:
    """Compare a producer by its program identity while holding it alive.

    A jitted function takes it as a static argument, so a partial rebuilt per call
    from the same function and values reuses one executable.
    """

    function: Callable[..., PytreeValue]

    def __eq__(self, other: object) -> bool:
        """Equal to a holder of a producer with the same program identity."""
        return type(other) is HeldProducer and _program_identity(
            other.function
        ) == _program_identity(self.function)

    def __hash__(self) -> int:
        """Hash the producer's program identity."""
        return hash(_program_identity(self.function))


def _bound_identity(value: object) -> Hashable:  # noqa: PAN001 - any value a dispatched partial binds; one without a typed value is held by identity
    """Identify a bound value by typed value, else by the object it is.

    A regime is identified by its contents except the program executor, so the
    executor-bound copy simulation dispatches keys the model regime's
    executable. A tuple is identified item by item, and a pytree structure by its
    value.
    """
    if type(value) is tuple:
        return (tuple, tuple(_bound_identity(item) for item in value))
    if isinstance(value, jax.tree_util.PyTreeDef):
        return (jax.tree_util.PyTreeDef, value)
    try:
        return _static_identity(value)
    except ExecutionPlanningError:
        if isinstance(value, Regime):
            return _regime_identity(value)
        return _HeldObject(value)


def _regime_identity(regime: Regime) -> Hashable:
    """Hold every field of a regime but its programs' executor, by identity.

    Rebinding the executor shallow-copies the regime, its simulation phase and
    its programs; every other field is the same object, so the copies compare
    equal, while a copy that changes any other field does not.
    """
    simulation = regime.simulation
    return (
        Regime,
        _held_fields(owner=regime, skip="simulation"),
        _held_fields(owner=simulation, skip="programs"),
        _held_fields(owner=simulation.programs, skip="executor"),
    )


def _held_fields(
    *, owner: Regime | SimulationPhase | SimulationPrograms, skip: str
) -> tuple[_HeldObject, ...]:
    """Hold each dataclass field of `owner` but `skip`, by identity."""
    return tuple(
        _HeldObject(getattr(owner, field.name))
        for field in dataclasses.fields(owner)
        if field.name != skip
    )


@dataclasses.dataclass(frozen=True, eq=False)
class _HeldObject:
    """Compare one object by identity while holding it alive in a cache key.

    Holding the object keeps its `id` from being reused by another object for as
    long as the key exists.
    """

    value: object  # noqa: PAN001 - any value a dispatched partial binds, held by identity

    def __eq__(self, other: object) -> bool:
        """Equal only to a holder of the very same object."""
        return type(other) is _HeldObject and other.value is self.value

    def __hash__(self) -> int:
        """Hash the held object's identity."""
        return id(self.value)


def _abstract_operation_tree(
    *, tree: ArgumentTree, required: jax.sharding.Sharding
) -> ShapeDtypePytree:
    """Mirror placed containers while verifying every abstract leaf's layout."""
    if isinstance(tree, Mapping):
        return frozendict(
            {
                name: _abstract_operation_tree(tree=value, required=required)
                for name, value in tree.items()
            }
        )
    if isinstance(tree, tuple):
        return tuple(
            _abstract_operation_tree(tree=value, required=required) for value in tree
        )
    if dataclasses.is_dataclass(tree) and not isinstance(tree, type):
        return dataclasses.replace(
            tree,
            **{
                field.name: _abstract_operation_tree(
                    tree=getattr(tree, field.name), required=required
                )
                for field in dataclasses.fields(tree)
                if field.init
            },
        )
    if not isinstance(tree, jax.ShapeDtypeStruct):
        raise ExecutionPlanningError(
            "Abstract operation operands must be shape descriptors."
        )
    if tree.sharding != required:
        raise ExecutionPlanningError(
            "Abstract operation operand has the wrong required sharding."
        )
    return tree


def _static_identity(value: object) -> Hashable:  # noqa: PAN001 - classifies any bound value or function default; a non-static one raises the error its callers rely on
    """Refuse owners and distinguish equal scalar values with different types."""
    if type(value) is float:
        return (float, struct.pack("!d", value))
    if value is None or type(value) in (bool, int, str):
        return (type(value), value)
    if type(value) is tuple:
        return (tuple, tuple(_static_identity(item) for item in value))
    raise ExecutionPlanningError(
        "Operation static arguments must be immutable scalars or tuples of scalars."
    )


def _operation_memory(compiled: _ProfiledOperation) -> CompilerMemoryReservation:
    """Return the exact executable's complete cached memory accounting."""
    return compiled.memory
