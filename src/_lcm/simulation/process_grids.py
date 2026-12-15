"""Admit runtime process supports with exact eager arithmetic.

Normal endpoint arithmetic retains its separate rounded stages because exact support
coordinates enter durable solution fingerprints. Composite supports replay their
top-level eager JAXPR stages through the same admitted operation boundary. Call-owned
bindings, temporary arrays, and grids never enter the code cache.
"""

from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from functools import cache, partial
from typing import TYPE_CHECKING, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import (
    DropVar,
    Jaxpr,
    JaxprEqn,
    Var,
    check_jaxpr,
)
from jax.extend.core import (
    Literal as JaxprLiteral,
)
from jax.typing import DTypeLike

from _lcm.dtypes import canonical_float_dtype
from _lcm.processes.ar1_on_nodes import _TauchenOnNodesProcess
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.simulation.agent_groups import read_only
from _lcm.simulation.eager_stages import run_eager_stage
from _lcm.simulation.host_operations import (
    ProfiledSimulationOperations,
    StaticArgument,
)
from _lcm.simulation.operand_placement import place_simulation_arguments
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    union_buffer_footprints,
)
from _lcm.typing import HostArray, ReadOnlyHostArray, read_only_host_array
from _lcm.utils.containers import unique_in_order
from lcm.exceptions import ExecutionPlanningError
from lcm.processes import (
    LogNormalIIDProcess,
    NormalIIDProcess,
    NormalMixtureIIDProcess,
    RouwenhorstAR1Process,
    TauchenAR1Process,
    TauchenNormalMixtureAR1Process,
    UniformIIDProcess,
)
from lcm.typing import (
    Float1D,
    ParameterName,
    ReferenceName,
    ScalarFloat,
    ValueND,
)

# A numerical process operand: a runtime parameter, a fixed host scalar or array,
# a constant captured by the traced support graph, or a completed stage's output.
type ProcessValue = ValueND | HostArray | np.generic | int | float | complex
# A process operand a recipe stores; a host array is a read-only view.
type _StoredProcessValue = (
    ValueND | ReadOnlyHostArray | np.generic | int | float | complex
)

# A support's identity: the process, sharding, operand ids or bytes and weak-type
# flags. Each set of named operands compares independently of insertion order.
type _SupportKey = tuple[Hashable, ...]

# The canonical content of one operand: dtype string, shape and raw bytes.
type _OperandBytes = tuple[str, tuple[int, ...], bytes]

# Each fixed process field's name and content, `None` when unset.
type _FixedIdentity = tuple[tuple[ParameterName, _OperandBytes | None], ...]

# A JAXPR atom's static array contract: shape, dtype string and weak type.
type _AvalSchema = tuple[tuple[int, ...], str, bool]

# A JAXPR atom, named by its binder index or literal content rather than spelling.
type _AtomSchema = (
    tuple[Literal["literal"], _AvalSchema, _OperandBytes]
    | tuple[Literal["drop"], _AvalSchema]
    | tuple[Literal["variable"], int, _AvalSchema]
)

if TYPE_CHECKING:
    # A nested graph's schema, held by an equation's static parameters.
    type _NestedJaxprSchema = _JaxprSchema
else:
    # The schemas recurse through nested graphs; the claw checks the outer levels
    # and leaves the nested schema to ty.
    type _NestedJaxprSchema = object

# One primitive: name, input and output atoms, effects and static parameters.
type _EquationSchema = tuple[
    str,
    tuple[_AtomSchema, ...],
    tuple[_AtomSchema, ...],
    frozenset[str],
    frozendict[str, _NestedJaxprSchema | str],
]

# A graph: constant and input avals, effects, equations and outputs.
type _JaxprSchema = tuple[
    tuple[_AvalSchema, ...],
    tuple[_AvalSchema, ...],
    frozenset[str],
    tuple[_EquationSchema, ...],
    tuple[_AtomSchema, ...],
]

type _GridStage = Literal[
    "uniform",
    "multiply",
    "subtract",
    "add",
    "normal",
    "mul",
    "sub",
    "div",
    "neg",
    "integer_pow",
    "sqrt",
    "exp",
    "jit",
    "convert_element_type",
]

_STAGED_PROCESS_TYPES = (
    LogNormalIIDProcess,
    NormalMixtureIIDProcess,
    TauchenAR1Process,
    _TauchenOnNodesProcess,
    RouwenhorstAR1Process,
    TauchenNormalMixtureAR1Process,
)
_PROCESS_STAGE_ARITIES = frozendict(
    {
        "mul": 2,
        "sub": 2,
        "add": 2,
        "div": 2,
        "neg": 1,
        "integer_pow": 1,
        "sqrt": 1,
        "exp": 1,
        "jit": 2,
        "convert_element_type": 1,
    }
)

_UNIFORM_GRID_OPERATIONS = ProfiledSimulationOperations()


def _shared_uniform_operations() -> ProfiledSimulationOperations:
    """Share only executable code and abstract numerical signatures."""
    return _UNIFORM_GRID_OPERATIONS


@dataclass(frozen=True, kw_only=True)
class _GridBinding:
    """Retain immutable operands so an identity key cannot name a recycled object."""

    parameters: frozendict[str, ScalarFloat]
    """Exact runtime operands held for this binding."""
    key: _SupportKey
    """Canonical support identity, independent of equivalent parameter copies."""


@dataclass(frozen=True, kw_only=True)
class _LiteralOperand:
    """One validated scalar or vector literal embedded in a traced stage."""

    value: _StoredProcessValue


type _ProcessOperand = int | _LiteralOperand


@dataclass(frozen=True, kw_only=True)
class _ProcessStage:
    """One immutable admitted stage extracted from a validated eager graph."""

    operation: _GridStage
    operands: tuple[_ProcessOperand, ...]
    n_points: int
    exponent: int
    dtype: str
    weak_type: bool


@dataclass(frozen=True, kw_only=True)
class _ProcessRecipe:
    """Validated producer dataflow, detached from the mutable traced JAXPR."""

    initial_values: tuple[_StoredProcessValue, ...]
    stages: tuple[_ProcessStage, ...]
    result: _ProcessOperand


@dataclass(kw_only=True)
class SimulationProcessGrids:
    """Keep admitted supports and exact bindings alive within one call."""

    live_footprint: Callable[[], DeviceBufferFootprint]
    """Observe all other currently owned entry buffers."""
    devices: tuple[jax.Device, ...]
    """Selected devices covered by the per-device budget."""
    budget_bytes: int
    """Per-device compiler peak and retained payload ceiling."""
    operations: ProfiledSimulationOperations = field(
        default_factory=_shared_uniform_operations
    )
    """Shared executable profiles that retain no concrete bindings."""
    grids: dict[_SupportKey, Float1D] = field(default_factory=dict)  # noqa: IMM001, IMM003 - cache: call-owned supports held through every entry, solve and forward consumer
    """Ready supports held through all entry, solve and forward consumers."""
    bindings: dict[_SupportKey, _GridBinding] = field(default_factory=dict)  # noqa: IMM001, IMM003 - cache: call-owned exact operand bindings for the identity lookup
    """Exact operand owners for the synchronization-free identity lookup."""
    sealed: bool = False
    """Whether every supported producer has completed entry admission."""
    temporary_roots: list[ValueND | frozendict[ParameterName, ValueND]] = field(  # noqa: IMM001 - ledger: operands and stages held until support publication
        default_factory=list  # noqa: IMM003 - ledger: operands and stages held until support publication
    )
    """Placed operands and completed stages held until support publication."""

    def supports(self, spec: _ContinuousStochasticProcess) -> bool:
        """Select every exact built-in runtime process support producer."""
        return (
            type(spec) is UniformIIDProcess
            or (type(spec) is NormalIIDProcess and not spec.gauss_hermite)
            or (type(spec) is NormalIIDProcess and spec.gauss_hermite)
            or type(spec) in _STAGED_PROCESS_TYPES
        )

    @property
    def array_roots(
        self,
    ) -> tuple[
        tuple[Float1D, ...],
        tuple[frozendict[str, ScalarFloat], ...],
        tuple[ValueND | frozendict[ParameterName, ValueND], ...],
    ]:
        """Expose every support and identity-binding owner to memory accounting."""
        return (
            tuple(self.grids.values()),  # noqa: MOR002 - buffer roots for memory accounting
            tuple(binding.parameters for binding in self.bindings.values()),  # noqa: MOR002 - residency counts buffers by identity
            tuple(self.temporary_roots),
        )

    def __call__(  # noqa: C901
        self,
        *,
        spec: _ContinuousStochasticProcess,
        parameters: frozendict[str, ScalarFloat],
        required: jax.sharding.Sharding,
    ) -> Float1D:
        """Admit a support once and reuse its exact coordinates for later reads.

        `parameters` contains only runtime operands. Fixed endpoint values are
        converted on the host before their first admitted device placement.
        """
        if not self.supports(spec):
            raise ExecutionPlanningError(
                "This process has no supported grid allocation profile."
            )
        binding_key = (
            spec,
            required,
            frozenset((name, id(value)) for name, value in parameters.items()),
        )
        if type(spec) is NormalIIDProcess and not spec.gauss_hermite:
            binding_key = (binding_key, _normal_fixed_identity(spec))
        elif type(spec) is not UniformIIDProcess:
            binding_key = (binding_key, _process_fixed_identity(spec))
        if type(spec) is _TauchenOnNodesProcess:
            binding_key = (binding_key, _supplied_node_identity(spec))
        binding = self.bindings.get(binding_key)
        if binding is not None:
            return self.grids[binding.key]
        complete = _complete_process_parameters(spec=spec, parameters=parameters)
        if type(spec) is UniformIIDProcess:
            complete = _uniform_parameters(spec=spec, parameters=parameters)
        elif type(spec) is NormalIIDProcess and not spec.gauss_hermite:
            complete = _normal_parameters(spec=spec, parameters=parameters)
        key = (
            spec.n_points,
            required,
            frozenset(
                (name, _parameter_bytes(value)) for name, value in complete.items()
            ),
        )
        if type(spec) is NormalIIDProcess and not spec.gauss_hermite:
            key = (
                NormalIIDProcess,
                key,
                frozenset(
                    (
                        name,
                        type(value) is float or getattr(value, "weak_type", False),
                    )
                    for name, value in complete.items()
                ),
            )
        elif type(spec) is not UniformIIDProcess:
            key = (
                type(spec),
                getattr(spec, "gauss_hermite", None),
                key,
                frozenset(
                    (name, _staged_parameter_is_weak(value))
                    for name, value in complete.items()
                ),
            )
        if type(spec) is _TauchenOnNodesProcess:
            key = (key, _supplied_node_identity(spec))
        if key not in self.grids:
            if self.sealed:
                raise ExecutionPlanningError(
                    "Process support changed after entry admission."
                )
            self.grids[key] = (
                self._produce_normal(
                    parameters=complete, n_points=spec.n_points, required=required
                )
                if type(spec) is NormalIIDProcess and not spec.gauss_hermite
                else self._produce(
                    parameters=complete, n_points=spec.n_points, required=required
                )
                if type(spec) is UniformIIDProcess
                else self._produce_staged(
                    spec=spec, parameters=complete, required=required
                )
            )
        self.bindings[binding_key] = _GridBinding(
            parameters=frozendict(parameters), key=key
        )
        return self.grids[key]

    def seal(self) -> None:
        """Require later consumers to reuse support admitted at entry."""
        self.sealed = True

    def close(self) -> None:
        """Release all call-owned support and identity bindings."""
        self.grids.clear()
        self.bindings.clear()
        self.temporary_roots.clear()

    def _produce_normal(
        self,
        *,
        parameters: frozendict[ParameterName, ProcessValue],
        n_points: int,
        required: jax.sharding.Sharding,
    ) -> Float1D:
        """Admit the five eager normal stages with cumulative temporary ownership."""
        execution_devices = tuple(
            device for device in self.devices if device in required.device_set
        )
        current = self.snapshot()
        # Placement uploads every numerical operand as a device array.
        placed = cast(  # noqa: IMM008 - the generic placement walk rebuilds the parameters frozendict as a frozendict
            "frozendict[ParameterName, ValueND]",
            place_simulation_arguments(
                arguments=parameters,
                agent_arg_names=(),
                value_reads=(),
                devices=execution_devices,
                budget_bytes=self.budget_bytes,
                live_footprint=current,
                budget_devices=unique_in_order(
                    (
                        *self.devices,
                        *current.devices,
                    )
                ),
            ),
        )
        self.temporary_roots.append(placed)
        try:
            endpoints: dict[ParameterName, ValueND] = {}
            for endpoint, stage in (("start", "subtract"), ("stop", "add")):
                offset = self._produce(
                    parameters=frozendict(
                        {"left": placed["n_std"], "right": placed["sigma"]}
                    ),
                    n_points=n_points,
                    required=required,
                    stage="multiply",
                )
                self.temporary_roots.append(offset)
                value = self._produce(
                    parameters=frozendict({"left": placed["mu"], "right": offset}),
                    n_points=n_points,
                    required=required,
                    stage=cast("_GridStage", stage),
                )
                self.temporary_roots.append(value)
                endpoints[endpoint] = value
            return self._produce(
                parameters=frozendict(endpoints),
                n_points=n_points,
                required=required,
                stage="normal",
            )
        finally:
            self.temporary_roots.clear()

    def _produce_staged(
        self,
        *,
        spec: _ContinuousStochasticProcess,
        parameters: frozendict[ParameterName, ProcessValue],
        required: jax.sharding.Sharding,
    ) -> Float1D:
        """Replay exact eager primitive boundaries through admitted operations."""
        parameter_names = spec._param_field_names  # noqa: SLF001
        parameter_values = tuple(parameters[name] for name in parameter_names)
        closed = _trace_process_jaxpr(
            spec=spec,
            parameter_names=parameter_names,
            parameter_values=parameter_values,
        )
        recipe = _validated_process_recipe(
            closed=closed,
            parameter_values=parameter_values,
            n_points=spec.n_points,
        )
        environment = list(recipe.initial_values)
        try:
            for stage in recipe.stages:
                output = self._produce(
                    parameters=frozendict(
                        {
                            f"operand_{index}": _read_process_operand(
                                operand=operand, environment=environment
                            )
                            for index, operand in enumerate(stage.operands)
                        }
                    ),
                    n_points=stage.n_points,
                    required=required,
                    stage=stage.operation,
                    exponent=stage.exponent,
                    dtype=stage.dtype,
                    weak_type=stage.weak_type,
                    process_stage=True,
                )
                environment.append(output)
                self.temporary_roots.append(output)
            result = _read_process_operand(
                operand=recipe.result, environment=environment
            )
            if not isinstance(result, jax.Array):
                # A constant-only support still needs admitted device placement.
                result = self._produce(
                    parameters=frozendict({"operand_0": result}),
                    n_points=spec.n_points,
                    required=required,
                    stage="convert_element_type",
                    dtype=str(jax.typeof(result).dtype),
                    process_stage=True,
                )
            return result
        finally:
            self.temporary_roots.clear()

    def _produce(
        self,
        *,
        parameters: frozendict[ParameterName, ProcessValue],
        n_points: int,
        required: jax.sharding.Sharding,
        stage: _GridStage = "uniform",
        exponent: int = 1,
        dtype: str = "float32",
        weak_type: bool = False,
        process_stage: bool = False,
    ) -> ValueND:
        static: frozendict[ReferenceName, StaticArgument] = frozendict(
            {"n_points": n_points}
        )
        function: Callable[..., ValueND] = _compute_uniform_grid
        if process_stage:
            function = _compute_process_stage
            static = frozendict(
                {
                    "n_points": n_points,
                    "stage": stage,
                    "exponent": exponent,
                    "dtype": dtype,
                    "weak_type": weak_type,
                }
            )
        elif stage in {"multiply", "subtract", "add", "normal"}:
            function = _compute_normal_stage
            static = frozendict({"n_points": n_points, "stage": stage})
        return run_eager_stage(
            function=function,
            arguments=frozendict({"parameters": parameters}),
            static_arguments=static,
            operations=self.operations,
            devices=self.devices,
            required=required,
            budget_bytes=self.budget_bytes,
            live_footprint=self.snapshot,
            program_identity=function,
            layout_identity=("uniform_process_grid", required),
        )

    def snapshot(self) -> DeviceBufferFootprint:
        """Include every supported process owner in subsequent producer admission."""
        return union_buffer_footprints(
            footprints=(
                self.live_footprint(),
                measure_buffer_footprint(tree=self.array_roots),
            )
        )


def _uniform_parameters(
    *, spec: UniformIIDProcess, parameters: frozendict[str, ScalarFloat]
) -> frozendict[ParameterName, ProcessValue]:
    """Place fixed endpoints on the host at the active float precision."""
    complete: dict[ParameterName, ProcessValue] = dict(parameters)
    for name in ("start", "stop"):
        value = getattr(spec, name)
        if value is not None:
            complete[name] = read_only_host_array(
                value=value, dtype=np.dtype(canonical_float_dtype())
            )
    return _read_only_operands(complete)


def _normal_parameters(
    *, spec: NormalIIDProcess, parameters: frozendict[str, ScalarFloat]
) -> frozendict[ParameterName, ProcessValue]:
    """Complete runtime operands with the fixed host floats, kept weakly typed."""
    complete: dict[ParameterName, ProcessValue] = dict(parameters)
    complete.update(
        (name, getattr(spec, name))
        for name in ("mu", "sigma", "n_std")
        if getattr(spec, name) is not None
    )
    return _read_only_operands(complete)


def _normal_fixed_identity(spec: NormalIIDProcess) -> _FixedIdentity:
    """Distinguish fixed values, signed zero included, before binding reuse."""
    return tuple(
        (name, None if value is None else _parameter_bytes(value))
        for name in ("mu", "sigma", "n_std")
        for value in (getattr(spec, name),)
    )


def _complete_process_parameters(
    *,
    spec: _ContinuousStochasticProcess,
    parameters: frozendict[str, ScalarFloat],
) -> frozendict[ParameterName, ProcessValue]:
    """Complete runtime operands with the fixed host floats before device admission."""
    complete: dict[ParameterName, ProcessValue] = dict(parameters)
    for name in spec._param_field_names:  # noqa: SLF001
        value = getattr(spec, name)
        if value is not None:
            complete[name] = value
    return _read_only_operands(complete)


def _read_only_operands(
    operands: dict[ParameterName, ProcessValue],  # noqa: IMM001 - the builder being completed
) -> frozendict[ParameterName, ProcessValue]:
    """Freeze the completed operands, a host array among them as a read-only copy."""
    return frozendict(
        {
            name: read_only_host_array(value=value)
            if isinstance(value, np.ndarray)
            else value
            for name, value in operands.items()
        }
    )


def _process_fixed_identity(
    spec: _ContinuousStochasticProcess,
) -> _FixedIdentity:
    """Distinguish fixed values by their bytes before binding reuse."""
    return tuple(
        (name, None if value is None else _parameter_bytes(value))
        for name in spec._param_field_names  # noqa: SLF001
        for value in (getattr(spec, name),)
    )


def _supplied_node_identity(spec: _ContinuousStochasticProcess) -> _OperandBytes | None:
    """Return the exact host bytes of a supplied physical axis, if the process has one.

    Numeric equality of the node tuple identifies `-0.0` with `0.0` and ignores the
    active float dtype, so it cannot decide whether a cached support, binding or
    trace describes the same axis. The bytes are read from the host tuple at the
    active precision, without a device transfer.
    """
    if type(spec) is not _TauchenOnNodesProcess:
        return None
    return _parameter_bytes(np.asarray(spec.nodes, dtype=canonical_float_dtype()))


def _staged_parameter_is_weak(value: ProcessValue) -> bool:
    """Preserve host and JAX weak typing in composite support identity."""
    return type(value) is float or bool(getattr(value, "weak_type", False))


def _process_grid_call(
    *values: ScalarFloat,
    spec: _ContinuousStochasticProcess,
    parameter_names: tuple[ParameterName, ...],
) -> Float1D:
    """Rebind positional trace values to their declared parameter names.

    Module-level so the beartype claw decorates it once at import instead of on
    every `_trace_process_jaxpr` call; see `_lcm/utils/functools.py`.
    """
    arguments = dict(zip(parameter_names, values, strict=True))
    return spec.compute_gridpoints(**arguments)


def _trace_process_jaxpr(
    *,
    spec: _ContinuousStochasticProcess,
    parameter_names: tuple[ParameterName, ...],
    parameter_values: tuple[ProcessValue, ...],
) -> Jaxpr:
    """Trace an explicit positional binding for deterministic input ordering.

    The graph depends on the process and its parameters' types only, so a warm
    budgeted call reuses it instead of tracing again.
    """
    return _process_jaxpr(
        spec=spec,
        parameter_names=parameter_names,
        node_identity=_supplied_node_identity(spec),
        parameter_types=tuple(
            jax.ShapeDtypeStruct(kind.shape, kind.dtype, weak_type=kind.weak_type)
            for kind in map(jax.typeof, parameter_values)
        ),
    )


# ponytail: unbounded, keyed by model-static processes and parameter types; bound it
# if processes ever become call-dependent.
@cache
def _process_jaxpr(
    *,
    spec: _ContinuousStochasticProcess,
    parameter_names: tuple[ParameterName, ...],
    parameter_types: tuple[jax.ShapeDtypeStruct, ...],
    node_identity: _OperandBytes | None,
) -> Jaxpr:
    """Trace the process once per parameter type signature.

    `node_identity` only keys the cache: a supplied physical axis is captured as a
    graph constant, so two axes that compare equal as numbers but differ in sign
    bits or dtype must not share a graph.
    """
    del node_identity
    bound = partial(_process_grid_call, spec=spec, parameter_names=parameter_names)
    return jax.make_jaxpr(bound)(*parameter_types)


def _validated_process_recipe(  # noqa: C901
    *, closed: Jaxpr, parameter_values: tuple[ProcessValue, ...], n_points: int
) -> _ProcessRecipe:
    """Validate the complete eager graph before exposing any dispatch recipe."""
    try:
        check_jaxpr(closed)
    except (AssertionError, TypeError, ValueError) as error:
        raise ExecutionPlanningError(
            "A process support has an invalid JAXPR."
        ) from error
    if closed.effects or len(closed.outvars) != 1:
        raise ExecutionPlanningError(
            "A process support must be a pure graph returning one array."
        )
    if len(closed.constvars) != len(closed.consts) or len(closed.invars) != len(
        parameter_values
    ):
        raise ExecutionPlanningError("A process support has an invalid input graph.")
    if any(_aval_shape(var) != () for var in closed.invars):
        raise ExecutionPlanningError("Process parameters must remain scalar inputs.")
    if any(_aval_shape(var) not in {(), (n_points,)} for var in closed.constvars):
        raise ExecutionPlanningError("A process support has an invalid host constant.")
    if _aval_shape(closed.outvars[0]) != (n_points,):
        raise ExecutionPlanningError(
            "A process support must return its declared one-dimensional grid."
        )
    for value, variable in zip(closed.consts, closed.constvars, strict=True):
        _validate_attached_process_value(
            value=value,
            variable=variable,
            host_constant=True,
        )
    for value, variable in zip(parameter_values, closed.invars, strict=True):
        _validate_attached_process_value(
            value=value,
            variable=variable,
            host_constant=False,
        )

    initial_values = tuple(
        _stored_process_value(value) for value in (*closed.consts, *parameter_values)
    )
    variables = {
        variable: index
        for index, variable in enumerate((*closed.constvars, *closed.invars))
    }
    stages: list[_ProcessStage] = []
    for equation in closed.eqns:
        operation = equation.primitive.name
        expected_arity = _PROCESS_STAGE_ARITIES.get(operation)
        if (
            expected_arity is None
            or len(equation.invars) != expected_arity
            or len(equation.outvars) != 1
            or type(equation.outvars[0]) is not Var
            or equation.effects
            or _aval_shape(equation.outvars[0]) not in {(), (n_points,)}
        ):
            raise ExecutionPlanningError(
                f"Process support uses unsupported stage {operation!r}."
            )
        operands = tuple(
            _validated_process_operand(
                atom=atom, variables=variables, n_points=n_points
            )
            for atom in equation.invars
        )
        _validate_process_equation(equation=equation, n_points=n_points)
        stages.append(
            _ProcessStage(
                operation=cast("_GridStage", operation),
                operands=operands,
                n_points=(n_points if operation == "jit" else 0),
                exponent=cast("int", equation.params.get("y", 1)),
                dtype=_aval_dtype(equation.outvars[0]),
                weak_type=cast("bool", equation.params.get("weak_type", False)),
            )
        )
        variables[equation.outvars[0]] = len(initial_values) + len(stages) - 1

    result = _validated_process_operand(
        atom=closed.outvars[0], variables=variables, n_points=n_points
    )
    return _ProcessRecipe(
        initial_values=initial_values,
        stages=tuple(stages),
        result=result,
    )


def _stored_process_value(value: ProcessValue) -> _StoredProcessValue:
    """Store a host array as a read-only view; any other operand as it is."""
    return read_only(value) if isinstance(value, np.ndarray) else value


def _validate_attached_process_value(
    *, value: ProcessValue, variable: Var, host_constant: bool
) -> None:
    """Match each attached value to its binder before any stage can dispatch."""
    if host_constant and (
        isinstance(value, jax.Array)
        or not isinstance(value, bool | int | float | complex | np.generic | np.ndarray)
        or np.asarray(value).dtype.kind not in "biufc"
    ):
        raise ExecutionPlanningError(
            "Process support captured a non-host numerical constant."
        )
    # Re-read this concrete value's contract at every attachment. An identity
    # graph adds no information beyond its existing JAX abstract value.
    observed = jax.typeof(value)
    if (
        getattr(observed, "shape", None),
        str(getattr(observed, "dtype", None)),
        bool(getattr(observed, "weak_type", False)),
    ) != _aval_schema(variable):
        raise ExecutionPlanningError(
            "A process support value does not match its traced input contract."
        )


def _validated_process_operand(
    *,
    atom: Var | JaxprLiteral,
    variables: dict[Var, int],  # noqa: IMM001 - read while the caller fills its binder index one equation at a time; a frozen copy per equation would be quadratic
    n_points: int,
) -> _ProcessOperand:
    """Resolve one already-declared variable or validated embedded literal."""
    if isinstance(atom, JaxprLiteral):
        if _aval_shape(atom) not in {(), (n_points,)}:
            raise ExecutionPlanningError(
                "Process support contains an invalid embedded constant."
            )
        return _LiteralOperand(value=_stored_process_value(atom.val))
    if atom not in variables:
        raise ExecutionPlanningError("Process support reads an undeclared value.")
    return variables[atom]


def _validate_process_equation(  # noqa: C901
    *, equation: JaxprEqn, n_points: int
) -> None:
    """Check every semantic parameter consumed by the stage interpreter."""
    operation = equation.primitive.name
    nested_count = sum(isinstance(value, Jaxpr) for value in equation.params.values())
    if operation == "integer_pow":
        exponent = equation.params.get("y")
        if set(equation.params) != {"y"} or type(exponent) is not int:
            raise ExecutionPlanningError("Process integer power has no fixed exponent.")
    elif operation == "convert_element_type":
        weak_type = equation.params.get("weak_type")
        output_dtype = _aval_dtype(equation.outvars[0])
        if (
            set(equation.params) != {"new_dtype", "weak_type", "sharding"}
            or str(equation.params.get("new_dtype")) != output_dtype
            or type(weak_type) is not bool
            or weak_type != getattr(equation.outvars[0].aval, "weak_type", None)
            or equation.params.get("sharding") is not None
            or _aval_shape(equation.outvars[0]) != ()
            or (
                weak_type
                and (
                    not np.issubdtype(
                        np.dtype(_aval_dtype(equation.invars[0])), np.integer
                    )
                    or output_dtype != str(np.dtype(canonical_float_dtype()))
                )
            )
        ):
            raise ExecutionPlanningError(
                "Process scalar conversion has unsupported semantics."
            )
    elif operation == "jit":
        if equation.params.get("name") != "_linspace" or nested_count != 1:
            raise ExecutionPlanningError(
                "Process support uses an unsupported nested JIT stage."
            )
        _validate_linspace_jaxpr(
            equation=equation,
            n_points=n_points,
        )
    elif nested_count:
        raise ExecutionPlanningError("Process arithmetic contains a nested graph.")
    elif operation == "mul":
        if (
            set(equation.params) - {"out_dtype"}
            or equation.params.get("out_dtype") is not None
        ):
            raise ExecutionPlanningError(
                "Process multiplication requests an output dtype."
            )
    elif operation in {"sqrt", "exp"}:
        if (
            set(equation.params) - {"accuracy"}
            or equation.params.get("accuracy") is not None
        ):
            raise ExecutionPlanningError(
                f"Process {operation} stage requests unsupported accuracy."
            )
    elif equation.params:
        raise ExecutionPlanningError(
            f"Process {operation} stage has unsupported static parameters."
        )


def _validate_linspace_jaxpr(*, equation: JaxprEqn, n_points: int) -> None:
    """Match the nested graph to the eager linspace used by the stage executor."""
    abstract = tuple(
        jax.ShapeDtypeStruct(
            shape=_aval_shape(atom),
            dtype=cast("DTypeLike", getattr(atom.aval, "dtype", None)),
            weak_type=getattr(atom.aval, "weak_type", False),
        )
        for atom in equation.invars
    )
    reference = jax.make_jaxpr(
        lambda lower, upper: jnp.linspace(lower, upper, n_points)
    )(*abstract)
    if len(reference.eqns) != 1 or _root_equation_schema(
        equation
    ) != _root_equation_schema(reference.eqns[0]):
        raise ExecutionPlanningError(
            "Process support uses an unsupported nested linspace graph."
        )


def _jaxpr_schema(jaxpr: Jaxpr) -> _JaxprSchema:
    """Describe graph dataflow canonically, independent of variable spellings."""
    variables = {
        variable: index
        for index, variable in enumerate((*jaxpr.constvars, *jaxpr.invars))
    }
    equations: list[_EquationSchema] = []
    for equation in jaxpr.eqns:
        for variable in equation.outvars:
            if isinstance(variable, Var):
                variables[variable] = len(variables)
        equations.append(_equation_schema(equation=equation, variables=variables))
    return (
        tuple(_aval_schema(var) for var in jaxpr.constvars),
        tuple(_aval_schema(var) for var in jaxpr.invars),
        frozenset(map(repr, jaxpr.effects)),
        tuple(equations),
        tuple(
            _graph_atom_schema(atom=atom, variables=variables) for atom in jaxpr.outvars
        ),
    )


def _root_equation_schema(equation: JaxprEqn) -> _EquationSchema:
    """Canonicalize one outer equation and every nested graph it owns."""
    variables: dict[Var, int] = {}
    for atom in equation.invars:
        if isinstance(atom, Var) and atom not in variables:
            variables[atom] = len(variables)
    for variable in equation.outvars:
        if isinstance(variable, Var):
            variables[variable] = len(variables)
    return _equation_schema(equation=equation, variables=variables)


def _equation_schema(
    *,
    equation: JaxprEqn,
    variables: dict[Var, int],  # noqa: IMM001 - read while the caller fills its binder index one equation at a time; a frozen copy per equation would be quadratic
) -> _EquationSchema:
    """Capture one primitive's complete abstract and static contract."""
    return (
        equation.primitive.name,
        tuple(
            _graph_atom_schema(atom=atom, variables=variables)
            for atom in equation.invars
        ),
        tuple(
            _graph_atom_schema(atom=atom, variables=variables)
            for atom in equation.outvars
        ),
        frozenset(map(repr, equation.effects)),
        frozendict(
            {
                name: _jaxpr_schema(value) if isinstance(value, Jaxpr) else repr(value)
                for name, value in equation.params.items()
            }
        ),
    )


def _graph_atom_schema(
    *,
    atom: Var | DropVar | JaxprLiteral,
    variables: dict[Var, int],  # noqa: IMM001 - read while the caller fills its binder index one equation at a time; a frozen copy per equation would be quadratic
) -> _AtomSchema:
    """Name graph variables by canonical binder index and literals by value."""
    if isinstance(atom, JaxprLiteral):
        return "literal", _aval_schema(atom), _parameter_bytes(atom.val)
    if isinstance(atom, DropVar):
        return "drop", _aval_schema(atom)
    if atom not in variables:
        raise ExecutionPlanningError("Process nested graph reads an undeclared value.")
    return "variable", variables[atom], _aval_schema(atom)


def _aval_schema(
    atom: Var | DropVar | JaxprLiteral,
) -> _AvalSchema:
    """Return the static array contract attached to one JAXPR atom."""
    return (
        _aval_shape(atom),
        _aval_dtype(atom),
        bool(getattr(atom.aval, "weak_type", False)),
    )


def _aval_shape(atom: Var | DropVar | JaxprLiteral) -> tuple[int, ...]:
    """Require a statically shaped array atom."""
    shape = getattr(atom.aval, "shape", None)
    if shape is None or any(type(dimension) is not int for dimension in shape):
        raise ExecutionPlanningError("Process support has a dynamic array shape.")
    return tuple(shape)


def _aval_dtype(atom: Var | DropVar | JaxprLiteral) -> str:
    """Require an ordinary numerical dtype on one array atom."""
    dtype = getattr(atom.aval, "dtype", None)
    if dtype is None:
        raise ExecutionPlanningError("Process support has a non-array value.")
    return str(dtype)


def _read_process_operand(
    *,
    operand: _ProcessOperand,
    environment: list[ProcessValue],  # noqa: IMM001 - read while the interpreter appends each stage's output; a frozen copy per stage would be quadratic
) -> ProcessValue:
    """Read one validated environment slot or embedded literal."""
    return (
        operand.value if isinstance(operand, _LiteralOperand) else environment[operand]
    )


def _parameter_bytes(value: ProcessValue) -> _OperandBytes:
    """Read canonical support content once per previously unseen operand binding."""
    array = np.asarray(value)
    return array.dtype.str, array.shape, array.tobytes()


def _compute_uniform_grid(
    *, parameters: frozendict[str, ScalarFloat], n_points: int
) -> Float1D:
    """Compute equally spaced support with the Uniform process law."""
    return UniformIIDProcess(n_points=n_points).compute_gridpoints(**parameters)


def _compute_normal_stage(
    *,
    parameters: frozendict[str, ScalarFloat],
    n_points: int,
    stage: _GridStage,
) -> ValueND:
    """Keep each eager rounding boundary in its own exact-layout executable."""
    if stage == "multiply":
        return parameters["left"] * parameters["right"]
    if stage == "subtract":
        return parameters["left"] - parameters["right"]
    if stage == "add":
        return parameters["left"] + parameters["right"]
    if stage == "normal":
        return jnp.linspace(
            start=parameters["start"], stop=parameters["stop"], num=n_points
        )
    raise ExecutionPlanningError("Unknown normal support stage.")


def _compute_process_stage(  # noqa: C901, PLR0911
    *,
    parameters: frozendict[str, ValueND],
    n_points: int,
    stage: _GridStage,
    exponent: int,
    dtype: str,
    weak_type: bool,
) -> ValueND:
    """Execute one top-level eager process primitive without cross-stage fusion."""
    operands = tuple(parameters[f"operand_{index}"] for index in range(len(parameters)))
    if stage in {"mul", "sub", "add", "div"}:
        left, right = operands
        if stage == "mul":
            return left * right
        if stage == "sub":
            return left - right
        if stage == "add":
            return left + right
        return left / right
    value = operands[0]
    if stage == "neg":
        return -value
    if stage == "integer_pow":
        return value**exponent
    if stage == "sqrt":
        return jnp.sqrt(value)
    if stage == "exp":
        return jnp.exp(value)
    if stage == "jit":
        return jnp.linspace(start=value, stop=operands[1], num=n_points)
    if stage == "convert_element_type":
        return value * 1.0 if weak_type else jnp.asarray(value, dtype=jnp.dtype(dtype))
    raise ExecutionPlanningError(f"Unknown process support stage {stage!r}.")
