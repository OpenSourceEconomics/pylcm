"""Admit canonical numeric uploads while owning the complete live entry state.

Host validation and target-dtype conversion precede explicit first-selected-device
staging. Upload admission uses the existing destination-payload plus declared
transfer-scratch convention; it does not invent a zero-workspace device cast.
Pandas labels and scattered values are assembled on the host before the same numeric
upload boundary. Foreign eager values use exact-layout compiled copies with cumulative
ownership.
Trusted native value uploads use the same writer after archive verification and
before private cache publication; their detached copies use the foreign-copy owner.
Artifact and arbitrary lazy materializers require separate allocation profiles.
"""

import dataclasses
from collections.abc import Callable
from functools import partial
from typing import Literal, cast

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.dtypes import canonical_float_dtype
from _lcm.engine import Regime, phase_process_grid_requests
from _lcm.execution.core_program import core_program_graph
from _lcm.grids import Grid
from _lcm.grids.materialization import admitted_grid_extent, materialize_original_grid
from _lcm.params.edges import EDGES, flat_namespaces, regime_kernel_params

# Load the query module before a simulation owns a model and its buffers.
from _lcm.policy_queries import query_parameter_namespaces
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.simulation.entry_inputs import SimulationEntryInputs
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.operand_placement import (
    place_simulation_arguments,
    placed_array,
    placed_flat_regime_params,
)
from _lcm.simulation.process_grids import SimulationProcessGrids
from _lcm.simulation.replay_inputs import PreparedReplayReader
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    resolve_budget_devices,
    union_buffer_footprints,
)
from _lcm.simulation.solution_copies import copy_solution_leaf
from _lcm.solution.continuation_target import TransitionTargetParamsReader
from _lcm.solution.host_values import StoredPolicies, StoredValues
from _lcm.typing import (
    FlatEdgeParams,
    FlatParams,
    FlatRegimeParams,
    FootprintTree,
    InitialConditions,
    PytreeValue,
    RegimeName,
    SolutionResultBoundary,
    read_only_host_array,
)
from _lcm.utils.containers import unique_in_order, values_by_position
from lcm.typing import Float1D, Int1D
lazy from _lcm.constraints.dynamic_bound import _literal_bound_isfinite
lazy from _lcm.egm.validation_materialization import (
    _validation_bound_disagrees,
    _validation_grid_first,
    _validation_grid_max,
)
lazy from _lcm.egm.validation_stages import (
    ValidationCaptureHasher,
    prepare_validation_recipe,
    validation_identity,
)
lazy from _lcm.grids.materialization import (
    _grid_concatenate,
    _grid_index,
    _grid_linspace,
    _grid_log,
    _grid_logspace,
    _grid_placeholder,
    _grid_set_endpoint,
)
lazy from _lcm.simulation.eager_stages import run_eager_stage
lazy from _lcm.simulation.memory import SimulationMemory, run_simulation_producer
lazy from _lcm.simulation.process_grids import _aval_schema, _read_process_operand
lazy from _lcm.solution.generation import canonical_generation_roots
lazy from _lcm.solution.model_authority import _zeros_for_template
lazy from lcm.exceptions import ExecutionPlanningError

# The replay inputs resolved from a solution, keyed by period and regime: values,
# simulation policies and replay readers, each `None` when
# the solution provides none; empty before any solution is resolved.
type _ResolvedInputs = (
    tuple[
        StoredValues | None,
        StoredPolicies | None,
        frozendict[int, frozendict[RegimeName, PreparedReplayReader]] | None,
    ]
    | tuple[()]
)


@dataclasses.dataclass(kw_only=True, eq=False)
class SimulationEntryAllocations:
    """Call-local mutable owners; none is retained in an executable cache."""

    original_inputs: SimulationEntryInputs | None
    """Original caller buffers retained until the public call returns."""
    solution: SolutionResultBoundary | None
    """Currently resolved value, policy and replay-artifact owners."""
    model_roots: tuple[PytreeValue, ...]
    """Already materialized model grids, fixed parameters, IDs and ages."""
    devices: tuple[jax.Device, ...]
    """Actual ordered execution devices; the first owns entry staging."""
    budget_bytes: int
    """Per-device modeled payload and workspace ceiling."""
    operations: ProfiledSimulationOperations = dataclasses.field(
        default_factory=ProfiledSimulationOperations
    )
    """Abstract signatures and executable profiles, without array owners."""
    retained_generation_roots: Callable[[], tuple[PytreeValue, ...]] | None = None
    """Live initial/cache/owned-view generations, including evicted result owners."""
    _stages: frozendict[str, PytreeValue] = dataclasses.field(
        default=frozendict(), init=False
    )
    """Complete parameter and initial-condition mappings at the current stage."""
    _pending: tuple[jax.Array, ...] = dataclasses.field(default=(), init=False)
    """Ready outputs not yet handed to a complete stage mapping."""
    _resolved_inputs: _ResolvedInputs = dataclasses.field(default=(), init=False)
    """Validated value/policy/flag/reader trees beside the original solution."""
    _foreign_copies: tuple[jax.Array, ...] = dataclasses.field(default=(), init=False)
    """Ready private copies retained until foreign resolution commits or fails."""
    process_grid_resolver: SimulationProcessGrids = dataclasses.field(init=False)
    """Call-owned runtime support admitted before any authority or solve reads it."""

    _grid_roots: tuple[jax.Array, ...] = dataclasses.field(default=(), init=False)
    """Actual original declaration operands retained before any grid dispatch."""
    _grid_bindings: frozendict[tuple[int, str, bool], tuple[Grid, Float1D | Int1D]] = (
        dataclasses.field(default=frozendict(), init=False)
    )
    """Strong original declarations and their call-owned completed supports."""

    _validation_capture_roots: tuple[jax.Array, ...] = dataclasses.field(
        default=(), init=False
    )
    """Actual referenced callback buffers, distinct from array-free cached code."""
    _validation_stage_roots: FootprintTree = dataclasses.field(default=(), init=False)
    """The complete active original recipe environment before each stage."""

    solve_parameter_views: frozendict[RegimeName, FlatParams] = dataclasses.field(
        default_factory=lambda: frozendict({}), init=False
    )
    """Call-owned root-consumer params shared by query lowering and dispatch."""

    def __post_init__(self) -> None:
        """Open the call's process supports under the same devices and budget."""
        self.process_grid_resolver = SimulationProcessGrids(
            devices=self.devices, budget_bytes=self.budget_bytes
        )

    def admit_process_supports(
        self, *, regimes: frozendict[RegimeName, Regime], flat_params: FlatParams
    ) -> None:
        """Admit every runtime process support the solve phases read, then seal.

        Regimes and each regime's grids are visited in declaration order, each
        support against every buffer the call owns by then: the supports admitted
        before it are charged by the value that admits the next one. Later
        consumers read the sealed supports and admit nothing.
        """
        supports = self.process_grid_resolver
        for regime_name, regime in regimes.items():
            for request in phase_process_grid_requests(
                phase=regime.solution,
                regime_params=regime_kernel_params(
                    flat_params, regime_name=regime_name
                ),
                process_grid_resolver=supports,
            ):
                supports = supports.with_support(
                    spec=request.spec,
                    parameters=request.parameters,
                    required=request.required,
                    live_footprint=self.snapshot,
                )
        self.process_grid_resolver = supports.with_seal()

    def snapshot(self) -> DeviceBufferFootprint:
        """Observe original, completed and intermediate owners without allocating."""
        if self.original_inputs is None:
            raise RuntimeError("Simulation entry allocation owner is closed.")
        return union_buffer_footprints(
            footprints=(
                self.original_inputs.footprint(solution=self.solution),
                measure_buffer_footprint(
                    tree=(
                        self.model_roots,
                        self._retained_generation_roots(),
                        tuple(self._stages.values()),  # noqa: MOR002 - buffer roots for memory accounting
                        self._pending,
                        self._resolved_inputs,
                        self._foreign_copies,
                        self._grid_roots,
                        tuple(value for _, value in self._grid_bindings.values()),  # noqa: MOR002 - residency counts buffers by identity
                        self._validation_capture_roots,
                        self._validation_stage_roots,
                        self.process_grid_resolver.array_roots,
                    )
                ),
            )
        )

    def _retained_generation_roots(self) -> tuple[PytreeValue, ...]:
        """Refresh root ownership before any existing admitted producer runs."""
        return (
            ()
            if self.retained_generation_roots is None
            else self.retained_generation_roots()
        )

    def solve_input_roots(self) -> tuple[tuple[FootprintTree, ...], ...]:
        """Keep original and normalized inputs charged during an automatic solve.

        These are actual array owners, not a byte total: the solve inventory must
        union them with its own parameters and grids by physical storage. The
        returned tuple belongs to this invocation and never enters a code cache.
        """
        if self.original_inputs is None:
            raise RuntimeError("Simulation entry allocation owner is closed.")
        return (
            self.original_inputs.arrays,
            self.model_roots,
            self._retained_generation_roots(),
            tuple(self._stages.values()),  # noqa: MOR002 - buffer roots for memory accounting
            self._pending,
            self._resolved_inputs,
            self._foreign_copies,
            self._grid_roots,
            tuple(value for _, value in self._grid_bindings.values()),  # noqa: MOR002 - residency counts buffers by identity
            self._validation_capture_roots,
            tuple(
                value
                for value in jax.tree.leaves(self._validation_stage_roots)
                if isinstance(value, jax.Array)
            ),
            self.process_grid_resolver.array_roots,
        )

    def place_solve_parameters(
        self, *, flat_params: FlatParams, regimes: frozendict[RegimeName, Regime]
    ) -> FlatParams:
        """Admit replicated parameters on each consuming solve regime's devices.

        Entry staging and caller inputs remain owned alongside every completed
        regime copy. Each transfer reserves destination payload and scratch before
        allocation; the automatic solve inventories these same physical owners.
        """
        placed: dict[RegimeName, FlatRegimeParams | FlatEdgeParams] = {}
        placed_edges: dict[RegimeName, FlatRegimeParams] = {}
        self._set_stage(name="solve_params", tree=frozendict())
        # A source's edge slots are read by the source's kernels, so they go
        # where the source runs.
        for path, parameters in flat_namespaces(flat_params):
            phases = (
                (regimes[path[-1]].solution,)
                if path[-1] in regimes
                else tuple(
                    regime.solution
                    for regime in values_by_position(
                        mapping=regimes,
                        position=lambda item: item.regime_id,
                    )
                    if any(
                        name == path[-1]
                        for plan in regime.solution.current_iid_plans.values()
                        if plan is not None
                        for name, _, _ in plan.bindings
                    )
                )
            )
            devices = unique_in_order(
                tuple(
                    device
                    for phase in phases
                    for device in (
                        phase.placed_devices()
                        if phase.sharded_state_names
                        else phase.placed_devices()[:1]
                    )
                )
            )
            if not devices:
                raise RuntimeError(
                    f"Solve parameter root {path!r} has no declared consumer."
                )
            live = self.snapshot()
            arguments = place_simulation_arguments(
                arguments=frozendict({"solve_params": parameters}),
                agent_arg_names=(),
                value_reads=(),
                devices=devices,
                budget_bytes=self.budget_bytes,
                live_footprint=live,
                budget_devices=unique_in_order((*self.devices, *live.devices)),
            )
            on_devices = placed_flat_regime_params(arguments["solve_params"])
            if path[0] == EDGES:
                # Recorded at once, so each placed source counts toward the next
                # placement's footprint.
                placed_edges[path[-1]] = on_devices
                placed[EDGES] = frozendict(placed_edges)
            else:
                placed[path[0]] = on_devices
            self._set_stage(name="solve_params", tree=frozendict(placed))
        flat = frozendict(placed)
        self._place_query_solve_parameters(flat_params=flat, regimes=regimes)
        return flat

    def _place_query_solve_parameters(
        self, *, flat_params: FlatParams, regimes: frozendict[RegimeName, Regime]
    ) -> None:
        """Admit only actual query consumers' copies, retaining every source."""
        self.solve_parameter_views = frozendict()
        self._set_stage(name="query_solve_params", tree=self.solve_parameter_views)
        for owner, regime in regimes.items():
            query_namespaces = frozenset(
                name
                for kernel in regime.solution.period_kernels.values()
                for program in core_program_graph(kernel=kernel).values()
                for name in query_parameter_namespaces(builder=program.argument_builder)
            )
            devices = _parameter_devices(regime=regime)
            # A reader of its transition targets' params needs each target's
            # root on its own devices; a target placed elsewhere is copied here.
            target_namespaces = frozenset(
                name
                for kernel in regime.solution.period_kernels.values()
                for program in core_program_graph(kernel=kernel).values()
                if isinstance(
                    builder := program.argument_builder, TransitionTargetParamsReader
                )
                for name in builder.transition_target_names
                if _parameter_devices(regime=regimes[name]) != devices
            )
            namespaces = query_namespaces | target_namespaces
            if not namespaces:
                continue
            parameters = dict(flat_params)
            namespace_values = dict(flat_namespaces(flat_params))
            for name in query_namespaces & regimes.keys():
                parameters[name] = frozendict(
                    {
                        **regimes[name].solution.resolved_fixed_params,
                        **namespace_values.get((name,), {}),
                    }
                )
            edges = {
                path[-1]: values
                for path, values in namespace_values.items()
                if path[0] == EDGES
            }
            # Publish the originals before the transfers and each copy as it
            # completes. A later refusal keeps originals and completed copies
            # owned until the public call closes.
            originals = self._publish_query_view(
                owner=owner, parameters=frozendict(parameters), edges=frozendict(edges)
            )
            for path, values in tuple(flat_namespaces(originals)):
                if path[-1] not in namespaces:
                    continue
                live = self.snapshot()
                copied = placed_flat_regime_params(
                    place_simulation_arguments(
                        arguments=frozendict({"query_solve_params": values}),
                        agent_arg_names=(),
                        value_reads=(),
                        devices=devices,
                        budget_bytes=self.budget_bytes,
                        live_footprint=live,
                        budget_devices=unique_in_order((*self.devices, *live.devices)),
                    )["query_solve_params"]
                )
                if path[0] == EDGES:
                    edges[path[-1]] = copied
                else:
                    parameters[path[0]] = copied
                self._publish_query_view(
                    owner=owner,
                    parameters=frozendict(parameters),
                    edges=frozendict(edges),
                )

    def _publish_query_view(
        self,
        *,
        owner: RegimeName,
        parameters: frozendict[str, FlatRegimeParams | FlatEdgeParams],
        edges: frozendict[RegimeName, FlatRegimeParams],
    ) -> FlatParams:
        """Record one consumer's parameters as they stand and return them."""
        view = cast(
            "FlatParams",
            frozendict({**parameters, **({EDGES: edges} if edges else {})}),
        )
        self.solve_parameter_views = frozendict(
            {**self.solve_parameter_views, owner: view}
        )
        self._set_stage(name="query_solve_params", tree=self.solve_parameter_views)
        return view

    def copy_solution_leaf(self, *, leaf: jax.Array, label: str) -> jax.Array:
        """Admit and own a private copy in its original source layout."""
        del label  # The caller owns its exact copy-validation error labels.
        result = copy_solution_leaf(
            leaf=leaf,
            operations=self.operations,
            live_footprint=self.snapshot,
            budget_devices=self.devices,
            budget_bytes=self.budget_bytes,
        )
        self._foreign_copies = (*self._foreign_copies, result)
        return result

    def release_foreign_copies(self) -> None:
        """Release temporary copy owners after resolution hands off or fails."""
        self._foreign_copies = ()

    def __call__(
        self, *, value: np.ndarray | jax.Array, dtype: np.dtype, name: str
    ) -> jax.Array:
        """Admit one validated leaf before creating its canonical device payload."""
        # Integer/float helpers already supplied their host-validated arrays.
        # Boolean JAX leaves retain the existing no-host-roundtrip fast path.
        canonical = (
            value
            if isinstance(value, jax.Array) and value.dtype == dtype
            else read_only_host_array(value=value, dtype=dtype)
        )
        live = self.snapshot()
        budget_devices = unique_in_order((*self.devices, *live.devices))
        placed = place_simulation_arguments(
            arguments=frozendict({name: canonical}),
            agent_arg_names=(),
            value_reads=(),
            devices=(self.devices[0],),
            budget_bytes=self.budget_bytes,
            live_footprint=live,
            budget_devices=budget_devices,
        )
        result = placed_array(placed[name])
        self._pending = (*self._pending, result)
        return result

    def materialize_grid(
        self, *, spec: Grid, placeholder: bool = False
    ) -> Float1D | Int1D:
        """Retain original operands before the same admitted grid factories run."""
        count = admitted_grid_extent(spec=spec)
        key = (id(spec), np.dtype(canonical_float_dtype()).str, placeholder)
        if key in self._grid_bindings:
            return self._grid_bindings[key][1]
        self._grid_roots = (
            *self._grid_roots,
            *canonical_generation_roots(declarations=(spec,)),
        )
        if isinstance(spec, _ContinuousStochasticProcess):
            if not self.process_grid_resolver.supports(spec):
                raise ExecutionPlanningError(
                    "Cold dated process has no admitted original support route."
                )
            if not spec.is_fully_specified:
                result = self.produce(
                    function=partial(_grid_placeholder, n_points=count),
                    arguments=frozendict({}),
                )
            else:
                required = jax.sharding.make_single_device_sharding(self.devices[0])
                self.process_grid_resolver = self.process_grid_resolver.with_support(
                    spec=spec,
                    parameters=frozendict({}),
                    required=required,
                    live_footprint=self.snapshot,
                )
                result = self.process_grid_resolver(
                    spec=spec, parameters=frozendict({}), required=required
                )
        else:
            result = materialize_original_grid(
                owner=self, spec=spec, placeholder=placeholder
            )
        self._grid_bindings = self._grid_bindings | {key: (spec, result)}
        return result

    def evaluate_validation[T: PytreeValue](
        self,
        *,
        function: Callable[..., T],
        arguments: frozendict[str, PytreeValue],
    ) -> T:
        """Replay original pure callback stages with their real captures retained."""
        # This is the existing exact referenced-binding walk, not a module scan.
        recorder = ValidationCaptureHasher(
            array_recorder=self._record_validation_capture
        )
        recorder.visit(value=function)
        recipe = prepare_validation_recipe(function=function, arguments=arguments)
        environment = recipe.initial_values
        self._validation_stage_roots = environment
        required = jax.sharding.make_single_device_sharding(self.devices[0])
        try:
            for stage, operands, outputs in recipe.stages:
                result = run_eager_stage(
                    function=stage,
                    arguments=frozendict(
                        {
                            "parameters": frozendict(
                                {
                                    f"operand_{i}": _read_process_operand(
                                        operand=operand, environment=environment
                                    )
                                    for i, operand in enumerate(operands)
                                }
                            )
                        }
                    ),
                    static_arguments=frozendict({}),
                    operations=self.operations,
                    devices=self.devices,
                    required=required,
                    budget_bytes=self.budget_bytes,
                    live_footprint=self.snapshot,
                    program_identity=stage.identity,
                    layout_identity=("original_validator_eager_stage", required),
                )
                if len(result) != len(outputs):
                    raise ExecutionPlanningError(
                        "Validator stage changed its output arity."
                    )
                for value, variable in zip(result, outputs, strict=True):
                    actual = jax.typeof(value)
                    if (
                        actual.shape,
                        str(actual.dtype),
                        actual.weak_type,
                    ) != _aval_schema(variable):
                        raise ExecutionPlanningError(
                            "Validator stage changed original shape, dtype "
                            "or weak type."
                        )
                environment = (*environment, *result)
                self._validation_stage_roots = environment
            leaves = tuple(
                _read_process_operand(operand=operand, environment=environment)
                for operand in recipe.output_operands
            )
            if any(not isinstance(value, jax.Array) for value in leaves):
                leaves = run_eager_stage(
                    function=validation_identity,
                    arguments=frozendict(
                        {
                            "parameters": frozendict(
                                {
                                    f"operand_{i}": value
                                    for i, value in enumerate(leaves)
                                }
                            )
                        }
                    ),
                    static_arguments=frozendict({}),
                    operations=self.operations,
                    devices=self.devices,
                    required=required,
                    budget_bytes=self.budget_bytes,
                    live_footprint=self.snapshot,
                    program_identity=validation_identity,
                    layout_identity=("original_validator_literal_outputs", required),
                )
            for value, expected in zip(leaves, recipe.output_contracts, strict=True):
                actual = jax.typeof(value)
                if (actual.shape, str(actual.dtype), actual.weak_type) != expected:
                    raise ExecutionPlanningError(
                        "Validator output changed original shape, dtype or weak type."
                    )
            result_tree = recipe.output_tree.unflatten(leaves)
            self._pending = (*self._pending, *jax.tree.leaves(result_tree))
            return cast("T", result_tree)
        finally:
            self._validation_stage_roots = ()

    def produce[T: PytreeValue](
        self,
        *,
        function: Callable[..., T],
        arguments: frozendict[str, PytreeValue],
    ) -> T:
        """Materialize a pure array factory under the complete current inventory.

        Each numerical operand is explicit. Refusing numeric captures prevents
        the executable cache from retaining buffers outside this entry owner.
        The existing producer path admits the actual enclosing compiler record;
        the same entry retains the completed leaves before another factory runs.
        """
        source = function.func if type(function) is partial else function
        if not any(
            source is candidate
            for candidate in (
                _zeros_for_template,
                _grid_linspace,
                _grid_log,
                _grid_logspace,
                _grid_set_endpoint,
                _grid_index,
                _grid_concatenate,
                _grid_placeholder,
                _literal_bound_isfinite,
                _validation_grid_max,
                _validation_grid_first,
                _validation_bound_disagrees,
            )
        ):
            raise ExecutionPlanningError(
                "Entry materialization accepts only original dated templates, "
                "grids and declaration checks; user economics require their "
                "model-owned producer route."
            )
        if canonical_generation_roots(declarations=(function,)):
            raise ExecutionPlanningError(
                "Dated materialization requires explicit numerical operands, "
                "not captured device buffers."
            )
        live = self.snapshot()
        memory = SimulationMemory.open(
            budget_bytes=self.budget_bytes,
            devices=resolve_budget_devices(execution_devices=self.devices, live=live),
            agent_devices=(self.devices[0],),
            operations=self.operations,
            producers=self.operations,
            inputs=live,
        )
        result, _ = run_simulation_producer(
            memory=memory, function=function, arguments=arguments
        )
        self._pending = (*self._pending, *jax.tree.leaves(result))
        return result

    def publish(
        self, *, stage: Literal["params", "initial"], tree: PytreeValue
    ) -> None:
        """Hand completed outputs to their fully constructed mapping owner."""
        self._set_stage(name=stage, tree=tree)
        self._pending = ()

    def pad(
        self, *, initial_conditions: InitialConditions, multiple: int
    ) -> tuple[InitialConditions, int]:
        """Profile exact last-row padding before allocating each completed leaf.

        The canonical input mapping and earlier padded leaves remain owned for
        the whole loop. The caller publishes the returned mapping at handoff.
        """
        (original_n_agents,) = {len(array) for array in initial_conditions.values()}
        if multiple <= 1 or original_n_agents % multiple == 0:
            return initial_conditions, original_n_agents
        pad = multiple - original_n_agents % multiple
        self._set_stage(name="initial", tree=initial_conditions)
        padded: dict[str, jax.Array] = {}
        for name, array in initial_conditions.items():
            live = self.snapshot()
            result = cast(
                "jax.Array",
                self.operations.dispatch(
                    function=_pad_initial_leaf,
                    arguments=frozendict({"array": array}),
                    static_arguments=frozendict({"pad": pad}),
                    agent_arg_names=(),
                    devices=(self.devices[0],),
                    live_footprint=self.snapshot,
                    budget_devices=unique_in_order((*self.devices, *live.devices)),
                    budget_bytes=self.budget_bytes,
                ),
            )
            self._pending = (*self._pending, result)
            padded[name] = result
        return frozendict(padded), original_n_agents

    def _set_stage(self, *, name: str, tree: PytreeValue) -> None:
        """Hold `tree` as the stage's current complete mapping."""
        self._stages = self._stages | {name: tree}

    def _record_validation_capture(self, array: jax.Array) -> None:
        """Retain one buffer a validation callback references."""
        self._validation_capture_roots = (*self._validation_capture_roots, array)

    def update_solution(
        self,
        *,
        solution: SolutionResultBoundary | None,
        resolved_inputs: _ResolvedInputs,
    ) -> None:
        """Observe newly retained result views without claiming their admission."""
        self.solution = solution
        self._resolved_inputs = resolved_inputs

    def close(self) -> None:
        """Release auxiliary owners after the receiving scope owns their trees."""
        self._stages = frozendict()
        self.solve_parameter_views = frozendict({})
        self._pending = ()
        self.solution = None
        self.model_roots = ()
        self.retained_generation_roots = None
        self._resolved_inputs = ()
        self._foreign_copies = ()
        self._grid_roots = ()
        self._grid_bindings = frozendict()
        self._validation_capture_roots = ()
        self._validation_stage_roots = ()
        self.original_inputs = None
        self.process_grid_resolver = SimulationProcessGrids(
            devices=self.devices, budget_bytes=self.budget_bytes
        )


def _pad_initial_leaf(*, array: jax.Array, pad: int) -> jax.Array:
    """Duplicate the last row with the existing repeat and concatenate operations."""
    pad_block = jnp.repeat(array[-1:], pad, axis=0)
    return jnp.concatenate([array, pad_block], axis=0)


def _parameter_devices(*, regime: Regime) -> tuple[jax.Device, ...]:
    """Return the devices a regime's parameter roots are committed to."""
    devices = regime.solution.placed_devices()
    return devices if regime.solution.sharded_state_names else devices[:1]
