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
from typing import Literal, Self, cast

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
from _lcm.solution.retained_buffers import retained_solution_buffers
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
from _lcm.utils.containers import (
    by_position,
    in_message_order,
    unique_in_order,
    values_by_position,
)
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
    _grid_placeholder,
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


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _MeasuredRoots:
    """One immutable tree of owned arrays with the memory they occupy."""

    roots: FootprintTree
    """The tree; holding it keeps the measured addresses in use."""
    footprint: DeviceBufferFootprint
    """The addresses of the tree's arrays."""
    array_ids: frozenset[int]
    """The `id` of each array of the tree; `roots` keeps them from being reused."""


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class SimulationEntryAllocations:
    """Call-local owners of the live entry state; none is retained in a cache.

    A frozen value: every step returns the next owner, which its one caller
    threads. The buffers live as long as some value that holds them is reachable.
    """

    original_inputs: SimulationEntryInputs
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
    stages: frozendict[str, PytreeValue] = frozendict()
    """Complete parameter and initial-condition mappings at the current stage."""
    pending: tuple[jax.Array, ...] = ()
    """Ready outputs not yet handed to a complete stage mapping."""
    resolved_inputs: _ResolvedInputs = ()
    """Validated value/policy/flag/reader trees beside the original solution."""
    foreign_copies: tuple[jax.Array, ...] = ()
    """Ready private copies retained until foreign resolution commits or fails."""
    process_supports: SimulationProcessGrids | None = None
    """Call-owned runtime supports; `None` until the first one is admitted."""

    grid_roots: tuple[jax.Array, ...] = ()
    """Actual original declaration operands retained before any grid dispatch."""
    grid_bindings: frozendict[tuple[int, str, bool], tuple[Grid, Float1D | Int1D]] = (
        frozendict()
    )
    """Strong original declarations and their call-owned completed supports."""

    validation_capture_roots: tuple[jax.Array, ...] = ()
    """Actual referenced callback buffers, distinct from array-free cached code."""
    validation_stage_roots: FootprintTree = ()
    """The complete active original recipe environment before each stage."""

    solve_parameter_views: frozendict[RegimeName, FlatParams] = frozendict()
    """Call-owned root-consumer params shared by query lowering and dispatch."""

    measured: frozendict[str, _MeasuredRoots] = dataclasses.field(
        default=frozendict(), repr=False
    )
    """The measured trees that only another owner can change.

    The next owner takes over the measurement of every tree it holds unchanged."""

    def __post_init__(self) -> None:
        """Measure every owned tree the previous owner has not measured."""
        owned: frozendict[str, FootprintTree] = frozendict(
            {
                "original_inputs": self.original_inputs.arrays,
                "model_roots": self.model_roots,
                "stages": self.stages,
                "pending": self.pending,
                "foreign_copies": self.foreign_copies,
                "grid_roots": self.grid_roots,
                "validation_capture_roots": self.validation_capture_roots,
                "validation_stage_roots": self.validation_stage_roots,
            }
        )
        object.__setattr__(
            self,
            "measured",
            frozendict(
                {
                    name: previous
                    if (previous := self.measured.get(name)) is not None
                    and previous.roots is roots
                    else _MeasuredRoots(
                        roots=roots,
                        footprint=measure_buffer_footprint(tree=roots),
                        array_ids=frozenset(
                            id(leaf)
                            for leaf in jax.tree.leaves(roots)
                            if isinstance(leaf, jax.Array)
                        ),
                    )
                    for name, roots in owned.items()
                }
            ),
        )

    @property
    def process_grid_resolver(self) -> SimulationProcessGrids:
        """Runtime supports admitted before any authority or solve reads them."""
        if self.process_supports is None:
            return SimulationProcessGrids(
                devices=self.devices, budget_bytes=self.budget_bytes
            )
        return self.process_supports

    def replaced(self, **changes: object) -> Self:  # noqa: PAN001 - one field value each
        """Return the next owner with `changes` applied."""
        return dataclasses.replace(self, **changes)

    def with_process_supports(
        self, *, regimes: frozendict[RegimeName, Regime], flat_params: FlatParams
    ) -> Self:
        """Admit every runtime process support the solve phases read, then seal.

        Regimes are visited in regime-id order and each regime's grids in
        declaration order, each
        support against every buffer the call owns by then: the supports admitted
        before it are charged by the value that admits the next one. Later
        consumers read the sealed supports and admit nothing.
        """
        owner = self
        for regime_name in _regimes_by_id(regimes):
            for request in phase_process_grid_requests(
                phase=regimes[regime_name].solution,
                regime_params=regime_kernel_params(
                    flat_params=flat_params, regime_name=regime_name
                ),
                process_grid_resolver=owner.process_grid_resolver,
            ):
                owner = owner.replaced(
                    process_supports=owner.process_grid_resolver.with_support(
                        spec=request.spec,
                        parameters=request.parameters,
                        required=request.required,
                        live_footprint=owner.snapshot,
                    )
                )
        return owner.replaced(process_supports=owner.process_grid_resolver.with_seal())

    def with_model_roots(self, *, roots: tuple[PytreeValue, ...]) -> Self:
        """Hold further materialized model roots beside the ones already held."""
        return self.replaced(model_roots=(*self.model_roots, *roots))

    def with_original_inputs(self, *, original_inputs: SimulationEntryInputs) -> Self:
        """Hold `original_inputs` as the caller buffers of this call."""
        return self.replaced(original_inputs=original_inputs)

    def snapshot(self) -> DeviceBufferFootprint:
        """Observe original, completed and intermediate owners without allocating.

        Trees that can change while this owner lives are read on each call: the
        solution's caches, the generations a cache retains and stored values
        whose device copies come and go. Most of their arrays are model roots, so
        only the arrays outside the measured trees are measured.
        """
        measured = tuple(self.measured.values())  # noqa: MOR002 - a union of footprints
        return union_buffer_footprints(
            footprints=(
                *(roots.footprint for roots in measured),
                measure_buffer_footprint(
                    tree=(
                        ()
                        if self.solution is None
                        else retained_solution_buffers(solution=self.solution),
                        self._retained_generation_roots(),
                        self.resolved_inputs,
                        tuple(value for _, value in self.grid_bindings.values()),  # noqa: MOR002 - residency counts buffers by identity
                        self.process_grid_resolver.array_roots,
                    ),
                    measured_ids=frozenset().union(
                        *(roots.array_ids for roots in measured)
                    ),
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
        return (
            self.original_inputs.arrays,
            self.model_roots,
            self._retained_generation_roots(),
            tuple(self.stages.values()),  # noqa: MOR002 - buffer roots for memory accounting
            self.pending,
            self.resolved_inputs,
            self.foreign_copies,
            self.grid_roots,
            tuple(value for _, value in self.grid_bindings.values()),  # noqa: MOR002 - residency counts buffers by identity
            self.validation_capture_roots,
            tuple(
                value
                for value in jax.tree.leaves(self.validation_stage_roots)
                if isinstance(value, jax.Array)
            ),
            self.process_grid_resolver.array_roots,
        )

    def with_solve_parameters(
        self, *, flat_params: FlatParams, regimes: frozendict[RegimeName, Regime]
    ) -> tuple[FlatParams, Self]:
        """Admit replicated parameters on each consuming solve regime's devices.

        Entry staging and caller inputs remain owned alongside every completed
        regime copy. Each transfer reserves destination payload and scratch before
        allocation; the automatic solve inventories these same physical owners.
        """
        placed: dict[RegimeName, FlatRegimeParams | FlatEdgeParams] = {}
        placed_edges: dict[RegimeName, FlatRegimeParams] = {}
        owner = self.with_stage(name="solve_params", tree=frozendict())
        # A source's edge slots are read by the source's kernels, so they go
        # where the source runs.
        for path, parameters in _namespaces_in_placement_order(
            flat_params=flat_params, regimes=regimes
        ):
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
            live = owner.snapshot()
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
            owner = owner.with_stage(name="solve_params", tree=frozendict(placed))
        flat = frozendict(placed)
        return flat, owner.with_query_solve_parameters(
            flat_params=flat, regimes=regimes
        )

    def with_query_solve_parameters(
        self, *, flat_params: FlatParams, regimes: frozendict[RegimeName, Regime]
    ) -> Self:
        """Admit only actual query consumers' copies, retaining every source."""
        owner = self.replaced(solve_parameter_views=frozendict()).with_stage(
            name="query_solve_params", tree=frozendict()
        )
        for consumer in _regimes_by_id(regimes):
            regime = regimes[consumer]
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
            # completes. A later refusal drops this value with its frames: the
            # originals and completed copies stay owned until the error is released.
            originals, owner = owner.with_query_view(
                consumer=consumer,
                parameters=frozendict(parameters),
                edges=frozendict(edges),
            )
            for path, values in _namespaces_in_placement_order(
                flat_params=originals, regimes=regimes
            ):
                if path[-1] not in namespaces:
                    continue
                live = owner.snapshot()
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
                _, owner = owner.with_query_view(
                    consumer=consumer,
                    parameters=frozendict(parameters),
                    edges=frozendict(edges),
                )
        return owner

    def with_query_view(
        self,
        *,
        consumer: RegimeName,
        parameters: frozendict[str, FlatRegimeParams | FlatEdgeParams],
        edges: frozendict[RegimeName, FlatRegimeParams],
    ) -> tuple[FlatParams, Self]:
        """Record one consumer's parameters as they stand and return them."""
        view = cast(
            "FlatParams",
            frozendict({**parameters, **({EDGES: edges} if edges else {})}),
        )
        views = frozendict({**self.solve_parameter_views, consumer: view})
        return view, self.replaced(solve_parameter_views=views).with_stage(
            name="query_solve_params", tree=views
        )

    def with_copied_leaf(
        self, *, leaf: jax.Array, label: str
    ) -> tuple[jax.Array, Self]:
        """Admit a private copy in its original source layout and hold it."""
        del label  # The caller owns its exact copy-validation error labels.
        result = copy_solution_leaf(
            leaf=leaf,
            operations=self.operations,
            live_footprint=self.snapshot,
            budget_devices=self.devices,
            budget_bytes=self.budget_bytes,
        )
        return result, self.replaced(foreign_copies=(*self.foreign_copies, result))

    def without_foreign_copies(self) -> Self:
        """Release temporary copy owners after resolution hands off or fails."""
        return self.replaced(foreign_copies=())

    def with_written(
        self, *, value: np.ndarray | jax.Array, dtype: np.dtype, name: str
    ) -> tuple[jax.Array, Self]:
        """Admit one validated leaf before creating its canonical device payload."""
        # A verified archive leaf has immutable bytes as its immediate base.
        # A read-only view or a locked NumPy owner alone cannot prove this.
        canonical = (
            value
            if value.dtype == dtype
            and (
                isinstance(value, jax.Array)
                or (type(value) is np.ndarray and type(value.base) is bytes)
            )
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
        return result, self.replaced(pending=(*self.pending, result))

    def with_materialized_grid(
        self, *, spec: Grid, placeholder: bool = False
    ) -> tuple[Float1D | Int1D, Self]:
        """Retain original operands before the same admitted grid factories run."""
        count = admitted_grid_extent(spec=spec)
        key = (id(spec), np.dtype(canonical_float_dtype()).str, placeholder)
        if key in self.grid_bindings:
            return self.grid_bindings[key][1], self
        owner = self.replaced(
            grid_roots=(
                *self.grid_roots,
                *canonical_generation_roots(declarations=(spec,)),
            )
        )
        result: Float1D | Int1D
        if isinstance(spec, _ContinuousStochasticProcess):
            if not owner.process_grid_resolver.supports(spec):
                raise ExecutionPlanningError(
                    "Cold dated process has no admitted original support route."
                )
            if not spec.is_fully_specified:
                result, owner = owner.with_produced(
                    function=partial(_grid_placeholder, n_points=count),
                    arguments=frozendict({}),
                )
            else:
                required = jax.sharding.make_single_device_sharding(self.devices[0])
                owner = owner.replaced(
                    process_supports=owner.process_grid_resolver.with_support(
                        spec=spec,
                        parameters=frozendict({}),
                        required=required,
                        live_footprint=owner.snapshot,
                    )
                )
                result = owner.process_grid_resolver(
                    spec=spec, parameters=frozendict({}), required=required
                )
        else:
            result, owner = materialize_original_grid(
                owner=owner, spec=spec, placeholder=placeholder
            )
        return result, owner.replaced(
            grid_bindings=owner.grid_bindings | {key: (spec, result)}
        )

    def with_validation[T: PytreeValue](
        self,
        *,
        function: Callable[..., T],
        arguments: frozendict[str, PytreeValue],
    ) -> tuple[T, Self]:
        """Replay original pure callback stages with their real captures retained."""
        # This is the existing exact referenced-binding walk, not a module scan.
        captures: list[jax.Array] = []
        recorder = ValidationCaptureHasher(array_recorder=captures.append)
        recorder.visit(value=function)
        recipe = prepare_validation_recipe(function=function, arguments=arguments)
        environment = recipe.initial_values
        owner = self.replaced(
            validation_capture_roots=(*self.validation_capture_roots, *captures),
            validation_stage_roots=environment,
        )
        required = jax.sharding.make_single_device_sharding(self.devices[0])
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
                live_footprint=owner.snapshot,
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
                        "Validator stage changed original shape, dtype or weak type."
                    )
            environment = (*environment, *result)
            owner = owner.replaced(validation_stage_roots=environment)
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
                            {f"operand_{i}": value for i, value in enumerate(leaves)}
                        )
                    }
                ),
                static_arguments=frozendict({}),
                operations=self.operations,
                devices=self.devices,
                required=required,
                budget_bytes=self.budget_bytes,
                live_footprint=owner.snapshot,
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
        return cast("T", result_tree), owner.replaced(
            pending=(*owner.pending, *jax.tree.leaves(result_tree)),
            validation_stage_roots=(),
        )

    def with_produced[T: PytreeValue](
        self,
        *,
        function: Callable[..., T],
        arguments: frozendict[str, PytreeValue],
    ) -> tuple[T, Self]:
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
        return result, self.replaced(pending=(*self.pending, *jax.tree.leaves(result)))

    def with_published(
        self, *, stage: Literal["params", "initial"], tree: PytreeValue
    ) -> Self:
        """Hand completed outputs to their fully constructed mapping owner."""
        return self.with_stage(name=stage, tree=tree).replaced(pending=())

    def with_padded(
        self, *, initial_conditions: InitialConditions, multiple: int
    ) -> tuple[InitialConditions, int, Self]:
        """Profile exact last-row padding before allocating each completed leaf.

        The canonical input mapping and earlier padded leaves remain owned for
        the whole loop. The caller publishes the returned mapping at handoff.
        """
        (original_n_agents,) = {len(array) for array in initial_conditions.values()}
        if multiple <= 1 or original_n_agents % multiple == 0:
            return initial_conditions, original_n_agents, self
        pad = multiple - original_n_agents % multiple
        owner = self.with_stage(name="initial", tree=initial_conditions)
        padded: dict[str, jax.Array] = {}
        for name, array in initial_conditions.items():
            live = owner.snapshot()
            result = cast(
                "jax.Array",
                owner.operations.dispatch(
                    function=_pad_initial_leaf,
                    arguments=frozendict({"array": array}),
                    static_arguments=frozendict({"pad": pad}),
                    agent_arg_names=(),
                    devices=(self.devices[0],),
                    live_footprint=owner.snapshot,
                    budget_devices=unique_in_order((*self.devices, *live.devices)),
                    budget_bytes=self.budget_bytes,
                ),
            )
            owner = owner.replaced(pending=(*owner.pending, result))
            padded[name] = result
        return frozendict(padded), original_n_agents, owner

    def with_stage(self, *, name: str, tree: PytreeValue) -> Self:
        """Hold `tree` as the stage's current complete mapping."""
        return self.replaced(stages=self.stages | {name: tree})

    def with_solution(
        self,
        *,
        solution: SolutionResultBoundary | None,
        resolved_inputs: _ResolvedInputs,
    ) -> Self:
        """Observe newly retained result views without claiming their admission."""
        return self.replaced(solution=solution, resolved_inputs=resolved_inputs)


def _pad_initial_leaf(*, array: jax.Array, pad: int) -> jax.Array:
    """Duplicate the last row with the existing repeat and concatenate operations."""
    pad_block = jnp.repeat(array[-1:], pad, axis=0)
    return jnp.concatenate([array, pad_block], axis=0)


def _parameter_devices(*, regime: Regime) -> tuple[jax.Device, ...]:
    """Return the devices a regime's parameter roots are committed to."""
    devices = regime.solution.placed_devices()
    return devices if regime.solution.sharded_state_names else devices[:1]


def _regimes_by_id(regimes: frozendict[RegimeName, Regime]) -> tuple[RegimeName, ...]:
    """The regime names in the order of their ids."""
    return by_position(
        items=frozenset(regimes), position=lambda name: regimes[name].regime_id
    )


def _namespaces_in_placement_order(
    *, flat_params: FlatParams, regimes: frozendict[RegimeName, Regime]
) -> tuple[tuple[tuple[str, ...], FlatRegimeParams], ...]:
    """Every namespace of `flat_params` in the order its placements are charged.

    The regimes' own namespaces in regime-id order, then each source's edge slots in
    regime-id order, then the shock groups in the order the regimes, in regime-id
    order, bind them in their current-IID plans of ascending periods.

    Raises:
        RuntimeError: A namespace is none of these, so no regime consumes it.
    """
    namespaces = frozendict(flat_namespaces(flat_params))
    order = _regimes_by_id(regimes)
    groups = unique_in_order(
        tuple(
            name
            for regime_name in order
            for period in sorted(regimes[regime_name].solution.current_iid_plans)
            if (plan := regimes[regime_name].solution.current_iid_plans[period])
            is not None
            for name, _, _ in plan.bindings
        )
    )
    paths = (
        *((name,) for name in order),
        *((EDGES, name) for name in order),
        *((name,) for name in groups if name not in regimes),
    )
    unplaced = frozenset(namespaces) - frozenset(paths)
    if unplaced:
        msg = (
            "Solve parameter roots "
            f"{', '.join(repr(path) for path in in_message_order(unplaced))} have no "
            "declared consumer."
        )
        raise RuntimeError(msg)
    return tuple((path, namespaces[path]) for path in paths if path in namespaces)
