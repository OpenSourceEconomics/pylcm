"""Build and validate initial conditions for simulation.

Consolidates initial condition construction (`build_initial_states`) and validation
(`validate_initial_conditions`) into a single module.

"""

import contextlib
import dataclasses
import functools
import logging
from collections.abc import Callable, Mapping
from typing import NoReturn, Self, cast

import jax
import numpy as np
import pandas as pd
from beartype.roar import BeartypeException
from dags import get_ancestors
from jax import numpy as jnp
from jaxtyping import Int32

from _lcm.dtypes import (
    CanonicalArrayWriter,
    canonical_float_dtype,
    safe_to_float_dtype,
    safe_to_float_dtype_with_writer,
    safe_to_int_dtype_with_writer,
)
from _lcm.engine import PeriodRegimeSimulationData, Regime, placed_devices_for_ids
from _lcm.execution.execution_plan import ResolvedExecution
from _lcm.params.edges import regime_kernel_params
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.processes.joint_normal_lowering import (
    coordinate_names,
    joint_normal_declarations,
)
from _lcm.reachability import PhaseReachability
from _lcm.regime_building.age_normalization import group_periods_by_key
from _lcm.regime_building.collective import NO_ROLE, role_code
from _lcm.regime_building.Q_and_F import _BoundFeasibility, _get_feasibility
from _lcm.simulation import population_operations
from _lcm.simulation.action_grids import PreflightActionGrids
from _lcm.simulation.agent_devices import simulation_agent_devices
from _lcm.simulation.agent_groups import read_only
from _lcm.simulation.assembly import slice_array
from _lcm.simulation.current_iid_entry import SuppliedEntryFrames
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.memory import (
    SimulationMemory,
    run_simulation_operation,
    run_simulation_producer,
)
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    union_buffer_footprints,
)
from _lcm.solution.feasibility import (
    BoundedResult,
    reduce_bound_input_status,
    validate_runtime_bound_status,
)
from _lcm.state_action_space import with_simulated_actions
from _lcm.time import (
    TimeAxis,
    coordinate_kind,
    period_of_step,
    stage_position,
    stages_per_period,
    step_count,
)
from _lcm.transition_checks import (
    _evaluate_admitted_transition_producer,
    _SerialValidationRequired,
    _validate_transition_sequence,
    _ValidationSummary,
    validate_off_grid_transitions,
    validate_transitions,
)
from _lcm.typing import (
    ActionName,
    ConstraintFunction,
    FlatParams,
    HostArray,
    InitialConditions,
    ParamsLeaf,
    PytreeValue,
    QualifiedName,
    ReadOnlyHostArray,
    RegimeIdsToNames,
    RegimeName,
    RegimeNamesToIds,
    StateName,
    StatesPerRegime,
    SuppliedStateValues,
    frozen_host_array,
    read_only_host_array,
)
from _lcm.utils.containers import (
    by_position,
    in_message_order,
    invert_regime_ids,
    values_by_position,
    values_in_order,
)
from _lcm.utils.dispatchers import map_over_leading_axis
from _lcm.utils.error_messages import format_messages
from _lcm.utils.functools import get_union_of_args
from _lcm.utils.logging import raise_or_warn, validation_enabled
from lcm.exceptions import (
    ExecutionPlanningError,
    InvalidInitialConditionsError,
    NoFeasibleActionError,
    OffGridStateError,
    PyLCMError,
    UnsupportedOperationError,
)
from lcm.grids import DiscreteGrid
from lcm.processes import JointNormalIIDProcess
from lcm.typing import (
    Bool1D,
    BoolND,
    Float1D,
    Float2D,
    FloatND,
    Int1D,
    IntND,
    ReferenceName,
    UserInitialConditions,
    ValueND,
)

# Sentinel for categorical states not in initial conditions.  Using int32 min
# instead of -1 so that JAX indexing produces obviously wrong values rather than
# silently returning the last element.
MISSING_CAT_CODE = jnp.iinfo(jnp.int32).min

# Names that behave like states in initial conditions but are not declared on
# any `Regime.states`. `age` is required for every agent regardless of regime.
PSEUDO_STATE_NAMES: frozenset[str] = frozenset({"age"})

# Only module-level numerical operation identities and abstract signatures are
# cached here. Each validation call owns its input bindings and admission.
_PREFLIGHT_OPERATIONS = ProfiledSimulationOperations()

# NumPy 2.5 NDArray is a generic alias whose dtype beartype cannot resolve.
# Keep the host int32 contract in jaxtyping, alongside the JAX array aliases.
type _HostIntArray = Int32[np.ndarray, "..."]


type _DiscreteInitialSpec = tuple[str, tuple[int, ...], tuple[int, ...]]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _InitialCohorts:
    """Lossless call-local host metadata needed before composing feasibility."""

    indices: frozendict[RegimeName, tuple[int, ...]]
    periods: tuple[int, ...]


def validate_simulation_inputs(  # noqa: C901, PLR0912, PLR0915
    *,
    initial_conditions: InitialConditions,
    regimes: frozendict[RegimeName, Regime],
    regime_names_to_ids: RegimeNamesToIds,
    flat_params: FlatParams,
    ages: TimeAxis,
    logger: logging.Logger,
    execution: ResolvedExecution | None = None,
    retained_footprint: DeviceBufferFootprint | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    producers: ProfiledSimulationOperations | None = None,
    supplied_frames: SuppliedEntryFrames | None = None,
    original_n_agents: int | None = None,
) -> None:
    """Validate a complete call with two host summaries and ordered diagnostics.

    The first read supplies exact cohort metadata and discrete validity before
    any constraint is composed. The second reads reduced feasibility and
    transition flags. Invalid data or user-law errors select the original
    serial diagnostic path; admission and backend resource failures propagate.
    A budgeted call keeps its user-law executables in `producers`, which a Model
    passes so they are reused across its calls and freed with it; without one,
    they live for this call only.

    Structural initial-condition validation always runs. Numerical feasibility
    and transition checks follow the explicit call policy.
    """
    memory = _preflight_memory(
        execution=execution,
        retained_footprint=retained_footprint,
        producers=producers,
        initial_conditions=initial_conditions,
        flat_params=flat_params,
        regimes=regimes,
        regime_names_to_ids=regime_names_to_ids,
        ages=ages,
        supplied_frames=supplied_frames,
    )
    if not validation_enabled(logger):
        try:
            _, memory = _read_initial_cohorts(
                initial_conditions=initial_conditions,
                regimes=regimes,
                regime_names_to_ids=regime_names_to_ids,
                ages=ages,
                memory=memory,
            )
        except _SerialValidationRequired:
            _admitted_initial_states(
                initial_conditions=initial_conditions,
                regimes=regimes,
                regime_names_to_ids=regime_names_to_ids,
                ages=ages,
            )
        _, memory = _initial_own_member(
            initial_conditions=initial_conditions,
            regimes=regimes,
            regime_names_to_ids=regime_names_to_ids,
            memory=memory,
        )
        with contextlib.closing(
            _ValidationSummary(
                producers=producers,
                process_grid_resolver=process_grid_resolver,
            )
        ) as summary:
            validate_off_grid_transitions(
                regimes=regimes,
                flat_params=flat_params,
                ages=ages,
                logger=logger,
                mandatory_only=True,
                summary=summary,
                process_grid_resolver=process_grid_resolver,
                memory=memory,
            )
        return
    action_grid_resolver = PreflightActionGrids(build=_build_flat_action_grid)
    summary = _ValidationSummary(
        producers=producers,
        process_grid_resolver=process_grid_resolver,
    )
    speculative_error: Exception | None = None
    try:
        try:
            cohorts, memory = _read_initial_cohorts(
                initial_conditions=initial_conditions,
                regimes=regimes,
                regime_names_to_ids=regime_names_to_ids,
                ages=ages,
                memory=memory,
            )
            if memory is not None:
                memory = memory.with_unit_closed()
            (_, action_grid_resolver), memory = _collect_feasibility_errors(
                original_n_agents=original_n_agents,
                initial_states=frozendict(
                    {
                        name: value
                        for name, value in initial_conditions.items()
                        if name not in {"regime_id", "own_member"}
                    }
                ),
                regime_id_arr=initial_conditions["regime_id"],
                regime_names_to_ids=regime_names_to_ids,
                regimes=regimes,
                flat_params=flat_params,
                ages=ages,
                cohorts=cohorts,
                summary=summary,
                process_grid_resolver=process_grid_resolver,
                action_grid_resolver=action_grid_resolver,
                memory=memory,
                supplied_frames=supplied_frames,
            )
            memory = validate_transitions(
                regimes=regimes,
                flat_params=flat_params,
                ages=ages,
                logger=logger,
                summary=summary,
                process_grid_resolver=process_grid_resolver,
                memory=memory,
            )
            accepted, memory = summary.valid(memory=memory)
            if accepted:
                memory = validate_off_grid_transitions(
                    regimes=regimes,
                    flat_params=flat_params,
                    ages=ages,
                    logger=logger,
                    mandatory_only=True,
                    summary=summary,
                    process_grid_resolver=process_grid_resolver,
                    memory=memory,
                )
        except UnsupportedOperationError, OffGridStateError:
            raise
        except ExecutionPlanningError, MemoryError, jax.errors.JaxRuntimeError:
            raise
        # Re-evaluate user-law failures in legacy order; resource failures,
        # unsupported checks and hint violations never enter this diagnostic
        # retry, and the retry never ends quietly: below, a failure it does
        # not reproduce is raised as it was.
        except BeartypeException:
            raise
        # The summary declined a check it cannot run reduced: the serial
        # route runs it, and nothing failed.
        except _SerialValidationRequired:
            accepted = False
        except Exception as error:  # noqa: BLE001 - raised after the serial pass
            speculative_error = error
            accepted = False
    finally:
        summary.close()
    if accepted:
        return
    # The summary's close ends the unit the summary pass ran in.
    if memory is not None:
        memory = memory.with_unit_closed()
    # The speculative error's traceback holds this frame, so the name is
    # cleared on every exit: a reference cycle would keep the pass's
    # arrays alive until the cyclic collector runs.
    try:
        try:
            memory = validate_initial_conditions(
                original_n_agents=original_n_agents,
                initial_conditions=initial_conditions,
                regimes=regimes,
                regime_names_to_ids=regime_names_to_ids,
                flat_params=flat_params,
                ages=ages,
                process_grid_resolver=process_grid_resolver,
                action_grid_resolver=action_grid_resolver,
                memory=memory,
                supplied_frames=supplied_frames,
            )
        except InvalidInitialConditionsError as error:
            raise_or_warn(logger=logger, error=error)
        memory = _validate_transition_sequence(
            regimes=regimes,
            flat_params=flat_params,
            ages=ages,
            logger=logger,
            summary=None,
            process_grid_resolver=process_grid_resolver,
            simulation_memory=memory,
            simulation_producers=producers,
        )
        with contextlib.closing(
            _ValidationSummary(
                producers=producers,
                process_grid_resolver=process_grid_resolver,
            )
        ) as summary:
            validate_off_grid_transitions(
                regimes=regimes,
                flat_params=flat_params,
                ages=ages,
                logger=logger,
                mandatory_only=True,
                summary=summary,
                process_grid_resolver=process_grid_resolver,
                memory=memory,
            )
        if speculative_error is not None:
            raise speculative_error
    finally:
        speculative_error = None


def transition_preflight_memory(
    *,
    execution: ResolvedExecution | None,
    producers: ProfiledSimulationOperations,
    flat_params: FlatParams,
    regimes: frozendict[RegimeName, Regime],
    regime_names_to_ids: RegimeNamesToIds,
    ages: TimeAxis,
) -> SimulationMemory | None:
    """Admit transition checks that run before any solution or agent exists.

    The owner charges the parameters and model-owned grids as live inputs and
    keeps every admitted producer in the model's `producers`, so a retained model
    reuses them. `None` for an execution without a device budget.
    """
    return _preflight_memory(
        execution=execution,
        retained_footprint=measure_buffer_footprint(tree=()),
        producers=producers,
        initial_conditions=frozendict({}),
        flat_params=flat_params,
        regimes=regimes,
        regime_names_to_ids=regime_names_to_ids,
        ages=ages,
    )


def _preflight_memory(
    *,
    execution: ResolvedExecution | None,
    retained_footprint: DeviceBufferFootprint | None,
    producers: ProfiledSimulationOperations | None = None,
    initial_conditions: InitialConditions,
    flat_params: FlatParams,
    regimes: frozendict[RegimeName, Regime],
    regime_names_to_ids: RegimeNamesToIds,
    ages: TimeAxis,
    supplied_frames: SuppliedEntryFrames | None = None,
) -> SimulationMemory | None:
    """Admit new summary buffers against explicit entry and model-owned roots."""
    if execution is None or execution.device_memory_bytes is None:
        return None
    if retained_footprint is None:
        raise ExecutionPlanningError("Budgeted preflight requires entry residency.")
    devices = placed_devices_for_ids(
        submesh_device_ids=(), visible_device_ids=execution.device_ids
    )
    fixed = tuple(
        (
            regime.resolved_fixed_params,
            regime.solution.resolved_fixed_params,
            regime.solution._base_state_action_space.states,  # noqa: SLF001
            regime.solution._base_state_action_space.actions,  # noqa: SLF001
            regime.derived_categorical_code_arrays,
        )
        for regime in regimes.values()  # noqa: MOR002 - residency counts buffers by identity
    )
    memory = SimulationMemory.open(
        budget_bytes=execution.device_memory_bytes,
        devices=devices,
        agent_devices=devices[:1],
        operations=_PREFLIGHT_OPERATIONS,
        budget_note=execution.device_memory_cap_note(),
        producers=ProfiledSimulationOperations() if producers is None else producers,
        inputs=union_buffer_footprints(
            footprints=(
                retained_footprint,
                measure_buffer_footprint(
                    tree=(
                        initial_conditions,
                        flat_params,
                        regime_names_to_ids,
                        ages.values,  # noqa: PD011
                        fixed,
                        ()
                        if supplied_frames is None
                        else supplied_frames.operand_roots,
                    )
                ),
            )
        ),
    )
    memory.check_resident()
    return memory


def _discrete_initial_specs(
    *, regimes: frozendict[RegimeName, Regime], names: tuple[RegimeName, ...]
) -> tuple[_DiscreteInitialSpec, ...]:
    """Describe the legacy code unions without converting scalar regime IDs."""
    info: dict[str, tuple[set[int], set[int]]] = {}
    state_order: list[str] = []
    for regime_name in names:
        regime = regimes[regime_name]
        for state_name in regime.simulation.discrete_state_names:
            grid = regime.simulation.grids[state_name]
            if isinstance(grid, DiscreteGrid):
                if state_name not in info:
                    state_order.append(state_name)
                codes, owners = info.setdefault(state_name, (set(), set()))
                codes.update(grid.codes)
                owners.add(names.index(regime_name))
    return tuple(
        (name, tuple(sorted(info[name][0])), tuple(sorted(info[name][1])))
        for name in state_order
    )


@functools.partial(jax.jit, static_argnames=("discrete_specs",))
def _pack_initial_summary(
    *,
    regime_ids: Int1D,
    age_values: Float1D | Int1D,
    canonical_ids: tuple[jax.Array, ...],
    discrete_values: tuple[jax.Array, ...],
    discrete_specs: tuple[_DiscreteInitialSpec, ...],
) -> Int1D:
    """Pack exact regime/age words and cohort-restricted discrete failure flags."""
    flags = []
    for values, (_, codes, owners) in zip(discrete_values, discrete_specs, strict=True):
        relevant = jnp.isin(regime_ids, jnp.stack([canonical_ids[i] for i in owners]))
        invalid = ~jnp.isin(values, jnp.array(codes, dtype=jnp.int32))
        flags.append(jnp.any(relevant & invalid))
    return jnp.concatenate(
        (
            jnp.stack(canonical_ids).astype(jnp.int32),
            regime_ids,
            jax.lax.bitcast_convert_type(age_values, jnp.int32).reshape(-1),
            jnp.stack(flags).astype(jnp.int32)
            if flags
            else jnp.empty(0, dtype=jnp.int32),
        )
    )


def _read_initial_cohorts(
    *,
    initial_conditions: InitialConditions,
    regimes: frozendict[RegimeName, Regime],
    regime_names_to_ids: RegimeNamesToIds,
    ages: TimeAxis,
    memory: SimulationMemory | None,
) -> tuple[_InitialCohorts, SimulationMemory | None]:
    """Read one lossless metadata vector before any feasibility composition."""
    regime_ids = initial_conditions.get("regime_id")
    age_values = initial_conditions.get("age")
    if (
        not isinstance(regime_ids, jax.Array)
        or regime_ids.dtype != jnp.int32
        or not isinstance(age_values, jax.Array)
        or age_values.dtype
        != (jnp.int32 if coordinate_kind(ages) == "period" else canonical_float_dtype())
        or regime_ids.ndim != 1
        or not regime_ids.size
        or any(
            not isinstance(value, jax.Array)
            or value.shape != regime_ids.shape
            or value.dtype not in (jnp.dtype(jnp.int32), canonical_float_dtype())
            for value in initial_conditions.values()
        )
    ):
        raise _SerialValidationRequired
    names = tuple(
        by_position(items=regimes, position=lambda name: regimes[name].regime_id)
    )
    specs = tuple(
        spec
        for spec in _discrete_initial_specs(regimes=regimes, names=names)
        if spec[0] in initial_conditions
    )
    packed, memory = run_simulation_operation(
        memory=memory,
        function=_pack_initial_summary,
        arguments=frozendict(
            {
                "regime_ids": regime_ids,
                "age_values": age_values,
                "canonical_ids": values_in_order(
                    mapping=regime_names_to_ids, names=names
                ),
                "discrete_values": tuple(
                    initial_conditions[name] for name, _, _ in specs
                ),
            }
        ),
        static_arguments=frozendict({"discrete_specs": specs}),
    )
    # Copy metadata to host-owned storage before dropping the device summary.
    host = np.asarray(packed).copy()
    count = regime_ids.size
    ids = host[: len(names)]
    agents = host[len(names) : len(names) + count]
    age_start = len(names) + count
    age_stop = (
        age_start + count * age_values.dtype.itemsize // np.dtype(np.int32).itemsize
    )
    host_ages = host[age_start:age_stop].view(age_values.dtype)
    if not np.isin(agents, ids).all():
        raise _SerialValidationRequired
    indices = {
        name: tuple(np.flatnonzero(agents == code).tolist())
        for name, code in zip(names, ids, strict=True)
    }
    required = set(PSEUDO_STATE_NAMES)
    known = set(PSEUDO_STATE_NAMES)
    for name, regime in regimes.items():
        known.update(regime.simulation.state_names)
        if indices[name]:
            required.update(regime.simulation.state_names)
    provided = set(initial_conditions) - {"regime_id", "own_member"}
    if required - provided or provided - known:
        raise _SerialValidationRequired
    host_periods, on_grid = resolve_initial_periods(ages=ages, initial_ages=host_ages)
    if not on_grid.all():
        raise _SerialValidationRequired
    periods = tuple(host_periods.tolist())
    if (
        any(
            not np.isin(
                np.asarray(host_periods)[np.asarray(members, dtype=np.intp)]
                + stage_position(ages=ages, regime=name),
                regimes[name].active_periods,
            ).all()
            for name, members in indices.items()
        )
        or host[age_stop:].any()
    ):
        raise _SerialValidationRequired
    return _InitialCohorts(indices=frozendict(indices), periods=periods), memory


def resolve_initial_periods(
    *, ages: TimeAxis, initial_ages: jax.Array | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve each initial age to the period the simulation starts it in.

    Evaluates the simulation's own starting-period rule on the host with NumPy.
    The grid is built from `ages.exact_values` with the same float rounding that
    produces `ages.values`, so it equals the device grid without reading it back.
    Ages and grid are cast to the canonical float dtype the simulation compares
    them in, so a grid age resolves to its period whatever float conversion
    produced it, and admission, validation and simulation agree on each
    agent's starting period. No device operation runs.

    Args:
        ages: TimeAxis for the model.
        initial_ages: One initial age per agent.

    Returns:
        Host arrays of each agent's period index and of whether its age is a
        grid point. The period of an off-grid age is meaningless.

    """
    if coordinate_kind(ages) == "period":
        # An agent enters at the first step of its period and first acts in
        # its regime's own stage.
        n_stages = stages_per_period(ages)
        values = np.asarray(initial_ages)
        valid = (values >= 0) & (values < step_count(ages) // n_stages)
        if values.dtype.kind not in "iu":
            valid = np.zeros(values.shape, dtype=bool)
        return (values * n_stages).astype(np.int32), valid
    dtype = canonical_float_dtype()
    periods, on_grid, _ = population_operations.match_starting_periods(
        initial_ages=np.asarray(initial_ages, dtype=dtype),
        age_values=np.asarray([float(age) for age in ages.exact_values], dtype=dtype),
        xp=np,
    )
    return np.asarray(periods), np.asarray(on_grid)


def canonicalize_initial_conditions[W: CanonicalArrayWriter | None](
    *,
    initial_conditions: UserInitialConditions,
    regimes: frozendict[RegimeName, Regime],
    array_writer: W,
    ages: TimeAxis | None = None,
    unread_names: frozenset[str] = frozenset(),
) -> tuple[InitialConditions, W]:
    """Cast every initial-conditions array to its canonical pylcm dtype.

    This is pylcm's simulation input boundary: `"regime_id"` and discrete
    states cast to `int32`; `"age"` and continuous states cast to the canonical
    float dtype. Keys that match no model state are cast by their array kind
    (integer arrays to `int32`, otherwise to canonical float) and left for
    `validate_initial_conditions` to report. Downstream validation and the
    simulate stack receive canonical-dtype arrays and do not re-cast.

    Args:
        initial_conditions: Mapping of state names (plus `"regime_id"`) to
            user-supplied arrays of any integer or floating dtype.
        regimes: Immutable mapping of regime names to internal regime
            instances, used to classify each state as discrete or continuous.
        unread_names: Names removed as post-decision shocks in at least one
            regime. Drop their supplied columns only when no simulation regime
            retains the name as a state.

    Returns:
        Mapping of the remaining keys to JAX arrays at their canonical dtype.

    """
    discrete_state_names = {
        state_name
        for regime in regimes.values()
        for state_name, grid in regime.simulation.grids.items()
        if isinstance(grid, DiscreteGrid)
    }
    known_state_names = {
        state_name
        for regime in regimes.values()
        for state_name in regime.simulation.grids
    }
    canonical: dict[str, FloatND | IntND] = {}
    for name, value in initial_conditions.items():
        if name in unread_names and name not in known_state_names:
            continue
        if (
            name == "regime_id"
            or name in discrete_state_names
            or (
                name == "age" and ages is not None and coordinate_kind(ages) == "period"
            )
        ):
            canonical[name], array_writer = safe_to_int_dtype_with_writer(
                value=value, name=name, array_writer=array_writer
            )
        elif name == "age" or name in known_state_names:
            canonical[name], array_writer = safe_to_float_dtype_with_writer(
                value=value, name=name, array_writer=array_writer
            )
        elif np.asarray(value).dtype.kind in "iu":
            canonical[name], array_writer = safe_to_int_dtype_with_writer(
                value=value, name=name, array_writer=array_writer
            )
        else:
            canonical[name], array_writer = safe_to_float_dtype_with_writer(
                value=value, name=name, array_writer=array_writer
            )
    return frozendict(canonical), array_writer


def build_initial_states(
    *,
    initial_states: frozendict[StateName, Float1D | Int1D],
    regimes: frozendict[RegimeName, Regime],
    device_ids: tuple[int, ...] = (),
    memory: SimulationMemory | None = None,
) -> tuple[StatesPerRegime, SimulationMemory | None]:
    """Build the regime-keyed state carrier from user-provided initial states.

    For each regime, copies provided states and fills missing ones with
    `jnp.nan` (continuous) or `MISSING_CAT_CODE` (discrete). If a state has been
    declared as distributed, the initial states will also be distributed over the
    available devices.

    Args:
        initial_states: Mapping of state names to arrays.
        regimes: Immutable mapping of regime names to internal regime
            instances.
        device_ids: The model's device ids, ascending. Empty names every
            device JAX reports.
        memory: Admission owner of the budgeted route.

    Returns:
        Nested immutable mapping `{regime_name: {state_name: array}}`, with the
        next memory.

    """
    if memory is not None:
        return _build_admitted_initial_states(
            initial_states=initial_states, regimes=regimes, memory=memory
        )
    (n_agents,) = {len(array) for array in initial_states.values()}
    states_per_regime: dict[RegimeName, frozendict[StateName, Float1D | Int1D]] = {}

    sharding = agent_array_sharding(
        regimes=regimes, n_agents=n_agents, device_ids=device_ids
    )
    for regime_name, regime in regimes.items():
        regime_states: dict[StateName, Float1D | Int1D] = {}
        for state_name in regime.simulation.state_names:
            grid = regime.simulation.grids[state_name]
            if isinstance(grid, DiscreteGrid):
                # Cast user-supplied discrete states to the grid's index
                # dtype so every period's argmax sees a single signature
                # for that state.
                target_dtype = grid.to_jax().dtype
                if state_name in initial_states:
                    regime_states[state_name] = initial_states[state_name].astype(
                        target_dtype
                    )
                else:
                    regime_states[state_name] = jnp.full(
                        n_agents, MISSING_CAT_CODE, dtype=target_dtype
                    )
            elif state_name in initial_states:
                # Cast user-supplied continuous states to the canonical float
                # dtype so the simulate state pool has one signature across
                # periods regardless of the user-supplied dtype.
                regime_states[state_name] = safe_to_float_dtype(
                    value=initial_states[state_name],
                    name=f"initial_states.{state_name}",
                )
            else:
                regime_states[state_name] = jnp.full(
                    n_agents, jnp.nan, dtype=canonical_float_dtype()
                )
            regime_states[state_name] = jax.device_put(
                regime_states[state_name], device=sharding
            )
        states_per_regime[regime_name] = frozendict(regime_states)

    return frozendict(states_per_regime), None


def _admitted_continuous_carrier(
    *, value: Float1D | Int1D, name: StateName, memory: SimulationMemory
) -> tuple[jax.Array, SimulationMemory]:
    """Range-check a continuous column on the host, then admit its device upload.

    The cast writes exactly once, after the range check; the writer admits
    against the current memory, and the next memory holds the column as
    `SimulationMemory.run` does.
    """
    column, writer = safe_to_float_dtype_with_writer(
        value=value,
        name=f"initial_states.{name}",
        array_writer=_CarrierWriter(memory=memory),
    )
    return column, writer.memory


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CarrierWriter:
    """Admit a range-checked carrier column against the memory it holds."""

    memory: SimulationMemory
    """Every owner the next column is admitted against."""

    def with_written(
        self, *, value: np.ndarray | jax.Array, dtype: np.dtype, name: str
    ) -> tuple[jax.Array, Self]:
        """Cast one column on its device; return it and the writer holding it."""
        del name
        column, _ = self.memory.run(
            function=_cast_carrier,
            arguments=frozendict(
                {"value": read_only_host_array(value=value, dtype=dtype)}
            ),
            agent_arg_names=("value",),
            static_arguments=frozendict({"dtype": dtype.str}),
            agent_outputs=True,
        )
        return column, dataclasses.replace(
            self, memory=self.memory.with_held(tree=column)
        )


def _build_admitted_initial_states(
    *,
    initial_states: frozendict[StateName, Float1D | Int1D],
    regimes: frozendict[RegimeName, Regime],
    memory: SimulationMemory,
) -> tuple[StatesPerRegime, SimulationMemory]:
    """Build only after known owners fit; each fill/cast has its actual profile."""
    memory = memory.with_held(tree=initial_states)
    memory.check_resident()
    template = initial_states["age"]
    states_per_regime = {}
    for regime_name, regime in regimes.items():
        columns = {}
        for name in regime.simulation.state_names:
            discrete = isinstance(regime.simulation.grids[name], DiscreteGrid)
            dtype = np.dtype(jnp.int32 if discrete else canonical_float_dtype())
            if name not in initial_states:
                column, memory = memory.run(
                    function=_fill_carrier,
                    arguments=frozendict({"template": template}),
                    agent_arg_names=("template",),
                    static_arguments=frozendict(
                        {
                            "dtype": dtype.str,
                            "fill_value": MISSING_CAT_CODE
                            if discrete
                            else float("nan"),
                        }
                    ),
                    agent_outputs=True,
                )
            elif discrete:
                column, memory = memory.run(
                    function=_cast_carrier,
                    arguments=frozendict({"value": initial_states[name]}),
                    agent_arg_names=("value",),
                    static_arguments=frozendict({"dtype": dtype.str}),
                    agent_outputs=True,
                )
            else:
                column, memory = _admitted_continuous_carrier(
                    value=initial_states[name], name=name, memory=memory
                )
            columns[name] = column
        states_per_regime[regime_name] = frozendict(columns)
    return frozendict(states_per_regime), memory


def _cast_carrier(*, value: jax.Array, dtype: str) -> jax.Array:
    """Preserve the canonical column cast inside its admitted executable."""
    return value.astype(np.dtype(dtype))


def _fill_carrier(
    *, template: jax.Array, dtype: str, fill_value: float | int
) -> jax.Array:
    """Allocate one missing column at the exact agent extent and canonical dtype.

    `fill_value` is the missing marker in the column's own kind: NaN for a
    continuous state, `MISSING_CAT_CODE` for a discrete one.
    """
    return jnp.full(template.shape[0], fill_value, dtype=np.dtype(dtype))


def pad_initial_conditions_to_multiple(
    *,
    initial_conditions: InitialConditions,
    multiple: int,
) -> tuple[InitialConditions, int]:
    """Pad `initial_conditions`' leading axis up to the next multiple of `multiple`.

    Two simulate paths need the agent axis aligned to a fixed block size:
    distributed grids shard it across the visible devices (the shard must divide
    the axis evenly), and single-device chunking runs fixed-size passes (every
    chunk must match the AOT-compiled shape). Both reduce to padding the leading
    axis up to the next multiple of one number — the device count or the chunk
    size — adding at most `multiple - 1` rows. Callers pick any `n_agents` and
    pylcm aligns it internally, dropping the pad rows on the way out.

    Pad rows duplicate the last real agent — they pass validation automatically
    (the last real row already did) and produce identical simulate-side outputs
    in their assigned regime, which are then trimmed in `simulate` before
    constructing `SimulationResult`.

    Args:
        initial_conditions: Canonicalized initial conditions (state arrays keyed
            by name, plus `regime_id`).
        multiple: Block size the leading axis is padded up to a multiple of. A
            `multiple` of `1` (single-device, single pass) — or any value that
            already divides the count — is a no-op.

    Returns:
        Tuple of `(padded_initial_conditions, original_n_agents)`. Returns the
        original mapping unchanged and the existing length when `multiple` already
        divides the count.

    """
    (original_n_agents,) = {len(array) for array in initial_conditions.values()}
    if multiple <= 1 or original_n_agents % multiple == 0:
        return initial_conditions, original_n_agents
    pad = multiple - (original_n_agents % multiple)
    padded: dict[str, jax.Array] = {}
    for name, arr in initial_conditions.items():
        # Duplicate the last agent's row `pad` times along the leading axis.
        pad_block = jnp.repeat(arr[-1:], pad, axis=0)
        padded[name] = jnp.concatenate([arr, pad_block], axis=0)
    return frozendict(padded), original_n_agents


def trim_pad_from_raw_results(
    *,
    raw_results: frozendict[RegimeName, frozendict[int, PeriodRegimeSimulationData]],
    original_n_agents: int,
    memory: SimulationMemory | None = None,
) -> tuple[
    frozendict[RegimeName, frozendict[int, PeriodRegimeSimulationData]],
    SimulationMemory | None,
]:
    """Slice every per-agent array in `raw_results` back to `original_n_agents`.

    The simulate dispatch runs against a padded leading axis (see
    `pad_initial_conditions_to_multiple`); this drops the trailing pad rows so
    `SimulationResult` and downstream consumers see only the user's real agents.
    No-op for any period whose leading-axis length already equals
    `original_n_agents`.

    Args:
        raw_results: Immutable nested mapping `regime_name -> period ->
            PeriodRegimeSimulationData` produced by the simulate loop.
        original_n_agents: Agent count from the user's `initial_conditions`
            before any pylcm-internal padding.
        memory: Admission owner of the budgeted route.

    Returns:
        New immutable mapping with the trailing pad rows removed from EVERY
        per-agent field of `PeriodRegimeSimulationData`, with the next memory.

    Note:
        The fields are read off the dataclass rather than enumerated here. An
        enumeration is a second copy of the structure's definition that nothing
        keeps in step, and a field it omits is carried through at its padded
        width — a leaf padded to the batch multiple against a shorter
        `_in_regime` mask, which `to_dataframe` then indexes out of bounds.
        Deriving the list means a field added to the structure is trimmed
        without editing this function.

    """
    trimmed: dict[RegimeName, frozendict[int, PeriodRegimeSimulationData]] = {}
    field_names = [f.name for f in dataclasses.fields(PeriodRegimeSimulationData)]
    for regime_name, periods in raw_results.items():
        new_periods: dict[int, PeriodRegimeSimulationData] = {}
        for period, data in periods.items():
            if data.V_arr.shape[0] == original_n_agents:
                new_periods[period] = data
                continue
            sliced: dict[str, ValueND | frozendict[str, ValueND]] = {}
            for name in field_names:
                value = getattr(data, name)
                # `actions` and `states` are name -> array mappings; every other
                # field is a per-agent array with agents on the leading axis.
                if isinstance(value, Mapping):
                    entries: dict[str, ValueND] = {}
                    for k, v in value.items():
                        entries[k], memory = slice_array(
                            array=v, start=0, stop=original_n_agents, memory=memory
                        )
                    sliced[name] = frozendict(entries)
                else:
                    sliced[name], memory = slice_array(
                        array=value, start=0, stop=original_n_agents, memory=memory
                    )
            new_periods[period] = dataclasses.replace(data, **sliced)
        trimmed[regime_name] = frozendict(new_periods)
    return frozendict(trimmed), memory


def agent_array_sharding(
    *,
    regimes: frozendict[RegimeName, Regime],
    n_agents: int,
    device_ids: tuple[int, ...] = (),
) -> jax.sharding.Sharding:
    """Return the model-wide device sharding for per-agent simulation arrays.

    Agents propagate across regime transitions inside the simulate loop, so
    every regime's per-agent arrays must carry the same device sharding —
    otherwise an AOT-compiled program lowered with one regime's sharding rejects
    the inputs it receives from another. Bound calls use the forward runtime's
    devices, including explicit agent sharding without distributed solve grids.
    Unbound callers retain solve-derived legacy placement. A model never simulates
    on a device outside its selected set.

    Args:
        regimes: Immutable mapping of regime names to internal regime instances.
        n_agents: Number of simulated agents (per simulate dispatch — the
            chunk size when agent-batching).
        device_ids: The model's device ids, ascending. Empty names every
            device JAX reports.

    Returns:
        The common agent `NamedSharding` for distributed forward execution,
        or the selected single-device sharding for a non-distributed call.

    """
    devices = simulation_agent_devices(regimes=regimes, device_ids=device_ids)
    distributes_any = len(devices) > 1 or any(
        regime.solution.sharded_state_names for regime in regimes.values()
    )
    if not distributes_any:
        return jax.sharding.make_single_device_sharding(devices[0])
    if n_agents % len(devices) != 0:
        # Defensive: `Model.simulate` rounds the chunk size up to a device
        # multiple and pads the population to a chunk multiple, so every
        # dispatch divides evenly. A non-multiple count signals direct/internal
        # misuse.
        raise PyLCMError(
            "When distributing agents, the number of agents per simulate "
            "dispatch must be a multiple of the available devices. "
            f"Agents: {n_agents} Available Devices: {len(devices)}"
        )
    mesh = jax.make_mesh(
        (len(devices),), ("X"), (jax.sharding.AxisType.Auto,), devices=devices
    )
    return jax.NamedSharding(mesh=mesh, spec=jax.P("X"))


def validate_initial_conditions(
    *,
    initial_conditions: InitialConditions,
    regimes: frozendict[RegimeName, Regime],
    regime_names_to_ids: RegimeNamesToIds,
    flat_params: FlatParams,
    ages: TimeAxis,
    process_grid_resolver: ProcessGridResolver | None = None,
    action_grid_resolver: PreflightActionGrids | None = None,
    memory: SimulationMemory | None = None,
    supplied_frames: SuppliedEntryFrames | None = None,
    original_n_agents: int | None = None,
) -> SimulationMemory | None:
    """Validate initial conditions (regimes, states, and feasibility).

    Checks that:
    1. `"regime_id"` is present, non-empty, and contains only valid regime IDs
    2. All required state names (across all regimes) are provided, with no extras
    3. All arrays have the same length
    4. Discrete state values are valid codes
    5. Each agent has at least one feasible action combination
    6. Agents starting in a collective regime declare the role they occupy
       wherever a reachable gated edge routes by member, exactly as
       `simulate` demands it

    Args:
        initial_conditions: Mapping of state names (plus `"regime_id"`) to arrays.
        regimes: Immutable mapping of regime names to internal regime
            instances.
        regime_names_to_ids: Immutable mapping of regime names to integer IDs.
        flat_params: Immutable mapping of regime names to flat parameter mappings.
        ages: TimeAxis for the model.

    Returns:
        The next memory.

    Raises:
        InvalidInitialConditionsError: If any validation check fails.

    """
    initial_states, regime_arr = _admitted_initial_states(
        initial_conditions=initial_conditions,
        regimes=regimes,
        regime_names_to_ids=regime_names_to_ids,
        ages=ages,
    )
    (feasibility_errors, _), memory = _collect_feasibility_errors(
        original_n_agents=original_n_agents,
        supplied_frames=supplied_frames,
        initial_states=initial_states,
        regime_id_arr=regime_arr,
        regime_names_to_ids=regime_names_to_ids,
        regimes=regimes,
        flat_params=flat_params,
        ages=ages,
        process_grid_resolver=process_grid_resolver,
        action_grid_resolver=action_grid_resolver,
        memory=memory,
    )
    if feasibility_errors:
        raise NoFeasibleActionError(format_messages(feasibility_errors))
    # `simulate` demands each collective start's role right after this preflight;
    # asking here keeps the validator's verdict the simulation's.
    _, memory = _initial_own_member(
        initial_conditions=initial_conditions,
        regimes=regimes,
        regime_names_to_ids=regime_names_to_ids,
        memory=memory,
    )
    return memory


def initial_conditions_feasibility_mask(
    *,
    initial_conditions: InitialConditions,
    regimes: frozendict[RegimeName, Regime],
    regime_names_to_ids: RegimeNamesToIds,
    flat_params: FlatParams,
    ages: TimeAxis,
    process_grid_resolver: ProcessGridResolver | None = None,
    supplied_frames: SuppliedEntryFrames | None = None,
) -> Bool1D:
    """Return the per-agent feasibility mask of canonical initial conditions.

    Structural and discrete-state validity, and the role declaration a
    collective start needs, are preconditions of the mask and raise;
    feasibility itself is reported per agent. An agent is feasible
    when at least one combination of its regime's declared action-grid points
    satisfies every constraint jointly, or, in an action-free regime, when
    every state-only constraint holds. An agent starting where its regime's
    composition action decides in the current period is feasible; the simulation
    judges it. The mask
    is computed eagerly on the default device without device-memory admission
    or agent padding.

    Args:
        initial_conditions: Mapping of state names (plus `"regime_id"`) to arrays.
        regimes: Immutable mapping of regime names to internal regime
            instances.
        regime_names_to_ids: Immutable mapping of regime names to integer IDs.
        flat_params: Immutable mapping of regime names to flat parameter mappings.
        ages: TimeAxis for the model.
        process_grid_resolver: Resolver for runtime-generated process grids.

    Returns:
        Boolean array of shape `(n_agents,)`, `True` exactly for the feasible
        agents, in the order of the supplied rows.

    Raises:
        InvalidInitialConditionsError: If the regime IDs, state names, shapes,
            ages or discrete codes are invalid.

    """
    initial_states, regime_arr = _admitted_initial_states(
        initial_conditions=initial_conditions,
        regimes=regimes,
        regime_names_to_ids=regime_names_to_ids,
        ages=ages,
    )
    _initial_own_member(
        initial_conditions=initial_conditions,
        regimes=regimes,
        regime_names_to_ids=regime_names_to_ids,
    )
    mask = np.ones(int(regime_arr.shape[0]), dtype=bool)
    for regime_name, regime in regimes.items():
        agent_indices = tuple(
            np.flatnonzero(
                np.asarray(regime_arr) == int(regime_names_to_ids[regime_name])
            ).tolist()
        )
        if not agent_indices:
            continue
        regime_params = _merged_regime_params(
            regime=regime, regime_name=regime_name, flat_params=flat_params
        )
        for regime_view, view_indices in _regime_views_by_start_pool(
            regime=regime,
            initial_states=initial_states,
            agent_indices=agent_indices,
            ages=ages,
        ):
            (verdict, _), _ = _regime_feasibility_mask(
                supplied_frames=supplied_frames,
                regime=regime_view,
                regime_name=regime_name,
                initial_states=initial_states,
                agent_indices=view_indices,
                regime_params=regime_params,
                ages=ages,
                process_grid_resolver=process_grid_resolver,
            )
            # Without a summary the producer always returns a verdict.
            assert verdict is not None  # noqa: S101
            mask[np.asarray(view_indices, dtype=np.intp)] = np.asarray(verdict.feasible)
    return jnp.asarray(mask)


def _admitted_initial_states(
    *,
    initial_conditions: InitialConditions,
    regimes: frozendict[RegimeName, Regime],
    regime_names_to_ids: RegimeNamesToIds,
    ages: TimeAxis,
) -> tuple[frozendict[StateName, FloatND | IntND], Int1D]:
    """Return the initial states and regime IDs once their structure is admitted.

    Checks, in order, that `"regime_id"` is present and holds valid IDs, that
    every agent's regime states are supplied with no extras and equal
    lengths at ages on the grid where the regime is active, and that discrete
    states hold valid codes.

    Raises:
        InvalidInitialConditionsError: If any of these checks fails.

    """
    # Build reverse lookup from regime IDs to names. `regime_names_to_ids`
    # values are `ScalarInt` (jax 0-d arrays), which can't serve as dict
    # keys directly; `invert_regime_ids` coerces them to Python `int`.
    regime_ids_to_names = invert_regime_ids(regime_names_to_ids)

    regime_arr = initial_conditions.get("regime_id")
    if regime_arr is None:
        raise InvalidInitialConditionsError(
            format_messages(("'regime_id' must be provided in initial_conditions.",))
        )

    # Vectorized regime ID validity check
    valid_ids_arr = jnp.array(sorted(regime_ids_to_names))
    invalid_mask = ~jnp.isin(regime_arr, valid_ids_arr)
    if jnp.any(invalid_mask):
        invalid_ids = sorted({int(i) for i in jnp.unique(regime_arr[invalid_mask])})
        raise InvalidInitialConditionsError(
            format_messages(
                (
                    (
                        f"Invalid regime IDs {invalid_ids}. "
                        f"Valid IDs: {sorted(regime_ids_to_names.keys())}"
                    ),
                )
            )
        )

    # `own_member` names a role rather than a state, so it is excluded
    # alongside `regime_id` — the structural check below reports any key that
    # is not a state of the regime the agent starts in.
    initial_states = frozendict(
        {
            k: v
            for k, v in initial_conditions.items()
            if k not in {"regime_id", "own_member"}
        }
    )

    # Validate regime names and state names/shapes first; early-exit on errors so that
    # downstream checks (discrete codes, feasibility) can assume correct names.
    structural_errors = _collect_structural_errors(
        initial_states=initial_states,
        regime_id_arr=regime_arr,
        regime_ids_to_names=regime_ids_to_names,
        regime_names_to_ids=regime_names_to_ids,
        regimes=regimes,
        ages=ages,
    )
    if structural_errors:
        raise InvalidInitialConditionsError(format_messages(structural_errors))

    _validate_discrete_state_values(
        initial_states=initial_states,
        regimes=regimes,
        regime_id_arr=regime_arr,
        regime_names_to_ids=regime_names_to_ids,
    )
    return initial_states, regime_arr


def _regimes_reachable_from(
    *, start: RegimeName, reachability: PhaseReachability
) -> frozenset[RegimeName]:
    """Return `start` and every regime an agent starting there can end up in.

    The walk is over the construction-time graph's period-union, so a regime
    stays in the closure when any period retains the edge that leads to it.
    That is the conservative direction for a question about what an agent
    might yet encounter.

    Args:
        start: The regime an agent begins in.
        reachability: The simulate phase's static regime graph.

    Returns:
        Frozen set of reachable regime names, including `start` itself.

    """
    closure = {start}
    frontier = [start]
    while frontier:
        for target in reachability.union_targets(source=frontier.pop()):
            if target not in closure:
                closure.add(target)
                frontier.append(target)
    return frozenset(closure)


def _initial_own_member(
    *,
    initial_conditions: InitialConditions,
    regimes: frozendict[RegimeName, Regime],
    regime_names_to_ids: RegimeNamesToIds,
    memory: SimulationMemory | None = None,
) -> tuple[Int1D, SimulationMemory | None]:
    """Read and validate each agent's seeded role.

    An agent starting in a collective regime IS one of that regime's
    members, and which one decides where its row goes when the members
    separate. Nothing in the model answers that — a cohort of wives and a cohort of
    husbands are the same states in the same regime — so it is declared, and a
    collective start without it is refused rather than defaulted to whichever
    member happens to be declared first.

    The seed is demanded exactly where the answer turns on it, which is a
    property of the starting regime rather than of the model:

    - A role selects among a composition action's member destinations or an incoming
      decision's source routes, as well as a gated edge's legs. A row keeps its
      role across an ordinary regime transition, so the question is asked over
      the start's forward closure, not over its own decisions alone.
    - A collective start whose closure contains no such edge has no route,
      regime or state projection that can differ by role, and needs no seed —
      a role-routing regime elsewhere in the model decides nothing for it.
    - An agent starting in a singleton regime occupies no role either.

    Both unseeded cases default to `NO_ROLE`.

    Args:
        initial_conditions: The user's flat initial conditions.
        regimes: Immutable mapping of regime names to canonical regimes.
        regime_names_to_ids: Immutable mapping of regime names to codes.
        memory: Admission owner of the budgeted route.

    Returns:
        Each agent's role code, with the next memory.

    Raises:
        InvalidInitialConditionsError: An agent starts with no role in a
            collective regime that can reach one routing by role, or carries a
            code the model's vocabulary does not define.
    """
    regime_ids = initial_conditions["regime_id"]
    role_ids = (
        values_by_position(mapping=regimes, position=lambda regime: regime.regime_id)[
            0
        ].member_names_to_ids
        if regimes
        else frozendict()
    )
    # The member `"self"` occupies no role: a row of a regime whose only member
    # is `"self"` carries `NO_ROLE`, the code an unseeded row already has, so
    # such a regime neither demands nor checks a role.
    all_member_codes = {
        name: tuple(
            role_code(name=member, role_ids=role_ids) for member in regime.members
        )
        for name, regime in regimes.items()
    }
    member_codes = {
        name: codes for name, codes in all_member_codes.items() if NO_ROLE not in codes
    }
    collective_names = by_position(
        items=frozenset(member_codes), position=lambda name: regimes[name].regime_id
    )
    role_routing = frozenset(
        {
            name
            for name, regime in regimes.items()
            if any(len(edge.legs) > 1 for edge in regime.gated_edges.values())
            or any(
                plan.full is not None
                and any(
                    len(targets) > 1
                    for targets in plan.full.definitions[
                        plan.full.root
                    ].composition_action_targets.values()
                )
                for plan in regime.simulation.composition_queries.values()
            )
        }
    )
    reachability = values_by_position(
        mapping=regimes, position=lambda item: item.regime_id
    )[0].simulation.reachability
    starts_needing_a_role = {
        name: sorted(
            _regimes_reachable_from(start=name, reachability=reachability)
            & role_routing
        )
        for name in collective_names
    }
    starts_needing_a_role = {
        name: routes for name, routes in starts_needing_a_role.items() if routes
    }

    declared = initial_conditions.get("own_member")
    if declared is None:
        occupied = []
        for name in collective_names:
            if name not in starts_needing_a_role:
                continue
            is_occupied, memory = run_simulation_operation(
                memory=memory,
                function=population_operations.regime_is_occupied,
                arguments=frozendict(
                    {
                        "regime_ids": regime_ids,
                        "regime_id": regime_names_to_ids[name],
                    }
                ),
                agent_arg_names=("regime_ids",),
            )
            if bool(is_occupied):
                occupied.append(name)
        occupied.sort()
        if occupied:
            reachable_routes = sorted(
                {name for start in occupied for name in starts_needing_a_role[start]}
            )
            msg = (
                f"Agents starting in the collective regime(s) {occupied} need "
                "an `own_member` entry in `initial_conditions`, naming the "
                f"role each one occupies (one of {dict(role_ids)}). They can "
                f"reach the collective regime(s) {reachable_routes}, which "
                "declare routes that differ by member, and "
                "which partner a row is decides which of them it takes — so it "
                "is a modelling decision rather than something the engine may "
                "pick."
            )
            raise InvalidInitialConditionsError(msg)
        return run_simulation_operation(
            memory=memory,
            function=population_operations.default_roles,
            arguments=frozendict({"regime_ids": regime_ids}),
            agent_arg_names=("regime_ids",),
            agent_outputs=True,
        )

    (own_member, roles_known), memory = run_simulation_operation(
        memory=memory,
        function=population_operations.canonical_roles,
        arguments=frozendict(
            {
                "declared": declared,
                "known_role_ids": tuple(role_ids.values()),  # noqa: MOR002 - known ids, compared by membership
            }
        ),
        agent_arg_names=("declared",),
    )
    if not bool(roles_known):
        msg = (
            f"`own_member` carries codes outside the model's role "
            f"vocabulary {dict(role_ids)} (the no-role sentinel {NO_ROLE} is "
            f"also accepted): {own_member.tolist()}."
        )
        raise InvalidInitialConditionsError(msg)

    # The vocabulary is model-wide, so a code being in it does not make it a
    # role of the regime the agent starts in. Checking against that regime's
    # own members is what establishes the invariant routing then keeps:
    # every row in a collective regime carries one of ITS roles, so the leg
    # selection always has a leg to find.
    for name in collective_names:
        codes = member_codes[name]
        mismatch, memory = run_simulation_operation(
            memory=memory,
            function=population_operations.role_mismatch,
            arguments=frozendict(
                {
                    "roles": own_member,
                    "regime_ids": regime_ids,
                    "regime_id": regime_names_to_ids[name],
                    "role_ids": codes,
                }
            ),
            agent_arg_names=("roles", "regime_ids"),
        )
        if bool(mismatch):
            msg = (
                f"Agents starting in the collective regime {name!r} carry an "
                "`own_member` that is not one of its members "
                f"{regimes[name].members}. Roles are model-wide codes, so "
                "a valid code may still name a role this regime does not have."
            )
            raise InvalidInitialConditionsError(msg)
    return own_member, memory


def _merged_regime_params(
    *, regime: Regime, regime_name: RegimeName, flat_params: FlatParams
) -> frozendict[QualifiedName, ParamsLeaf]:
    """Merge a regime's fixed and runtime parameters; the runtime value binds."""
    return frozendict(
        {
            **regime.resolved_fixed_params,
            **regime_kernel_params(flat_params=flat_params, regime_name=regime_name),
        }
    )


def _format_missing_states_message(
    *, missing: frozenset[str], required: frozenset[str]
) -> str:
    """Format an error message for missing initial states.

    Provides a specific hint when 'age' is missing, since users often omit it.

    Args:
        missing: Set of missing state names.
        required: Set of all required state names.

    Returns:
        A formatted error message string.

    """
    parts: list[str] = []
    if "age" in missing:
        parts.append(
            "'age' must be provided in initial_states so the validation "
            "knows each agent's starting age. Example: "
            "initial_states={'age': jnp.array([25.0, 25.0]), ...}"
        )
    missing_model_states = sorted(missing - PSEUDO_STATE_NAMES)
    if missing_model_states:
        parts.append(f"Missing model states: {missing_model_states}.")
    parts.append(f"Required initial states are: {sorted(required)}")
    return " ".join(parts)


def _collect_state_name_errors(
    *,
    initial_states: frozendict[StateName, FloatND | IntND],
    regime_id_arr: Int1D,
    regime_ids_to_names: RegimeIdsToNames,
    regimes: frozendict[RegimeName, Regime],
    valid_regime_names: frozenset[RegimeName],
) -> tuple[str, ...]:
    """Collect errors about missing or unknown state names.

    Only states from regimes that appear in `regime_id_arr` are required. States
    from other regimes are accepted but not mandatory. States that don't belong to
    any regime are flagged as unknown.

    Args:
        initial_states: Mapping of state names to arrays.
        regime_id_arr: Array of integer regime IDs.
        regime_ids_to_names: Immutable mapping of regime integer IDs to regime names.
        regimes: Immutable mapping of regime names to internal regime
            instances.
        valid_regime_names: Set of valid regime names.

    Returns:
        Error message strings (empty if everything is valid).

    """
    errors: list[str] = []

    # All known states (union across all regimes) — used for the "extra" check
    all_known_states: set[str] = set(PSEUDO_STATE_NAMES)
    for regime in regimes.values():
        all_known_states.update(regime.simulation.state_names)

    # Required states — only from regimes agents actually start in
    required_states: set[str] = set(PSEUDO_STATE_NAMES)
    used_ids = jnp.unique(regime_id_arr)
    used_regime_names = {
        regime_ids_to_names[int(i)] for i in used_ids if int(i) in regime_ids_to_names
    } & valid_regime_names
    for regime_name in used_regime_names:
        required_states.update(regimes[regime_name].simulation.state_names)

    provided_states = set(initial_states.keys())

    missing = required_states - provided_states
    if missing:
        errors.append(
            _format_missing_states_message(
                missing=frozenset(missing), required=frozenset(required_states)
            )
        )

    extra = provided_states - all_known_states
    if extra:
        errors.append(
            f"Unknown initial states: {sorted(extra)}. "
            f"Valid states are: {sorted(all_known_states)}"
        )

    return tuple(errors)


def _collect_structural_errors(
    *,
    initial_states: frozendict[StateName, FloatND | IntND],
    regime_id_arr: Int1D,
    regime_ids_to_names: RegimeIdsToNames,
    regime_names_to_ids: RegimeNamesToIds,
    regimes: frozendict[RegimeName, Regime],
    ages: TimeAxis,
) -> tuple[str, ...]:
    """Collect errors about regime names, state names, age values, and array shapes.

    Args:
        initial_states: Mapping of state names to arrays.
        regime_id_arr: Array of integer regime IDs.
        regime_ids_to_names: Immutable mapping of regime integer IDs to regime names.
        regime_names_to_ids: Immutable mapping of regime names to integer IDs.
        regimes: Immutable mapping of regime names to internal regime
            instances.
        ages: TimeAxis for the model.

    Returns:
        List of error message strings (empty if everything is valid).

    """
    errors: list[str] = []

    if regime_id_arr.size == 0:
        errors.append("initial_nodes must not be empty.")

    valid_regime_names = frozenset(regimes)

    errors.extend(
        _collect_state_name_errors(
            initial_states=initial_states,
            regime_id_arr=regime_id_arr,
            regime_ids_to_names=regime_ids_to_names,
            regimes=regimes,
            valid_regime_names=valid_regime_names,
        )
    )

    if initial_states:
        lengths = {name: len(arr) for name, arr in initial_states.items()}
        unique_lengths = set(lengths.values())
        if len(unique_lengths) > 1:
            errors.append(
                f"All initial state arrays must have the same length. "
                f"Got lengths: {lengths}"
            )

    # Early exit before value-level checks if names/shapes are wrong
    if errors:
        return tuple(errors)

    # Validate that all age values are grid points in the active precision.
    age_values = initial_states["age"]
    host_periods, on_grid = resolve_initial_periods(ages=ages, initial_ages=age_values)
    if not on_grid.all():
        invalid_ages = sorted(set(np.asarray(age_values)[~on_grid].tolist()))
        errors.append(
            f"Invalid age values {invalid_ages} in initial_states. "
            f"Valid ages are: {[float(v) for v in ages.exact_values]}"
        )
    else:
        # Validate that each agent's initial regime is declared at their starting age.
        periods = jnp.asarray(host_periods, dtype=jnp.int32)

        active_mask = jnp.ones(regime_id_arr.size, dtype=bool)
        for regime_name, regime in regimes.items():
            in_regime = regime_id_arr == regime_names_to_ids[regime_name]
            period_active = jnp.isin(
                periods + stage_position(ages=ages, regime=regime_name),
                jnp.array(regime.active_periods, dtype=jnp.int32),
            )
            active_mask = active_mask & (~in_regime | period_active)

        if not jnp.all(active_mask):
            invalid_indices = jnp.where(~active_mask)[0].astype(jnp.int32)
            invalid_combos = {
                (regime_ids_to_names[int(regime_id_arr[i])], float(age_values[i]))
                for i in invalid_indices
            }
            details = "\n".join(
                f"  regime '{name}' is not declared at age {age}"
                for name, age in sorted(invalid_combos)
            )
            errors.append(
                f"Agents are assigned to regimes that are not declared "
                f"at their starting age:\n{details}"
            )

    return tuple(errors)


def _collect_feasibility_errors(
    *,
    initial_states: frozendict[StateName, FloatND | IntND],
    regime_id_arr: Int1D,
    regime_names_to_ids: RegimeNamesToIds,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    ages: TimeAxis,
    cohorts: _InitialCohorts | None = None,
    summary: _ValidationSummary | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    action_grid_resolver: PreflightActionGrids | None = None,
    memory: SimulationMemory | None = None,
    supplied_frames: SuppliedEntryFrames | None = None,
    original_n_agents: int | None = None,
) -> tuple[
    tuple[tuple[str, ...], PreflightActionGrids | None], SimulationMemory | None
]:
    """Collect errors about action feasibility for each agent.

    Args:
        initial_states: Mapping of state names to arrays.
        regime_id_arr: Array of integer regime IDs.
        regime_names_to_ids: Immutable mapping of regime names to integer IDs.
        regimes: Immutable mapping of regime names to internal regime
            instances.
        flat_params: Immutable mapping of regime names to flat parameter mappings.
        ages: TimeAxis for the model.

    Returns:
        Error message strings (empty if everything is feasible) and the next
        action grids, with the next memory.

    """
    if original_n_agents is not None and (
        type(original_n_agents) is not int
        or not 0 < original_n_agents <= len(regime_id_arr)
    ):
        raise ExecutionPlanningError(
            "Preflight requires a valid original population size."
        )
    errors: list[str] = []
    # Each regime's check threads the memory and the action grids: regime-id order.
    # The ids are read off the regimes: `regime_names_to_ids` holds device scalars.
    for regime_name in by_position(
        items=regimes, position=lambda name: regimes[name].regime_id
    ):
        regime = regimes[regime_name]
        if cohorts is None:
            regime_id = regime_names_to_ids[regime_name]
            agent_indices = tuple(
                np.flatnonzero(np.asarray(regime_id_arr) == int(regime_id)).tolist()
            )
        else:
            agent_indices = tuple(cohorts.indices[regime_name])
        if original_n_agents is not None:
            agent_indices = tuple(
                index for index in agent_indices if index < original_n_agents
            )
        if not agent_indices:
            continue

        regime_params = _merged_regime_params(
            regime=regime, regime_name=regime_name, flat_params=flat_params
        )
        for regime_view, view_indices in _regime_views_by_start_pool(
            regime=regime,
            initial_states=initial_states,
            agent_indices=agent_indices,
            ages=ages,
            cohorts=cohorts,
        ):
            (msg, action_grid_resolver), memory = _check_regime_feasibility(
                supplied_frames=supplied_frames,
                regime=regime_view,
                regime_name=regime_name,
                initial_states=initial_states,
                agent_indices=view_indices,
                regime_params=regime_params,
                ages=ages,
                cohorts=cohorts,
                summary=summary,
                process_grid_resolver=process_grid_resolver,
                action_grid_resolver=action_grid_resolver,
                memory=memory,
            )
            if msg is not None:
                errors.append(msg)

    return (tuple(errors), action_grid_resolver), memory


def _validate_discrete_state_values(
    *,
    initial_states: frozendict[StateName, SuppliedStateValues],
    regimes: frozendict[RegimeName, Regime],
    regime_id_arr: Int1D,
    regime_names_to_ids: RegimeNamesToIds,
) -> None:
    """Validate that discrete state values are valid codes.

    Only check agents in regimes that actually have the state.

    Args:
        initial_states: Mapping of state names to arrays.
        regimes: Immutable mapping of regime names to internal regime
            instances.
        regime_id_arr: Array of regime IDs for each agent.
        regime_names_to_ids: Mapping from regime names to integer IDs.

    Raises:
        InvalidInitialConditionsError: If any discrete state contains invalid codes.

    """
    # Build per-state: valid codes + regime IDs that have this state.
    # `regime_id` is `ScalarInt` (a 0-d jax array); coerce to Python `int`
    # before set insertion.
    discrete_info: dict[str, tuple[set[int], set[int]]] = {}
    for regime_name, regime in regimes.items():
        regime_id = int(regime_names_to_ids[regime_name])
        for state_name in regime.simulation.discrete_state_names:
            grid = regime.simulation.grids[state_name]
            if isinstance(grid, DiscreteGrid):
                codes, regime_ids = discrete_info.get(state_name, (set(), set()))
                discrete_info[state_name] = (
                    codes | set(grid.codes),
                    regime_ids | {regime_id},
                )

    errors = tuple(
        error
        for state_name in in_message_order(frozenset(discrete_info))
        if state_name in initial_states
        and (
            error := _invalid_discrete_codes_error(
                state_name=state_name,
                values=initial_states[state_name],
                valid_codes=frozenset(discrete_info[state_name][0]),
                regime_ids=frozenset(discrete_info[state_name][1]),
                regime_id_arr=regime_id_arr,
            )
        )
    )
    if errors:
        raise InvalidInitialConditionsError(format_messages(errors))


def _invalid_discrete_codes_error(
    *,
    state_name: StateName,
    values: SuppliedStateValues,
    valid_codes: frozenset[int],
    regime_ids: frozenset[int],
    regime_id_arr: Int1D,
) -> str | None:
    """Name the invalid codes of one discrete state among agents whose regime has it."""
    in_relevant_regime = jnp.isin(regime_id_arr, jnp.array(sorted(regime_ids)))
    relevant_values = values[in_relevant_regime]
    if relevant_values.size == 0:
        return None
    invalid_mask = jnp.isin(
        relevant_values, jnp.array(sorted(valid_codes)), invert=True
    )
    if not jnp.any(invalid_mask):
        return None
    invalid_vals = sorted({int(v) for v in relevant_values[invalid_mask]})
    return (
        f"Invalid values {invalid_vals} for discrete state "
        f"'{state_name}'. Valid codes are: {sorted(valid_codes)}"
    )


# Group unbudgeted agent work heuristically. Budgeted calls profile the complete
# executable, including every batch, slice and concatenation, before dispatch.
_TARGET_BATCH_BYTES = 256 * 1024 * 1024
_BYTES_PER_ACTION_ELEMENT = 4


def _admitted_feasibility_check(
    *,
    feasibility_func: ConstraintFunction | _BoundFeasibility,
    agent_states: frozendict[str, FloatND | IntND],
    action_kwargs: frozendict[str, FloatND | IntND],
    filtered_params: frozendict[ReferenceName, ParamsLeaf],
    flat_actions: frozendict[ActionName, FloatND | IntND],
    memory: SimulationMemory | None = None,
) -> tuple[BoolND | BoundedResult[BoolND], SimulationMemory | None]:
    """Check feasibility for all agents, admitted on the budgeted route.

    Args:
        feasibility_func: Feasibility function for this regime.
        agent_states: Per-agent state arrays (shape `(n_agents,)` each).
        action_kwargs: Action arrays from the flat action grid, keyed by name.
        filtered_params: Parameter values accepted by the feasibility function.
        flat_actions: Mapping of action names to flat grid arrays (used to compute
            batch size).
        memory: Admission owner of the budgeted route.

    Returns:
        The verdict of `_batched_feasibility_check`, with the next memory.

    """
    if memory is not None:
        return _run_profiled_feasibility(
            memory=memory,
            function=functools.partial(
                _batched_feasibility_check, feasibility_func=feasibility_func
            ),
            arguments=frozendict(
                {
                    "agent_states": agent_states,
                    "action_kwargs": action_kwargs,
                    "filtered_params": filtered_params,
                    "flat_actions": flat_actions,
                }
            ),
        )
    return (
        _batched_feasibility_check(
            feasibility_func=feasibility_func,
            agent_states=agent_states,
            action_kwargs=action_kwargs,
            filtered_params=filtered_params,
            flat_actions=flat_actions,
        ),
        None,
    )


def _batched_feasibility_check(
    *,
    feasibility_func: ConstraintFunction | _BoundFeasibility,
    agent_states: frozendict[str, FloatND | IntND],
    action_kwargs: frozendict[str, FloatND | IntND],
    filtered_params: frozendict[ReferenceName, ParamsLeaf],
    flat_actions: frozendict[ActionName, FloatND | IntND],
) -> BoolND | BoundedResult[BoolND]:
    """Check feasibility for all agents, batching to avoid OOM.

    Vmaps over action combos individually (like solve/simulate do) so each
    feasibility call receives scalar actions that broadcast naturally with
    MappingLeaf parameters.

    Args:
        feasibility_func: Feasibility function for this regime.
        agent_states: Per-agent state arrays (shape `(n_agents,)` each).
        action_kwargs: Action arrays from the flat action grid, keyed by name.
        filtered_params: Parameter values accepted by the feasibility function.
        flat_actions: Mapping of action names to flat grid arrays (used to compute
            batch size).

    Returns:
        Boolean array of shape `(n_agents,)` — True where at least one action is
        feasible.

    """
    if action_kwargs:
        pointwise_check = functools.partial(
            _is_any_action_feasible,
            feasibility_func=feasibility_func,
            action_kwargs=action_kwargs,
            filtered_params=filtered_params,
        )
    else:
        pointwise_check = functools.partial(
            _is_feasible_without_actions,
            feasibility_func=feasibility_func,
            filtered_params=filtered_params,
        )

    vmapped_check = jax.vmap(pointwise_check)
    (n_agents,) = {len(array) for array in agent_states.values()}
    n_action_combos = max((len(v) for v in flat_actions.values()), default=1)
    batch_size = max(
        1,
        _TARGET_BATCH_BYTES // max(n_action_combos * _BYTES_PER_ACTION_ELEMENT, 1),
    )

    if type(feasibility_func) is _BoundFeasibility:
        return map_over_leading_axis(
            func=pointwise_check,
            xs=agent_states,
            batch_size=min(batch_size, n_agents),
            bound_summary=True,
        )
    if n_agents <= batch_size:
        return vmapped_check(agent_states)

    vmapped_check = cast("Callable[..., BoolND]", vmapped_check)
    results: list[BoolND] = []
    for start in range(0, n_agents, batch_size):
        end = min(start + batch_size, n_agents)
        batch = frozendict({k: v[start:end] for k, v in agent_states.items()})
        results.append(vmapped_check(batch))
    return jnp.concatenate(results)


def _run_profiled_feasibility[Output: BoolND | bool | BoundedResult[BoolND]](
    *,
    memory: SimulationMemory,
    function: Callable[..., Output],
    arguments: frozendict[ReferenceName, PytreeValue],
) -> tuple[Output, SimulationMemory | None]:
    """Admit a feasibility DAG through the model-owned producer path."""
    return run_simulation_producer(
        memory=memory, function=function, arguments=arguments
    )


def _regime_feasibility_function(
    *, regime: Regime, memory: SimulationMemory | None
) -> ConstraintFunction | _BoundFeasibility:
    """Compose the regime's feasibility, reusing the budgeted owner's composition."""
    functions = regime.simulation.functions
    constraints = regime.simulation.constraints
    simulation = regime.simulation
    dag_bounds = any(bound.kind == "dag" for bound in simulation.post_decision_bounds)
    if not dag_bounds:
        # Named without bounds, the composition is shared with the transition
        # checks' identical request.
        if memory is None:
            return _get_feasibility(
                functions=functions,
                constraints=constraints,
                constraint_order=simulation.constraint_order,
            )
        return memory.producers.built(
            builder=_get_feasibility,
            functions=functions,
            constraints=constraints,
            constraint_order=simulation.constraint_order,
        )
    if memory is None:
        return _get_feasibility(
            functions=functions,
            constraints=constraints,
            constraint_order=simulation.constraint_order,
            bound_specs=simulation.post_decision_bounds,
            bound_periods=regime.active_periods,
        )
    return memory.producers.built(
        builder=_get_feasibility,
        functions=functions,
        constraints=constraints,
        constraint_order=simulation.constraint_order,
        bound_specs=simulation.post_decision_bounds,
        bound_periods=regime.active_periods,
    )


def _regime_views_by_start_pool(
    *,
    regime: Regime,
    initial_states: frozendict[StateName, FloatND | IntND],
    agent_indices: tuple[int, ...],
    ages: TimeAxis,
    cohorts: _InitialCohorts | None = None,
) -> tuple[tuple[Regime, tuple[int, ...]], ...]:
    """Pair each group of a regime's agents with the regime view that judges them.

    The published `regime.simulation.constraints`/`functions` hold each
    `AgeSpecializedFunction` resolved at the regime's representative (first
    active) period. When a constraint reads one, every agent is judged by the
    function and constraint pool of its own start period instead, and agents
    whose start periods share a pool share one view. Otherwise all agents are
    judged by the published pools.

    Args:
        regime: The internal regime instance.
        initial_states: Mapping of state names to arrays (includes "age").
        agent_indices: Indices of agents starting in this regime.
        ages: TimeAxis for the model.
        cohorts: Host cohort metadata of the summary route.

    Returns:
        Pairs of a regime view and the agent indices it judges, together
        covering `agent_indices` exactly once.

    """
    if not _constraints_read_age_specialized_functions(regime):
        return ((regime, agent_indices),)
    if cohorts is None:
        agent_periods, _ = resolve_initial_periods(
            ages=ages,
            initial_ages=np.asarray(initial_states["age"])[np.asarray(agent_indices)],
        )
    else:
        agent_periods = np.asarray(cohorts.periods)[np.asarray(agent_indices)]
    # An agent is judged at the step its regime first acts in.
    agent_periods = agent_periods + stage_position(ages=ages, regime=regime.name)
    pools = regime.simulation.feasibility_pools_by_period
    # Start periods in order of first appearance, so groups follow their first
    # agent and each mask keeps the agents' order.
    start_periods, first_positions = np.unique(agent_periods, return_index=True)
    ordered_periods = tuple(
        int(period) for period in start_periods[np.argsort(first_positions)]
    )
    groups = group_periods_by_key(
        active_periods=ordered_periods,
        key=lambda period: id(pools[period]),
    )
    indices_array = np.asarray(agent_indices)
    return tuple(
        (
            dataclasses.replace(
                regime,
                simulation=dataclasses.replace(
                    regime.simulation,
                    functions=pools[periods[0]][0],
                    constraints=pools[periods[0]][1],
                ),
            ),
            tuple(indices_array[np.isin(agent_periods, periods)].tolist()),
        )
        for period in ordered_periods
        if (periods := groups[id(pools[period])])[0] == period
    )


def _constraints_read_age_specialized_functions(regime: Regime) -> bool:
    """Whether a simulation constraint depends on an `AgeSpecializedFunction`."""
    specialized = regime.simulation.age_specialized_function_names
    if not specialized:
        return False
    pool = {**dict(regime.simulation.functions), **dict(regime.simulation.constraints)}
    ancestors = get_ancestors(
        pool, targets=list(regime.simulation.constraint_order), include_targets=True
    )
    return not specialized.isdisjoint(ancestors)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _RegimeFeasibility:
    """Per-agent verdict of one regime plus the operands its diagnostics reuse."""

    feasible: Bool1D
    """`True` for each agent of the regime admitting an action, in `idx_arr` order."""
    agent_states: frozendict[str, FloatND | IntND]
    """Per-agent state arrays read by the regime's feasibility function."""
    flat_actions: frozendict[ActionName, FloatND | IntND]
    """Flat action grid the verdict was evaluated on; empty without actions."""
    idx_arr: Int1D | ReadOnlyHostArray
    """Agent indices of the regime, in verdict order."""
    state_names: tuple[StateName, ...]
    """State names of the regime's simulation phase."""


def _check_regime_feasibility(
    *,
    regime: Regime,
    regime_name: RegimeName,
    initial_states: frozendict[StateName, FloatND | IntND],
    agent_indices: tuple[int, ...],
    regime_params: frozendict[QualifiedName, ParamsLeaf],
    ages: TimeAxis,
    cohorts: _InitialCohorts | None = None,
    summary: _ValidationSummary | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    action_grid_resolver: PreflightActionGrids | None = None,
    memory: SimulationMemory | None = None,
    supplied_frames: SuppliedEntryFrames | None = None,
) -> tuple[tuple[str | None, PreflightActionGrids | None], SimulationMemory | None]:
    """Explain which agents of a regime lack every feasible action.

    The verdict comes from `_regime_feasibility_mask`; this function only turns
    it into a diagnostic message, evaluating per-constraint admission for the
    agents the mask marked infeasible.

    Args:
        regime: The internal regime instance.
        regime_name: Name of the regime.
        initial_states: Mapping of state names to arrays (includes "age").
        agent_indices: Indices of agents starting in this regime.
        regime_params: Merged fixed and runtime parameters for this regime.
        ages: TimeAxis for the model.
        cohorts: Host cohort metadata of the summary route.
        summary: Reduced validation summary of the summary route, which
            records a flag instead of returning a message.
        process_grid_resolver: Resolver for runtime-generated process grids.
        action_grid_resolver: Admitted preflight action grids.
        memory: Simulation memory budget of the budgeted route.

    Returns:
        An error message string if any agents are infeasible, or None, and the
        next action grids, with the next memory.

    """
    (verdict, action_grid_resolver), memory = _regime_feasibility_mask(
        supplied_frames=supplied_frames,
        regime=regime,
        regime_name=regime_name,
        initial_states=initial_states,
        agent_indices=agent_indices,
        regime_params=regime_params,
        ages=ages,
        cohorts=cohorts,
        summary=summary,
        process_grid_resolver=process_grid_resolver,
        action_grid_resolver=action_grid_resolver,
        memory=memory,
    )
    if verdict is None:
        return (None, action_grid_resolver), memory
    infeasible_mask = np.logical_not(np.asarray(verdict.feasible))
    infeasible_indices = tuple(np.asarray(verdict.idx_arr)[infeasible_mask].tolist())
    if not infeasible_indices:
        return (None, action_grid_resolver), memory

    per_constraint_admits_any, memory = _per_constraint_feasibility(
        regime=regime,
        agent_states=verdict.agent_states,
        regime_params=regime_params,
        flat_actions=verdict.flat_actions,
        idx_arr=verdict.idx_arr,
        infeasible_indices=infeasible_indices,
        memory=memory,
    )

    first = infeasible_indices[0]
    periods, _ = resolve_initial_periods(
        ages=ages, initial_ages=np.asarray(initial_states["age"])[[first]]
    )
    msg, memory = _format_infeasibility_message(
        infeasible_indices=infeasible_indices,
        regime=regime,
        regime_name=regime_name,
        initial_states=initial_states,
        state_names=verdict.state_names,
        per_constraint_admits_any=per_constraint_admits_any,
        period=period_of_step(ages=ages, step=int(periods[0])),
        regime_params=regime_params,
        memory=memory,
    )
    return (msg, action_grid_resolver), memory


def physical_state_at_row(
    *,
    regime: Regime,
    states: frozendict[StateName, FloatND | IntND | HostArray],
    row: int,
    regime_params: frozendict[QualifiedName, ParamsLeaf],
    memory: SimulationMemory | None,
) -> tuple[frozendict[StateName, float | str], SimulationMemory | None]:
    """Name one agent's state in the coordinates the user declared.

    Discrete codes become category labels. Each joint-normal group's internal
    standard coordinates are replaced by its declared physical states, mapped
    through the law bound by the regime's current merged parameters.

    Args:
        regime: The internal regime instance.
        states: Internal state arrays of the regime, one entry per agent row.
        row: Row of the subject to describe.
        regime_params: Merged fixed and runtime parameters for this regime.
        memory: Simulation memory budget of the budgeted route.

    Returns:
        Mapping of declared state names to the agent's values, with the next
        memory.

    """
    state_df, memory = _replace_joint_coordinates(
        state_df=pd.DataFrame(
            {name: np.asarray(values)[[row]] for name, values in states.items()}
        ),
        regime=regime,
        regime_params=regime_params,
        memory=memory,
    )
    state: dict[StateName, float | str] = {}
    for column, values in state_df.items():
        name = cast("StateName", column)
        state[name] = (
            regime.simulation.discrete_grids[name].categories[int(values.iloc[0])]
            if name in regime.simulation.discrete_grids
            else values.iloc[0].item()
        )
    return frozendict(state), memory


def _regime_flat_actions(
    *,
    regime: Regime,
    regime_params: frozendict[QualifiedName, ParamsLeaf],
    summary: _ValidationSummary | None,
    process_grid_resolver: ProcessGridResolver | None,
    action_grid_resolver: PreflightActionGrids | None,
    memory: SimulationMemory | None,
) -> tuple[
    tuple[frozendict[ActionName, FloatND | IntND], PreflightActionGrids | None],
    SimulationMemory | None,
]:
    """Build a regime's flat action product from its concrete state-action space.

    Returns:
        The flat action product and the next action grids, with the next memory.

    """
    action_names = tuple(regime.solution.action_names)

    # Build the state-action space with runtime-supplied grid points
    # substituted. The base grid's `to_jax()` raises for runtime-supplied
    # `IrregSpacedGrid`s declared with `pass_points_at_runtime=True`, so the
    # validator must read points from `state_action_space(regime_params=...)`.
    flat_regime_params = regime_params
    if summary is None:
        state_action_space = regime.solution.state_action_space(
            regime_params=flat_regime_params,
            process_grid_resolver=process_grid_resolver,
        )
    else:
        state_action_space, memory = summary.state_action_space(
            regime=regime, params=flat_regime_params, memory=memory
        )
    state_action_space = with_simulated_actions(
        space=state_action_space,
        solve_grids=regime.solution.grids,
        simulate_grids=regime.simulation.grids,
    )
    action_grids: dict[ActionName, FloatND | IntND] = {
        **state_action_space.discrete_actions,
        **state_action_space.continuous_actions,
    }
    # An action-free regime has exactly one (empty) action combination, so its
    # constraints are evaluated on states and parameters alone.
    if not action_names:
        flat_actions: frozendict[ActionName, FloatND | IntND] = frozendict()
    elif action_grid_resolver is None:
        flat_actions = _build_flat_action_grid(
            action_names=action_names, grids=frozendict(action_grids)
        )
    else:
        flat_actions, action_grid_resolver, memory = action_grid_resolver.resolve(
            action_names=action_names,
            grids=frozendict(action_grids),
            retained_arrays=(state_action_space.states, state_action_space.actions),
            memory=memory,
        )

    return (flat_actions, action_grid_resolver), memory


def _regime_feasibility_mask(  # noqa: C901, PLR0912
    *,
    regime: Regime,
    regime_name: RegimeName,
    initial_states: frozendict[StateName, FloatND | IntND],
    agent_indices: tuple[int, ...],
    regime_params: frozendict[QualifiedName, ParamsLeaf],
    ages: TimeAxis,
    cohorts: _InitialCohorts | None = None,
    summary: _ValidationSummary | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    action_grid_resolver: PreflightActionGrids | None = None,
    memory: SimulationMemory | None = None,
    supplied_frames: SuppliedEntryFrames | None = None,
) -> tuple[
    tuple[_RegimeFeasibility | None, PreflightActionGrids | None],
    SimulationMemory | None,
]:
    """Decide for each agent of a regime whether some action combination is feasible.

    Args:
        regime: The internal regime instance.
        regime_name: Name of the regime.
        initial_states: Mapping of state names to arrays (includes "age").
        agent_indices: Indices of agents starting in this regime.
        regime_params: Merged fixed and runtime parameters for this regime.
        ages: TimeAxis for the model.
        cohorts: Host cohort metadata of the summary route.
        summary: Reduced validation summary of the summary route. When given,
            the reduced flag is appended to it and no agent-sized verdict is
            retained.
        process_grid_resolver: Resolver for runtime-generated process grids.
        action_grid_resolver: Admitted preflight action grids.
        memory: Simulation memory budget of the budgeted route.

    Returns:
        The per-agent verdict with the operands diagnostics reuse, or `None`
        when the verdict was reduced into `summary`, and the next action grids,
        with the next memory.

    """
    feasibility_func = _regime_feasibility_function(regime=regime, memory=memory)
    accepted = get_union_of_args(feasibility_func)

    (flat_actions, action_grid_resolver), memory = _regime_flat_actions(
        regime=regime,
        regime_params=regime_params,
        summary=summary,
        process_grid_resolver=process_grid_resolver,
        action_grid_resolver=action_grid_resolver,
        memory=memory,
    )

    filtered_params = {k: v for k, v in regime_params.items() if k in accepted}
    # Simulate state set: a carried pair state is a leaf of the feasibility
    # function, so the constraint is checked against the seeded true value,
    # not the solve-phase imputation.
    state_names = list(regime.simulation.state_names)
    needs_age = "age" in accepted
    needs_period = "period" in accepted

    # Build per-agent state arrays
    if (cohorts is not None and summary is not None) or memory is not None:
        selected_names = [name for name in state_names if name in accepted]
        if needs_age:
            selected_names.append("age")
        agent_states, memory = run_simulation_operation(
            memory=memory,
            function=_gather_feasibility_inputs,
            arguments=frozendict(
                {
                    "states": frozendict(
                        {name: initial_states[name] for name in selected_names}
                    ),
                    "indices": frozen_host_array(
                        np.array(agent_indices, dtype=np.int32)
                    ),
                    "periods": frozen_host_array(
                        np.array(
                            (
                                cohorts.periods
                                if cohorts is not None
                                else resolve_initial_periods(
                                    ages=ages, initial_ages=initial_states["age"]
                                )[0]
                            )
                            if needs_period
                            else (),
                            dtype=np.int32,
                        )
                    ),
                }
            ),
            static_arguments=frozendict({"needs_period": needs_period}),
        )
        idx_arr = (
            None
            if summary is not None
            else read_only(np.array(agent_indices, dtype=np.int32))
        )
    else:
        idx_arr = jnp.array(agent_indices, dtype=jnp.int32)
        agent_states: dict[StateName, FloatND | IntND] = {}
        for sn in state_names:
            if sn in accepted:
                agent_states[sn] = initial_states[sn][idx_arr]

        if needs_age:
            agent_states["age"] = initial_states["age"][idx_arr]
        if needs_period:
            agent_states["period"] = jnp.asarray(
                resolve_initial_periods(
                    ages=ages, initial_ages=initial_states["age"][idx_arr]
                )[0],
                dtype=jnp.int32,
            )

    if supplied_frames is not None:
        starts = (
            np.asarray(cohorts.periods, dtype=np.int32)
            if cohorts is not None
            else resolve_initial_periods(ages=ages, initial_ages=initial_states["age"])[
                0
            ]
        )
        physical, memory = supplied_frames.physical_inputs(
            ages=ages,
            regime=regime,
            regime_name=regime_name,
            initial_states=initial_states,
            indices=agent_indices,
            # The regime draws at the step of its own stage.
            periods=starts + stage_position(ages=ages, regime=regime_name),
            needed=frozenset(accepted),
            memory=memory,
        )
        agent_states = {**agent_states, **physical}

    # Split actions and params — actions are vmapped over, params are not
    action_kwargs: dict[str, FloatND | IntND] = {
        k: v for k, v in flat_actions.items() if k in accepted
    }

    if agent_states:
        try:
            any_feasible, memory = _admitted_feasibility_check(
                feasibility_func=feasibility_func,
                agent_states=frozendict(agent_states),
                action_kwargs=frozendict(action_kwargs),
                filtered_params=frozendict(filtered_params),
                flat_actions=flat_actions,
                memory=memory,
            )
        except TypeError as exc:
            _raise_feasibility_type_error(
                exc=exc,
                regime_name=regime_name,
                regime=regime,
                agent_states=frozendict(agent_states),
            )
        any_feasible = _validate_initial_bound_status(
            any_feasible=any_feasible, regime=regime, regime_name=regime_name
        )
        if summary is not None:
            memory = summary.append(
                function=_agent_feasibility_flag,
                arguments=frozendict({"feasible": any_feasible}),
                memory=memory,
            )
            return (None, action_grid_resolver), memory
        feasible = jnp.asarray(any_feasible, dtype=bool)
    else:
        # No per-agent varying states: feasibility is identical for all agents.
        result, memory = _admitted_constant_feasibility(
            feasibility_func=cast("ConstraintFunction", feasibility_func),
            action_kwargs=frozendict(action_kwargs),
            params=frozendict(filtered_params),
            memory=memory,
        )
        if summary is not None:
            memory = summary.append(
                function=_constant_feasibility_flag,
                arguments=frozendict({"feasible": result}),
                memory=memory,
            )
            return (None, action_grid_resolver), memory
        feasible = jnp.full(
            len(agent_indices), bool(np.any(np.asarray(result))), dtype=bool
        )

    # The summary route returned above, so the serial index array is present.
    return (
        _RegimeFeasibility(
            feasible=_admit_composition_decided_starts(
                feasible=feasible,
                regime=regime,
                initial_states=initial_states,
                agent_indices=agent_indices,
                ages=ages,
            ),
            agent_states=frozendict(agent_states),
            flat_actions=flat_actions,
            idx_arr=cast("Int1D | ReadOnlyHostArray", idx_arr),
            state_names=tuple(state_names),
        ),
        action_grid_resolver,
    ), memory


def _admit_composition_decided_starts(
    *,
    feasible: Bool1D,
    regime: Regime,
    initial_states: frozendict[StateName, FloatND | IntND],
    agent_indices: tuple[int, ...],
    ages: TimeAxis,
) -> Bool1D:
    """Admit every agent starting at a step where the composition action decides.

    The first simulated period judges such a start instead. An agent without a
    feasible stay action can still leave by the decision on the composition. That
    period raises `NoFeasibleActionError` if the agent neither has a feasible action
    nor leaves. The
    reduced summary route counts such a start as infeasible, which sends the call
    to this serial verdict.
    """
    steps = [
        step
        for step in sorted(regime.simulation.composition_queries)
        if (plan := regime.simulation.composition_queries[step]).full is not None
        and plan.full.definitions[plan.full.root].composition_action_targets
    ]
    if not steps:
        return feasible
    periods, _ = resolve_initial_periods(
        ages=ages,
        initial_ages=np.asarray(initial_states["age"])[np.asarray(agent_indices)],
    )
    decided = np.isin(periods + stage_position(ages=ages, regime=regime.name), steps)
    return jnp.asarray(np.asarray(feasible) | decided)


def _validate_initial_bound_status(
    *,
    any_feasible: BoolND | BoundedResult[BoolND],
    regime: Regime,
    regime_name: RegimeName,
) -> BoolND:
    """Validate period-qualified bound integrity before interpreting feasibility."""
    if isinstance(any_feasible, BoundedResult):
        runtime_bounds = tuple(
            bound
            for bound in regime.simulation.post_decision_bounds
            if bound.kind == "dag"
        )
        if len(any_feasible.bound_status) != len(runtime_bounds) * len(
            regime.active_periods
        ):
            raise TypeError(
                "Initial integrity must match canonical period declarations."
            )
        for index, bound_period in enumerate(regime.active_periods):
            start = index * len(runtime_bounds)
            validate_runtime_bound_status(
                statuses=any_feasible.bound_status[start : start + len(runtime_bounds)],
                bound_specs=runtime_bounds,
                regime_name=regime_name,
                period=bound_period,
            )
        return any_feasible.output
    return any_feasible


@functools.partial(jax.jit, static_argnames=("needs_period",))
def _gather_feasibility_inputs(
    *,
    states: frozendict[str, jax.Array],
    indices: Int1D | _HostIntArray,
    periods: Int1D | _HostIntArray,
    needs_period: bool,
) -> frozendict[str, jax.Array]:
    """Gather the host-selected cohort without dynamic-size device reads."""
    selected = {name: values[indices] for name, values in states.items()}
    if needs_period:
        selected["period"] = jnp.asarray(periods)[indices]
    return frozendict(selected)


@jax.jit
def _agent_feasibility_flag(*, feasible: BoolND) -> jax.Array:
    """Flag an agent lacking every action, retaining no agent-sized mask."""
    return ~jnp.all(feasible)


@jax.jit
def _constant_feasibility_flag(*, feasible: BoolND | bool) -> jax.Array:
    """Flag absence of every action when feasibility is cohort-constant."""
    return ~jnp.any(feasible)


def _admits_any_action(
    *,
    feasibility_func: ConstraintFunction,
    action_kwargs: frozendict[str, FloatND | IntND],
    params: frozendict[ReferenceName, ParamsLeaf],
    memory: SimulationMemory | None = None,
) -> tuple[bool, SimulationMemory | None]:
    """Return True iff the feasibility function admits ≥ 1 action under params."""
    result, memory = _admitted_constant_feasibility(
        feasibility_func=feasibility_func,
        action_kwargs=action_kwargs,
        params=params,
        memory=memory,
    )
    admits = bool(np.any(np.asarray(result))) if action_kwargs else bool(result)
    return admits, memory


def _admitted_constant_feasibility(
    *,
    feasibility_func: ConstraintFunction,
    action_kwargs: frozendict[str, FloatND | IntND],
    params: frozendict[ReferenceName, ParamsLeaf],
    memory: SimulationMemory | None = None,
) -> tuple[BoolND | bool, SimulationMemory | None]:
    """Evaluate a cohort-constant predicate with its full per-action output profile."""
    if memory is not None:
        return _run_profiled_feasibility(
            memory=memory,
            function=functools.partial(
                _evaluate_constant_feasibility, feasibility_func=feasibility_func
            ),
            arguments=frozendict({"action_kwargs": action_kwargs, "params": params}),
        )
    return (
        _evaluate_constant_feasibility(
            feasibility_func=feasibility_func,
            action_kwargs=action_kwargs,
            params=params,
        ),
        None,
    )


def _evaluate_constant_feasibility(
    *,
    feasibility_func: ConstraintFunction,
    action_kwargs: frozendict[str, FloatND | IntND],
    params: frozendict[ReferenceName, ParamsLeaf],
) -> BoolND | bool:
    """Evaluate a cohort-constant predicate, per action when there are actions."""
    if action_kwargs:
        return cast(
            "BoolND",
            jax.vmap(
                functools.partial(
                    _is_combo_feasible_for_all_agents,
                    feasibility_func=feasibility_func,
                    params=params,
                )
            )(action_kwargs),
        )
    return feasibility_func(**params)


# keyword-only-exempt: library-callback=jax.vmap
def _is_combo_feasible(
    action_kw: frozendict[str, FloatND | IntND],
    agent_kw: frozendict[str, FloatND | IntND],
    *,
    feasibility_func: ConstraintFunction | _BoundFeasibility,
    filtered_params: frozendict[ReferenceName, ParamsLeaf],
) -> BoolND | BoundedResult[BoolND]:
    """Evaluate feasibility of one action combo at one agent's states."""
    return feasibility_func(**action_kw, **agent_kw, **filtered_params)


# keyword-only-exempt: library-callback=jax.vmap
def _is_any_action_feasible(
    per_agent_kwargs: frozendict[str, FloatND | IntND],
    *,
    feasibility_func: ConstraintFunction | _BoundFeasibility,
    action_kwargs: frozendict[str, FloatND | IntND],
    filtered_params: frozendict[ReferenceName, ParamsLeaf],
) -> BoolND | BoundedResult[BoolND]:
    """Return whether any action combo is feasible at one agent's states."""
    per_combo = jax.vmap(
        functools.partial(
            _is_combo_feasible,
            feasibility_func=feasibility_func,
            filtered_params=filtered_params,
        ),
        in_axes=(0, None),
    )(action_kwargs, per_agent_kwargs)
    if isinstance(per_combo, BoundedResult):
        per_combo = cast("BoundedResult[BoolND]", per_combo)
        return BoundedResult(
            output=jnp.any(per_combo.output),
            bound_status=reduce_bound_input_status(
                statuses=per_combo.bound_status,
                active=jnp.ones_like(per_combo.output, dtype=jnp.bool_),
            ),
        )
    return jnp.any(cast("BoolND", per_combo))


# keyword-only-exempt: library-callback=jax.vmap
def _is_feasible_without_actions(
    per_agent_kwargs: frozendict[str, FloatND | IntND],
    *,
    feasibility_func: ConstraintFunction | _BoundFeasibility,
    filtered_params: frozendict[ReferenceName, ParamsLeaf],
) -> BoolND | BoundedResult[BoolND]:
    """Return whether an action-free regime is feasible at one agent's states."""
    evaluated = feasibility_func(**per_agent_kwargs, **filtered_params)
    return (
        BoundedResult(
            output=jnp.any(cast("BoundedResult[BoolND]", evaluated).output),
            bound_status=evaluated.bound_status,
        )
        if isinstance(evaluated, BoundedResult)
        else jnp.any(cast("BoolND", evaluated))
    )


# keyword-only-exempt: library-callback=jax.vmap
def _is_combo_feasible_for_all_agents(
    action_kw: frozendict[str, FloatND | IntND],
    *,
    feasibility_func: ConstraintFunction | _BoundFeasibility,
    params: frozendict[ReferenceName, ParamsLeaf],
) -> BoolND | BoundedResult[BoolND]:
    """Evaluate feasibility of one action combo when no state varies by agent."""
    return feasibility_func(**action_kw, **params)


def _per_constraint_feasibility(
    *,
    regime: Regime,
    agent_states: frozendict[str, FloatND | IntND],
    regime_params: frozendict[QualifiedName, ParamsLeaf],
    flat_actions: frozendict[ActionName, FloatND | IntND],
    idx_arr: Int1D | ReadOnlyHostArray,
    infeasible_indices: tuple[int, ...],
    memory: SimulationMemory | None = None,
) -> tuple[frozendict[str, np.ndarray], SimulationMemory | None]:
    """Per-constraint feasibility for the infeasible agents.

    For each constraint, returns a boolean array (one entry per infeasible
    agent) indicating whether that constraint *individually* admits at
    least one action. Combined with the regime's feasibility verdict, this
    distinguishes "constraint X rejects every action by itself" from
    "constraints jointly reject everything despite each admitting some".

    Each constraint's feasibility function has its own argument set (a
    subset of the combined feasibility's union); filter `agent_states`,
    `action_kwargs`, and `filtered_params` per constraint so dags doesn't
    raise on stray kwargs.
    """
    constraints = regime.simulation.constraints
    functions = regime.simulation.functions
    if not constraints or not agent_states:
        return frozendict(), memory

    infeasible_positions = np.flatnonzero(
        np.isin(np.asarray(idx_arr), np.asarray(infeasible_indices))
    )
    infeasible_states, memory = run_simulation_operation(
        memory=memory,
        function=_gather_feasibility_inputs,
        arguments=frozendict(
            {
                "states": agent_states,
                "indices": frozen_host_array(infeasible_positions.astype(np.int32)),
                "periods": frozen_host_array(np.empty(0, dtype=np.int32)),
            }
        ),
        static_arguments=frozendict({"needs_period": False}),
    )

    out: dict[str, np.ndarray] = {}
    for name, constraint_func in constraints.items():
        single_feasibility = cast(
            "ConstraintFunction",
            _get_feasibility(
                functions=functions,
                constraints=frozendict({name: constraint_func}),
                constraint_order=(name,),
            ),
        )
        accepted = get_union_of_args(single_feasibility)
        single_states = {k: v for k, v in infeasible_states.items() if k in accepted}
        single_actions = {k: v for k, v in flat_actions.items() if k in accepted}
        single_params = {k: v for k, v in regime_params.items() if k in accepted}
        n = len(infeasible_indices)
        if not single_states:
            # Action-only / parameter-only constraint — identical for all agents.
            admits_any, memory = _admits_any_action(
                feasibility_func=single_feasibility,
                action_kwargs=frozendict(single_actions),
                params=frozendict(single_params),
                memory=memory,
            )
            out[name] = np.full(n, admits_any, dtype=bool)
            continue
        any_feasible, memory = _admitted_feasibility_check(
            feasibility_func=single_feasibility,
            agent_states=frozendict(single_states),
            action_kwargs=frozendict(single_actions),
            filtered_params=frozendict(single_params),
            flat_actions=flat_actions,
            memory=memory,
        )
        out[name] = np.asarray(any_feasible)
    return frozendict(out), memory


def _raise_feasibility_type_error(
    *,
    exc: TypeError,
    regime_name: RegimeName,
    regime: Regime,
    agent_states: frozendict[StateName, FloatND | IntND],
) -> NoReturn:
    """Re-raise a TypeError from feasibility checking with diagnostic context.

    Args:
        exc: The original TypeError from the feasibility check.
        regime_name: Name of the regime being checked.
        regime: The internal regime containing variable info.
        agent_states: Mapping of state names to arrays for agents in
            this regime.

    Raises:
        InvalidInitialConditionsError: Always — wraps `exc` with a dtype hint
            when any discrete state has a non-integer dtype.

    """
    discrete_names = set(regime.simulation.discrete_grids)

    bad_dtypes: list[str] = []
    for name in sorted(agent_states):
        arr = agent_states[name]
        if name in discrete_names and not jnp.issubdtype(arr.dtype, jnp.integer):
            bad_dtypes.append(f"  {name!r}: dtype={arr.dtype} (expected integer)")

    hint = ""
    if bad_dtypes:
        hint = (
            "\n\nDiscrete states with wrong dtype:\n"
            + "\n".join(bad_dtypes)
            + "\n\nDiscrete states are used as array indices and must have integer "
            "dtype. Check that initial conditions encode categorical states as int "
            "codes, not floats."
        )

    msg = f"TypeError in feasibility check for regime {regime_name!r}: {exc}{hint}"
    raise InvalidInitialConditionsError(msg) from exc


def _initial_physical_joint_states(
    *,
    process: JointNormalIIDProcess,
    standard: Float2D,
    mean: FloatND | None = None,
    cov: FloatND | None = None,
) -> Float2D:
    """Project diagnostic agents with the canonical law and dynamic operands."""
    return jax.vmap(lambda node: process.transform(standard=node, mean=mean, cov=cov))(
        standard
    )


def _replace_joint_coordinates(
    *,
    state_df: pd.DataFrame,
    regime: Regime,
    regime_params: frozendict[QualifiedName, ParamsLeaf],
    memory: SimulationMemory | None,
) -> tuple[pd.DataFrame, SimulationMemory | None]:
    """Replace each joint-normal group's standard coordinates by physical states.

    Args:
        state_df: One row per agent, one column per internal state.
        regime: The internal regime instance.
        regime_params: Current merged fixed and runtime regime parameters.
        memory: Admission owner for the physical projection.

    Returns:
        The frame with every group's declared physical states in place of its
        internal standard coordinates, with the next memory.

    """
    for group, process in joint_normal_declarations(regime.simulation.grids).items():
        names = coordinate_names(group=group, process=process)
        arguments: dict[str, FloatND | HostArray] = {
            "standard": state_df[list(names)].to_numpy()
        }
        if process.mean is None:
            arguments["mean"] = cast("FloatND", regime_params[f"{group}__mean"])
        if process.cov is None:
            arguments["cov"] = cast("FloatND", regime_params[f"{group}__cov"])
        transform = cast(
            "Callable[..., Float2D]",
            functools.partial(_initial_physical_joint_states, process=process),
        )
        if memory is None:
            physical = transform(
                **{name: jnp.asarray(value) for name, value in arguments.items()}
            )
        else:
            physical = _evaluate_admitted_transition_producer(
                function=transform, arguments=frozendict(arguments), memory=memory
            )
            memory = memory.with_held(tree=physical)
        state_df = state_df.assign(
            **{
                name: np.asarray(physical)[:, dimension]
                for dimension, name in enumerate(process.states)
            }
        ).drop(columns=list(names))
    return state_df, memory


def _format_infeasibility_message(
    *,
    infeasible_indices: tuple[int, ...],
    regime: Regime,
    regime_name: RegimeName,
    initial_states: frozendict[StateName, FloatND | IntND],
    state_names: tuple[StateName, ...],
    per_constraint_admits_any: frozendict[str, np.ndarray],
    period: int,
    regime_params: frozendict[QualifiedName, ParamsLeaf],
    memory: SimulationMemory | None,
) -> tuple[str, SimulationMemory | None]:
    """Format an error message for infeasible agents.

    Args:
        infeasible_indices: Indices of agents with no feasible action.
        regime: The internal regime instance.
        regime_name: Name of the regime.
        period: First infeasible agent's initial period.
        regime_params: Current merged fixed and runtime regime parameters.
        memory: Admission owner for diagnostic physical projection.
        initial_states: Mapping of state names to arrays.
        state_names: State variable names.
        per_constraint_admits_any: Mapping from constraint name to a boolean
            array (one entry per infeasible agent) — True where that
            constraint *individually* admits at least one action. False
            entries identify constraints that reject every action on their
            own; rows with all-True entries are infeasible only because the
            constraints jointly reject the action set.

    Returns:
        Formatted error message string, with the next memory.

    """
    # Build DataFrame of infeasible agents' states
    state_df = pd.DataFrame(
        {
            name: np.asarray(initial_states[name])[list(infeasible_indices)]
            for name in state_names
            if name in initial_states
        },
        index=list(infeasible_indices),
    )
    state_df.index.name = "agent"

    state_df, memory = _replace_joint_coordinates(
        state_df=state_df, regime=regime, regime_params=regime_params, memory=memory
    )

    # Convert discrete codes to labels
    for name, grid in regime.simulation.discrete_grids.items():
        if name in state_df.columns:
            state_df[name] = [grid.categories[int(v)] for v in state_df[name]]

    state = {}
    for name, values in state_df.items():
        value = values.iloc[0]
        state[name] = value.item() if isinstance(value, np.generic) else value

    # Append one boolean column per constraint: True = admits ≥ 1 action,
    # False = rejects every action by itself for that agent.
    for name, mask in per_constraint_admits_any.items():
        state_df[name] = list(mask)

    # Truncate for large groups
    n = len(infeasible_indices)
    max_show = 10
    if n > max_show:
        table_str = state_df.head(max_show).to_string()
        table_str += f"\n  ... and {n - max_show} more"
    else:
        table_str = state_df.to_string()

    return (
        f"Regime '{regime_name}', period {period}, state {state} "
        "has no feasible action.\n\n"
        f"All actions are infeasible for {n} agent(s) "
        f"in regime '{regime_name}'.\n\n"
        f"Per-constraint admissibility (True = constraint admits ≥ 1 "
        f"action by itself; False = constraint rejects every action):\n"
        f"{table_str}\n\n"
        f"No action combination satisfies all constraints jointly for "
        f"these initial states."
    ), memory


def _build_flat_action_grid(
    *,
    action_names: tuple[ActionName, ...],
    grids: frozendict[str, FloatND | IntND],
) -> frozendict[str, FloatND | IntND]:
    """Build a flat array of all action combinations from action grids.

    Args:
        action_names: Ordered action variable names.
        grids: Immutable mapping of variable names to grid arrays.

    Returns:
        Mapping of action names to flat arrays covering all combinations.

    """
    action_grids = [grids[name] for name in action_names]
    if len(action_grids) > 1:
        mesh = jnp.meshgrid(*action_grids, indexing="ij")
        return frozendict(
            {name: m.ravel() for name, m in zip(action_names, mesh, strict=True)}
        )
    return frozendict({action_names[0]: action_grids[0]})
