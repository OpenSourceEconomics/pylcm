"""Prepare and re-admit a complete call's chunks without retaining admission in code.

The selector deliberately chooses one common width per axis across the forward
programs. A smaller program clamps that choice to its declared extent. Every
candidate uses the same actual completed grids and retained solution owners.
"""

import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter

import jax

from _lcm.engine import Regime, placed_devices_for_ids
from _lcm.execution.core_program import ReducedAxis, TiledOutputAxis
from _lcm.execution.workspace_planning import (
    BOOTSTRAP_WIDTH_CAP,
    workspace_width_candidates,
)
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.simulation.agent_groups import grouped_extent
from _lcm.simulation.chunk_inputs import (
    SimulationCallInputs,
    prepare_simulation_call_inputs,
)
from _lcm.simulation.chunk_planning import (
    ChunkCandidateReceipt,
    ChunkDeviceReceipt,
    IndependentChunkReceipt,
    OverBudgetStage,
    SimulationChunkPlan,
    SimulationChunkProfile,
    StageBudget,
    StageOverBudgetError,
    _required_bytes,
)
from _lcm.simulation.chunk_profile_cache import profile_cache_registry
from _lcm.simulation.chunk_profiles import profile_simulation_chunk
from _lcm.simulation.current_iid_overrides import CurrentIIDOverrideSchema
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.period_inputs import first_period_read, period_read_targets
from _lcm.simulation.programs import (
    budgeted_simulation_programs_ready,
    forward_regimes_by_period,
)
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    declared_bytes_by_device,
    measure_buffer_footprint,
    resident_bytes_by_device,
    resolve_budget_devices,
    union_buffer_footprints,
)
from _lcm.simulation.runtime import SimulationRuntime
from _lcm.simulation.shock_paths import supplied_shock_argument_names
from _lcm.solution.backward_induction import (
    _abstract_value_key,
    _hashable_metadata,
    _trace_settings_key,
)
from _lcm.solution.host_values import (
    DeclaredValues,
    StoredPolicies,
    is_device_read_view,
    planning_stand_in,
)
from _lcm.time import TimeAxis, step_count
from _lcm.typing import (
    FlatParams,
    InitialConditions,
    RegimeName,
    RegimeNamesToIds,
)
from _lcm.utils.containers import values_by_position, values_in_order
from _lcm.utils.logging import LogLevel, get_logger
from lcm.exceptions import ExecutionPlanningError

# Narrowest agent tile tried beside the other axes at their starting-map widths
# before the conservative bootstrap map narrows a reduced axis instead.
AGENT_TILE_FLOOR = BOOTSTRAP_WIDTH_CAP


@dataclass(frozen=True, kw_only=True)
class PreparedSimulationChunks:
    """Call-local code selection and actual shared owners, never a Model cache value."""

    plan: SimulationChunkPlan
    call_inputs: SimulationCallInputs
    admitted_inputs: DeviceBufferFootprint
    budget_note: str = ""
    """Clause naming the budget and the remedies, appended to a chunk refusal."""
    reserves_population_carry: bool = False
    """Whether the width was admitted beside every agent's carry, as simulating
    values kept off the device period by period across several chunks needs."""

    def require_chunk(
        self,
        *,
        memory: SimulationMemory,
        completed_setup: DeviceBufferFootprint | None = None,
    ) -> None:
        """Recheck before slices, retaining actual fulfilled outputs in live storage.

        Only actual newly owned setup spans and published result spans fulfill
        reservations. Shape equality and current aliases never erase future slots.
        Logical duplicate slots can remain conservatively reserved after publication.
        """
        profile = self.plan.profile
        setup = resident_bytes_by_device(
            live=DeviceBufferFootprint(spans=frozendict({}))
            if completed_setup is None
            else completed_setup,
            arguments=self.admitted_inputs,
            devices=memory.devices,
        )
        outputs = resident_bytes_by_device(
            live=memory.outputs,
            arguments=DeviceBufferFootprint(spans=frozendict({})),
            devices=memory.devices,
        )
        remaining = replace(
            profile,
            fixed_reservation=frozendict(
                {
                    device: value
                    - min(
                        value,
                        profile.setup_reservation.get(device, 0),
                        setup.get(device, 0),
                    )
                    for device, value in profile.fixed_reservation.items()
                }
            ),
            output_reservation=frozendict(
                {
                    device: value - min(value, outputs.get(device, 0))
                    for device, value in profile.output_reservation.items()
                }
            ),
            setup_reservation=frozendict({}),
        )
        resident = resident_bytes_by_device(
            live=memory.snapshot(),
            arguments=DeviceBufferFootprint(spans=frozendict({})),
            devices=memory.devices,
        )
        required = _required_bytes(
            profile=remaining, resident=resident, devices=memory.devices
        )
        if any(value > memory.budget_bytes for value in required.values()):
            raise ExecutionPlanningError(
                "The reserved simulation chunk no longer fits current retained storage."
                f"{self.budget_note}"
            )


def prepare_simulation_chunks(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    values: DeclaredValues,
    ages: TimeAxis,
    initial_conditions: InitialConditions,
    regime_names_to_ids: RegimeNamesToIds,
    original_population: int,
    retained_footprint: DeviceBufferFootprint,
    independent_taste: bool,
    prng_impl: str | None = None,
    taste_prng_impl: str = "threefry2x32",
    log_level: LogLevel,
    runtime_checks: bool = True,
    policies: StoredPolicies | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    max_compilation_workers: int | None = None,
    group_sizes: tuple[int, ...] | None = None,
    current_iid_override_schema: CurrentIIDOverrideSchema = frozendict(),
) -> PreparedSimulationChunks:
    """Select a complete admitted outer cohort with the top-first planner.

    `max_compilation_workers` bounds the threads compiling each profiled
    candidate's forward programs, as it does for the solve's compilation waves.
    `group_sizes` holds the number of real agents of each code when the
    regimes group agents by an invariant state: no candidate then exceeds the
    largest group, and each candidate is profiled for every group's chunks.

    `values` given as `jax.ShapeDtypeStruct` descriptions are values the caller
    places only while a chunk runs, such as one code's; every chunk is admitted
    beside all of them.
    """
    runtime = values_by_position(mapping=regimes, position=lambda item: item.regime_id)[
        0
    ].simulation.programs.executor
    if (
        not isinstance(runtime, SimulationRuntime)
        or runtime.execution.device_memory_bytes is None
    ):
        raise ExecutionPlanningError(
            "Chunk admission requires a budgeted simulation runtime."
        )
    if not budgeted_simulation_programs_ready(
        regimes=regimes, n_steps=step_count(ages), enable_jit=runtime.enable_jit
    ):
        raise ExecutionPlanningError(
            "Budgeted chunk admission requires compiled decision programs; "
            "host replay routes need complete stage profiles."
            f"{runtime.execution.device_memory_cap_note()}"
        )
    inputs = union_buffer_footprints(
        footprints=(
            retained_footprint,
            measure_buffer_footprint(
                tree=(
                    flat_params,
                    initial_conditions,
                    values,
                    ages.values,
                )
            ),
        )
    )
    devices = resolve_budget_devices(
        execution_devices=placed_devices_for_ids(
            submesh_device_ids=(), visible_device_ids=runtime.execution.device_ids
        ),
        live=inputs,
    )
    memory = SimulationMemory.open(
        budget_bytes=runtime.execution.device_memory_bytes,
        budget_note=runtime.execution.device_memory_cap_note(),
        devices=devices,
        agent_devices=runtime.agent_devices,
        operations=runtime.operations,
        inputs=inputs,
    )
    memory.check_resident()
    call_inputs, prepared = prepare_simulation_call_inputs(
        flat_params=flat_params,
        regimes=regimes,
        device_ids=runtime.execution.device_ids,
        memory=memory,
        process_grid_resolver=process_grid_resolver,
    )
    if prepared is None:
        msg = "Preparing a budgeted call's inputs returned no memory."
        raise ExecutionPlanningError(msg)
    memory = prepared.with_inputs(
        footprint=union_buffer_footprints(
            footprints=(
                memory.inputs,
                measure_buffer_footprint(tree=call_inputs.array_roots),
            )
        )
    ).with_unit_closed()
    population = initial_conditions["regime_id"].shape[0]
    alignment = len(runtime.agent_devices)
    resident = resident_bytes_by_device(
        live=memory.inputs,
        arguments=DeviceBufferFootprint(spans=frozendict({})),
        devices=devices,
    )
    # A view keeps what the running period reads on the device until it ends.
    unplaced = (
        _read_bytes(
            regimes=regimes,
            values=planning_stand_in(values),
            policies=planning_stand_in(policies)
            if is_device_read_view(policies)
            else None,
            n_steps=step_count(ages),
            devices=devices,
        )
        if is_device_read_view(values)
        else declared_bytes_by_device(
            arrays=tuple(
                leaf
                for leaf in jax.tree.leaves(values)
                if isinstance(leaf, jax.ShapeDtypeStruct)
            ),
            devices=devices,
        )
    )
    resident = frozendict(
        {device: resident[device] + unplaced[device] for device in devices}
    )
    profiler = _ChunkProfiler(
        runtime=runtime,
        regimes=regimes,
        call_inputs=call_inputs,
        # Profiles and their cache keys need only the values' shapes and
        # placement; reading values kept off the device would copy them.
        values=planning_stand_in(values),
        policies=planning_stand_in(policies),
        ages=ages,
        initial_conditions=initial_conditions,
        regime_names_to_ids=regime_names_to_ids,
        population=population,
        original_population=original_population,
        independent_taste=independent_taste,
        prng_impl=prng_impl,
        taste_prng_impl=taste_prng_impl,
        log_level=log_level,
        runtime_checks=runtime_checks,
        resident=resident,
        devices=devices,
        max_compilation_workers=max_compilation_workers,
        group_sizes=group_sizes,
        current_iid_override_schema=current_iid_override_schema,
    )
    plan = _plan_independent_chunks(profiler=profiler, alignment=alignment)
    # Values kept off the device are simulated period by period when there are
    # several chunks, so every chunk's carry is live while one chunk runs. That
    # carry grows with the population, not the width; admit beside it.
    reserves_population_carry = (
        group_sizes is None
        and is_device_read_view(values)
        and plan.profile.n_agents < plan.profile.padded_population
    )
    if reserves_population_carry:
        carry = _population_carry_bytes(
            initial_conditions=initial_conditions,
            agent_devices=runtime.agent_devices,
        )
        # The next period's reads are copied while a period runs.
        prefetch = unplaced
        try:
            plan = _plan_independent_chunks(
                profiler=replace(
                    profiler,
                    resident=frozendict(
                        {
                            device: bytes_
                            + carry.get(device, 0)
                            + prefetch.get(device, 0)
                            for device, bytes_ in resident.items()
                        }
                    ),
                ),
                alignment=alignment,
            )
        except ExecutionPlanningError as error:
            carry_bytes = dict(sorted(carry.items(), key=str))  # noqa: MOR002 - device diagnostics only
            prefetch_bytes = dict(sorted(prefetch.items(), key=str))  # noqa: MOR002 - device diagnostics only
            msg = (
                "Simulating values kept off the device in several chunks runs every "
                "chunk through a period before the next, so every agent's state "
                f"stays on the device: about {carry_bytes!r} "
                "bytes, and the next period's reads are copied early: about "
                f"{prefetch_bytes!r} bytes, beside a chunk's "
                "workspace. Simulate fewer agents per call or raise "
                "ExecutionConfig.device_memory_bytes."
                f"{runtime.execution.device_memory_cap_note()}"
            )
            raise ExecutionPlanningError(msg) from error
    return PreparedSimulationChunks(
        plan=plan,
        call_inputs=call_inputs,
        admitted_inputs=memory.inputs,
        budget_note=runtime.execution.device_memory_cap_note(),
        reserves_population_carry=reserves_population_carry,
    )


def _population_carry_bytes(
    *,
    initial_conditions: InitialConditions,
    agent_devices: tuple[jax.Device, ...],
) -> frozendict[jax.Device, int]:
    """Estimate each agent device's share of every agent's carry.

    A carry holds an agent's states, regime and role, all shaped like its
    initial conditions, and two route trackers of one 32-bit integer each; its
    keys are per chunk. The estimate charges the whole population, the running
    chunk included, whose carry its own profile also charges.
    """
    population = int(initial_conditions["regime_id"].shape[0])
    total = sum(int(column.nbytes) for column in initial_conditions.values())
    # Role (when the initial conditions name none) and the two route trackers.
    total += 3 * population * 4
    share = math.ceil(total / len(agent_devices))
    return frozendict.fromkeys(agent_devices, share)


def _read_bytes(
    *,
    regimes: frozendict[RegimeName, Regime],
    values: DeclaredValues,
    policies: StoredPolicies | None,
    n_steps: int,
    devices: tuple[jax.Device, ...],
) -> frozendict[jax.Device, int]:
    """Estimate each device's most bytes of copies a period's reads keep on it.

    They are the values and policies the period declares, with the values an
    earlier period read that the simulation has not dropped yet. Every argument is
    a planning stand-in: nothing is read.
    """
    active_by_period = forward_regimes_by_period(regimes=regimes, n_steps=n_steps)
    largest: dict[jax.Device, int] = {}
    kept: frozenset[tuple[int, RegimeName]] = frozenset()
    for step in range(n_steps):
        active = active_by_period[step]
        first = first_period_read(active=active, period=step, values=values)
        kept = frozenset(target for target in kept if target[0] >= first) | (
            period_read_targets(active=active, period=step, values=values)
        )
        arrays = [
            values[target_period][regime]
            for target_period, regime in kept  # noqa: MOR006 - byte counts are summed per device
            if regime in values.get(target_period, {})
        ]
        arrays.extend(
            leaf
            for name, _ in active
            for leaf in jax.tree.leaves((policies or {}).get(step, {}).get(name))
            if isinstance(leaf, jax.Array | jax.ShapeDtypeStruct)
        )
        need = declared_bytes_by_device(arrays=tuple(arrays), devices=devices)
        for device, bytes_ in need.items():
            largest[device] = max(largest.get(device, 0), bytes_)
    return frozendict(largest)


def _simulation_chunk_profile_key(
    *,
    runtime: SimulationRuntime,
    regimes: frozendict[str, Regime],
    call_inputs: SimulationCallInputs,
    values: DeclaredValues,
    policies: StoredPolicies | None,
    ages: TimeAxis,
    initial_conditions: InitialConditions,
    regime_names_to_ids: RegimeNamesToIds,
    n_agents: int,
    population: int,
    original_population: int,
    widths: frozendict[str, int],
    independent_taste: bool,
    prng_impl: str | None = None,
    taste_prng_impl: str = "threefry2x32",
    log_level: LogLevel,
    runtime_checks: bool = True,
    group_sizes: tuple[int, ...] | None = None,
    current_iid_override_schema: CurrentIIDOverrideSchema = frozendict(),
) -> tuple[Hashable, ...]:
    """Return the canonical, versioned cache key for `profile_simulation_chunk`.

    Every component is either immutable static identity or an abstract
    (shape/dtype/weak-type/sharding) description of a dynamic leaf — never a
    concrete value. Two calls whose dynamic parameters, initial states,
    solution/replay arrays or process probabilities differ only in value (not
    shape/dtype/sharding) hash to the same key and share the cached profile;
    the caller's admission formula still re-runs against current owners.

    Conservative, documented limitations:
    - `policies` is keyed by `_abstract_value_key`, exactly like every other
      dynamic argument: its period/regime/leaf-name structure plus each
      leaf's shape, dtype, weak type and sharding. Two policy mappings that
      agree on all of that share a cached profile even when their numerical
      contents differ, which is the intended behaviour (the profile depends
      only on abstract metadata). What this does *not* distinguish is a
      policy's internal wiring: if two policy payloads present identical
      abstract leaves but route them through different callables, the key
      cannot tell them apart.
    - The regime read/transfer graph is not walked
      independently; it is approximated by the regime/base-space identity and
      shape metadata already covered below. A change to the transfer graph
      that leaves every covered shape untouched (extremely unlikely given how
      regimes are constructed) would not be distinguished by this key.
    """
    version = 9  # bump when any component below changes meaning
    key_version = ("chunk-profile-key", version)
    program_identity = (
        frozenset(regimes),
        frozendict(
            {name: frozenset(regime.active_periods) for name, regime in regimes.items()}
        ),
        # A supplied shock is an argument of the transition, a drawn one is not.
        frozendict(
            {
                (name, period): supplied_shock_argument_names(
                    regime=regime, period=period
                )
                for name, regime in regimes.items()
                for period in regime.simulation.programs.transition
            }
        ),
        _hashable_metadata(regime_names_to_ids),
        step_count(ages),
    )
    argument_metadata = (
        current_iid_override_schema,
        _abstract_value_key(value=call_inputs.flat_params),
        _abstract_value_key(
            value=frozendict(
                {
                    name: (space.states, space.actions)
                    for name, space in call_inputs.base_state_action_spaces.items()
                }
            )
        ),
        _abstract_value_key(value=values),
        _abstract_value_key(value=initial_conditions),
        _abstract_value_key(value=ages.values),
    )
    population_metadata = (n_agents, population, original_population, group_sizes)
    devices_and_backend = (
        tuple((device.platform, device.id) for device in runtime.agent_devices),
        runtime.enable_jit,
        runtime.execution.simulation_sharding,
        runtime.execution.arithmetic,
        runtime.execution.device_ids,
        runtime.execution.device_memory_bytes,
    )
    diagnostics_and_precision = (
        log_level,
        runtime_checks,
        independent_taste,
        prng_impl or jax.config.jax_default_prng_impl,
        taste_prng_impl,
        _trace_settings_key(),
    )
    # Policies are rebuilt per solve, so their Python identity is never stable
    # across calls even for numerically identical content; key their abstract
    # (type/shape-only, never value) structure instead, exactly like every
    # other dynamic argument above.
    policy_identity = None if policies is None else _abstract_value_key(value=policies)
    return (
        key_version,
        program_identity,
        widths,
        argument_metadata,
        population_metadata,
        devices_and_backend,
        diagnostics_and_precision,
        policy_identity,
    )


@dataclass(frozen=True, kw_only=True)
class _ChunkProfiler:
    """Transient search inputs, released after selecting one immutable profile."""

    runtime: SimulationRuntime
    regimes: frozendict[str, Regime]
    call_inputs: SimulationCallInputs
    values: DeclaredValues
    ages: TimeAxis
    initial_conditions: InitialConditions
    regime_names_to_ids: RegimeNamesToIds
    population: int
    original_population: int
    independent_taste: bool
    prng_impl: str | None = None
    taste_prng_impl: str = "threefry2x32"
    log_level: LogLevel
    runtime_checks: bool = True
    resident: frozendict[jax.Device, int]
    devices: tuple[jax.Device, ...]
    policies: StoredPolicies | None = None
    max_compilation_workers: int | None = None
    group_sizes: tuple[int, ...] | None = None
    current_iid_override_schema: CurrentIIDOverrideSchema = frozendict()

    def planning_population(self, *, alignment: int) -> int:
        """Return the largest extent one chunk can need: a group, or everyone."""
        if self.group_sizes is None:
            return self.population
        return grouped_extent(sizes=self.group_sizes, alignment=alignment)

    def profile_widths(
        self, *, n_agents: int, widths: frozendict[str, int]
    ) -> SimulationChunkProfile:
        """Profile exactly one whole inner map without reopening its search.

        A hit reuses the immutable multi-stage profile (compiled executables
        and byte counts) built for an identical abstract key; it never skips
        the caller's admission formula, which always re-runs against the
        returned profile and this call's own resident-bytes ledger.

        The builder is a `functools.partial` over the module-level
        `profile_simulation_chunk`, never a nested `def`: a nested `def` here
        would be re-wrapped by the beartype claw on every call and would close
        over `self`, keeping this call's arrays and compiled executables
        reachable from the retained wrapper (see `_lcm/utils/functools.py` and
        the module-level callbacks in `chunk_profile_inventory.py`). The
        partial itself is dropped as soon as `get_or_build` returns.

        Profiling stops at the first program that alone does not fit beside this
        call's resident bytes. That program is kept as the entry, so a repeated
        call refuses the candidate without lowering anything; once the residency
        has fallen enough for the program to fit, the candidate is profiled again.

        Raises:
            StageOverBudgetError: One program alone exceeds the budget.

        """
        stage_budget = StageBudget.beside(
            budget_bytes=_device_budget(self.runtime.execution.device_memory_bytes),
            resident=self.resident,
        )
        arguments = {
            "runtime": self.runtime,
            "regimes": self.regimes,
            "values": self.values,
            "policies": self.policies,
            "ages": self.ages,
            "initial_conditions": self.initial_conditions,
            "regime_names_to_ids": self.regime_names_to_ids,
            "n_agents": n_agents,
            "population": self.population,
            "original_population": self.original_population,
            "widths": widths,
            "independent_taste": self.independent_taste,
            "prng_impl": self.prng_impl,
            "taste_prng_impl": self.taste_prng_impl,
            "log_level": self.log_level,
            "runtime_checks": self.runtime_checks,
            "group_sizes": self.group_sizes,
            "current_iid_override_schema": self.current_iid_override_schema,
        }
        entry = profile_cache_registry().get_or_build(
            runtime_token=self.runtime.profile_cache_token,
            key=_simulation_chunk_profile_key(
                call_inputs=self.call_inputs, **arguments
            ),
            build=partial(
                _profile_until_over_budget,
                profile=partial(
                    profile_simulation_chunk,
                    flat_params=self.call_inputs.flat_params,
                    base_spaces=self.call_inputs.base_state_action_spaces,
                    max_compilation_workers=self.max_compilation_workers,
                    stage_budget=stage_budget,
                    **arguments,
                ),
            ),
            accept=partial(_entry_still_holds, stage_budget=stage_budget),
        )
        if isinstance(entry, OverBudgetStage):
            raise StageOverBudgetError(entry)
        return entry


def _profile_until_over_budget(
    *, profile: Callable[[], SimulationChunkProfile]
) -> SimulationChunkProfile | OverBudgetStage:
    """Profile one candidate, or return the first stage that alone cannot fit."""
    try:
        return profile()
    except StageOverBudgetError as error:
        return error.stage


# keyword-only-exempt: library-callback=SharedCache.get_or_build_outside_lock
def _entry_still_holds(
    entry: SimulationChunkProfile | OverBudgetStage, *, stage_budget: StageBudget
) -> bool:
    """Accept every complete profile, and a refusal only while it still refuses."""
    return not isinstance(entry, OverBudgetStage) or stage_budget.refuses(entry)


def _device_budget(device_memory_bytes: int | None) -> int:
    """Return the per-device budget a chunk is admitted against."""
    if device_memory_bytes is None:
        raise ExecutionPlanningError("Chunk admission needs a budget.")
    return device_memory_bytes


def _outer_chunk_agents(
    *,
    population: int,
    alignment: int,
    configured: frozendict[str, int],
    ceilings: frozendict[str, int],
) -> int:
    """Return the agents of one outer chunk, padding included.

    A chunk holds the whole population unless `axis_widths` or
    `axis_width_ceilings` names a smaller agent width; the smallest of these is
    rounded up to a multiple of the agent-device count.
    """
    extent = min(
        population,
        configured.get("agent", population),
        ceilings.get("agent", population),
    )
    return -(-extent // alignment) * alignment


def _starting_width_maps(
    *,
    axes: tuple[ReducedAxis | TiledOutputAxis, ...],
    configured: frozendict[str, int],
    ceilings: frozendict[str, int],
) -> tuple[frozendict[str, int], ...]:
    """Return the full map and, where it differs, the bootstrap map.

    A pin no program's axis declares, such as an agent pin beside one agent, is
    kept. Declared axes keep the enumerator's admissible clamp.
    """
    full = {axis.name: axis.extent for axis in axes} | dict(configured)
    choices = tuple(
        frozendict(
            dict(configured)
            | dict(
                workspace_width_candidates(
                    axes=axes,
                    fixed_widths=frozendict(pins),
                    width_ceilings=ceilings,
                    budget_bytes=None,
                )[0]
            )
        )
        for pins in (full, configured)
    )
    return choices[:1] if choices[0] == choices[1] else choices


def _plan_independent_chunks(
    *, profiler: _ChunkProfiler, alignment: int
) -> SimulationChunkPlan:
    """Admit the outer chunk at the widest inner widths whose exact profile fits.

    The chunk extent is fixed before anything is compiled (see
    `_outer_chunk_agents`). Every axis is tried at its full extent first, unless
    pinned or capped. An explicit agent width stops there: a refusal raises.
    Otherwise the agent tile is narrowed while every other axis keeps its
    starting-map width (see `_narrow_agent_tile`), and only when no such tile fits
    is the conservative bootstrap map profiled.

    Raises:
        ExecutionPlanningError: No profiled width map fits the budget.

    """
    started = perf_counter()
    execution = profiler.runtime.execution
    budget = _device_budget(execution.device_memory_bytes)
    fixed_agents = "agent" in execution.axis_widths
    extent = _outer_chunk_agents(
        population=profiler.planning_population(alignment=alignment),
        alignment=alignment,
        configured=execution.axis_widths,
        ceilings=execution.axis_width_ceilings,
    )
    axes = _common_axes(regimes=profiler.regimes, n_agents=extent)
    full, *bootstrap = _starting_width_maps(
        axes=axes,
        configured=execution.axis_widths,
        ceilings=execution.axis_width_ceilings,
    )
    selected, receipt = _profile_independent_candidate(
        profiler=profiler, n_agents=extent, widths=full
    )
    attempts = (receipt,)
    reason = "full width map admitted"
    if selected is None and not fixed_agents:
        selected, receipts = _narrow_agent_tile(
            profiler=profiler,
            n_agents=extent,
            maps=_agent_tile_maps(
                axes=axes, full=full, ceilings=execution.axis_width_ceilings
            ),
        )
        attempts += receipts
        reason = "agent tile narrowed; every other axis kept at its starting-map width"
        if selected is None and bootstrap:
            selected, receipt = _profile_independent_candidate(
                profiler=profiler, n_agents=extent, widths=bootstrap[0]
            )
            attempts += (receipt,)
            reason = "bootstrap width map admitted"
    if selected is None:
        raise ExecutionPlanningError(
            _refusal_message(
                attempts=attempts, budget=budget, fixed_agents=fixed_agents
            )
            + execution.device_memory_cap_note()
        )
    return replace(
        selected,
        receipt=IndependentChunkReceipt(
            original_population=profiler.original_population,
            entry_population=profiler.population,
            alignment=alignment,
            attempts=attempts,
            selected_agents=extent,
            axis_widths=selected.profile.axis_widths,
            stopping_reason=reason,
            planning_seconds=perf_counter() - started,
            frontier_version=5,
        ),
    )


def _refusal_message(
    *, attempts: tuple[ChunkCandidateReceipt, ...], budget: int, fixed_agents: bool
) -> str:
    """Name the closest candidate's required bytes and what to change."""
    closest = min(attempts, key=_required_bytes_of_candidate)
    device = closest.limiting_device
    remedy = (
        "axis_widths['agent'] fixes this width, so no other was tried: fix a "
        "smaller one, or cap or fix the other axes."
        if fixed_agents
        else "Simulate in smaller chunks by setting axis_widths['agent'] or "
        "axis_width_ceilings['agent']."
    )
    return (
        f"No simulation chunk of {closest.n_agents} agents fits the {budget}-byte "
        f"device budget ({len(attempts)} candidates profiled). At widths "
        f"{dict(closest.axis_widths)!r} it needs "
        f"{'' if closest.complete else 'at least '}{device.required_bytes} bytes, "
        f"{device.max_stage_bytes} of them for {device.limiting_stage!r}. {remedy}"
    )


def _required_bytes_of_candidate(receipt: ChunkCandidateReceipt) -> int:
    """Order candidates by the bytes their tightest device needs."""
    return receipt.limiting_device.required_bytes


def _agent_tile_maps(
    *,
    axes: tuple[ReducedAxis | TiledOutputAxis, ...],
    full: frozendict[str, int],
    ceilings: frozendict[str, int],
) -> tuple[frozendict[str, int], ...]:
    """Return the full map at each narrower power-of-two agent tile, widest first.

    The tiles run from `AGENT_TILE_FLOOR` up to, but not including, the full map's
    agent width. Every map passes through the same admissible clamp as the full map,
    and a map the clamp makes equal to the full map or to a wider tile's map is
    dropped. A full map without an agent axis, or with an agent width at or below
    the floor, yields none.
    """
    full_width = full.get("agent", 0)
    tiles = []
    width = AGENT_TILE_FLOOR
    while width < full_width:
        tiles.append(width)
        width *= 2
    maps: list[frozendict[str, int]] = []
    for tile in reversed(tiles):
        widths = frozendict(
            dict(full)
            | dict(
                workspace_width_candidates(
                    axes=axes,
                    fixed_widths=frozendict(dict(full) | {"agent": tile}),
                    width_ceilings=ceilings,
                    budget_bytes=None,
                )[0]
            )
        )
        if widths != full and widths not in maps:
            maps.append(widths)
    return tuple(maps)


def _narrow_agent_tile(
    *,
    profiler: _ChunkProfiler,
    n_agents: int,
    maps: tuple[frozendict[str, int], ...],
) -> tuple[SimulationChunkPlan | None, tuple[ChunkCandidateReceipt, ...]]:
    """Admit an agent tile by bisection, or `None` when the narrowest is refused.

    Also returns the receipt of every profiled tile, in profiling order.

    Agents are independent, so a narrower agent tile adds no reduction and keeps
    every reduced axis whole; a narrower action block instead folds the product
    in sequential blocks and evaluates each action from its flat index. The
    narrowest map is profiled first, so a product too large for any agent tile
    costs one profile before the bootstrap map takes over. Once it fits, the
    search bisects between the widest admitted and the narrowest refused tile,
    the full map counting as refused, so it needs about the logarithm of the
    number of tiles in profiles.

    Bisection treats a refusal as refusing every wider tile, an exception to the
    planner's rule of extrapolating no refusal between shapes. Where memory is not
    monotone in the tile, it can return a narrower tile than the widest that fits;
    it always returns one whose own profile was admitted.
    """
    if not maps:
        return None, ()
    ascending = maps[::-1]
    admitted, receipt = _profile_independent_candidate(
        profiler=profiler, n_agents=n_agents, widths=ascending[0]
    )
    receipts = [receipt]
    if admitted is None:
        return None, tuple(receipts)
    fits, refused = 0, len(ascending)
    while refused - fits > 1:
        middle = (fits + refused) // 2
        candidate, receipt = _profile_independent_candidate(
            profiler=profiler, n_agents=n_agents, widths=ascending[middle]
        )
        receipts.append(receipt)
        if candidate is None:
            refused = middle
        else:
            fits, admitted = middle, candidate
    return admitted, tuple(receipts)


def _profile_independent_candidate(
    *,
    profiler: _ChunkProfiler,
    n_agents: int,
    widths: frozendict[str, int],
) -> tuple[SimulationChunkPlan | None, ChunkCandidateReceipt]:
    """Profile once, keeping scalar evidence and no rejected executable owners.

    A refusal is logged at `log_level="progress"`.

    Returns:
        The plan when the complete profile is admitted, else `None`, and the
        candidate's receipt.

    """
    started = perf_counter()
    budget = _device_budget(profiler.runtime.execution.device_memory_bytes)
    try:
        profile = profiler.profile_widths(n_agents=n_agents, widths=widths)
    except StageOverBudgetError as error:
        plan = None
        receipt = ChunkCandidateReceipt(
            n_agents=n_agents,
            axis_widths=widths,
            admitted=False,
            complete=False,
            devices=_over_budget_devices(profiler=profiler, stage=error.stage),
            profile_seconds=perf_counter() - started,
            stage_entries=1,
        )
    else:
        elapsed = perf_counter() - started
        if profile.n_agents != n_agents or dict(profile.axis_widths) != dict(widths):
            raise ExecutionPlanningError(
                "Independent chunk profile changed its extent or widths."
            )
        required = _required_bytes(
            profile=profile, resident=profiler.resident, devices=profiler.devices
        )
        admitted = all(value <= budget for value in required.values())
        plan = (
            SimulationChunkPlan(profile=profile, required_bytes=required)
            if admitted
            else None
        )
        receipt = ChunkCandidateReceipt(
            n_agents=n_agents,
            axis_widths=profile.axis_widths,
            admitted=admitted,
            complete=True,
            devices=_profiled_devices(
                profiler=profiler, profile=profile, required=required
            ),
            profile_seconds=elapsed,
            stage_entries=len(profile.stages) + len(profile.host_stages),
        )
    if plan is None:
        device = receipt.limiting_device
        get_logger(
            log_level=profiler.log_level, runtime_checks=profiler.runtime_checks
        ).info(
            "Simulation chunk refused: %d agents at widths %s need %s%d bytes per "
            "device, the budget is %d (%s reserves %d, %d are already in use)",
            n_agents,
            dict(widths),
            "" if receipt.complete else "at least ",
            device.required_bytes,
            budget,
            device.limiting_stage,
            device.max_stage_bytes,
            device.resident_bytes,
        )
    return plan, receipt


def _over_budget_devices(
    *, profiler: _ChunkProfiler, stage: OverBudgetStage
) -> tuple[ChunkDeviceReceipt, ...]:
    """Count the resident bytes and the one stage that already exceeds the budget."""
    return tuple(
        ChunkDeviceReceipt(
            platform=device.platform,
            device_id=device.id,
            resident_bytes=profiler.resident[device],
            fixed_bytes=0,
            output_bytes=0,
            max_stage_bytes=stage.reservation_bytes if device in stage.devices else 0,
            limiting_stage=stage.name if device in stage.devices else None,
            required_bytes=profiler.resident[device]
            + (stage.reservation_bytes if device in stage.devices else 0),
        )
        for device in profiler.devices
    )


def _profiled_devices(
    *,
    profiler: _ChunkProfiler,
    profile: SimulationChunkProfile,
    required: frozendict[jax.Device, int],
) -> tuple[ChunkDeviceReceipt, ...]:
    """Decompose a complete profile's required bytes on every budgeted device."""
    devices = []
    for device in profiler.devices:
        limiting = max(
            (stage for stage in profile.stages if device in stage.devices),
            key=lambda stage: stage.reservation_bytes,
            default=None,
        )
        devices.append(
            ChunkDeviceReceipt(
                platform=device.platform,
                device_id=device.id,
                resident_bytes=profiler.resident[device],
                fixed_bytes=profile.fixed_reservation.get(device, 0),
                output_bytes=profile.output_reservation.get(device, 0),
                max_stage_bytes=0 if limiting is None else limiting.reservation_bytes,
                limiting_stage=None if limiting is None else limiting.name,
                required_bytes=required[device],
            )
        )
    return tuple(devices)


def _common_axes(
    *, regimes: frozendict[str, Regime], n_agents: int
) -> tuple[ReducedAxis | TiledOutputAxis, ...]:
    """Combine reduced axes before tiled axes, as in CoreExecutionRequirements.

    The bootstrap tile cap depends on earlier widths. Within each kind, the
    first declaration in regime ID, program family and active period order
    fixes the axis position even when a later declaration widens it.
    """
    axes: dict[str, ReducedAxis | TiledOutputAxis] = {}
    reduced: list[str] = []
    tiled: list[str] = []
    for regime in values_by_position(
        mapping=regimes, position=lambda item: item.regime_id
    ):
        programs = regime.simulation.programs
        for family in (
            programs.policy_prepare,
            programs.decision,
            programs.transition,
            programs.route,
            programs.gate_fold,
            programs.gate_route,
        ):
            for period in regime.active_periods:
                if period not in family:
                    continue
                for declared in family[period].requirements.axes:
                    axis = (
                        replace(declared, extent=n_agents)
                        if declared.name == "agent"
                        else declared
                    )
                    if axis.extent == 1:
                        continue
                    previous = axes.get(axis.name)
                    if previous is None:
                        names = reduced if isinstance(axis, ReducedAxis) else tiled
                        names.append(axis.name)
                    else:
                        representative = (
                            previous if previous.extent >= axis.extent else axis
                        )
                        axis = replace(
                            representative,
                            minimum_width=max(
                                previous.minimum_width, axis.minimum_width
                            ),
                            alignment=math.lcm(previous.alignment, axis.alignment),
                        )
                    axes[axis.name] = axis
    return values_in_order(mapping=frozendict(axes), names=(*reduced, *tiled))
