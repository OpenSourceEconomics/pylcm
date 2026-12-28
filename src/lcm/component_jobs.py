"""Split one block-major solve into independent component jobs, and collect them.

A block-major model (`ExecutionConfig(invariant_block_widths={...: 1},
invariant_block_schedule=InvariantBlockSchedule.BLOCK_MAJOR)`) solves each code
of its blocked state as an independent problem. A component job runs that
block-major engine on some of the codes, so jobs on separate nodes or processes
exchange nothing while they run:

1. `plan_component_jobs` assigns the codes to jobs and writes the task manifest,
   which pins the model, parameters, precision and pylcm build every job must
   reproduce.
2. `run_component_job` runs one job. It takes the model and parameters the
   user's script builds, solves the job's codes and, when the plan simulates,
   simulates the agents holding them; then it publishes one fragment.
3. `collect_component_jobs` verifies every fragment and returns the complete
   result: the solution a single block-major solve publishes and, when the plan
   simulates, the panel of the whole population in its original order.

A job is the unit of retry: rerunning one replaces its fragment. A missing,
failed, duplicated, stale or corrupt fragment is refused, never collected into a
partial result.

Workers and the collector use the same log level, JIT/action configuration,
compiler versions/options, installed native build and kind of hardware. These
execution choices are recorded separately from the mathematical solution identity.
Effective ambient JIT, PRNG implementation, seed offset and Threefry partitioning
also match across numeric workers, collection and the single-process reference.
"""

import contextlib
import functools
import hashlib
import json
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import cast

import jax
import jaxlib
import numpy as np
import pandas as pd

import _lcm
import lcm
from _lcm import version as _version
from _lcm.egm.upper_envelope._exact_affine.ffi import _installed_native_directory
from _lcm.engine import (
    PERSISTED_FIELD_NAMES,
    PeriodRegimeSimulationData,
    placed_devices_for_ids,
)
from _lcm.persistence.solution import (
    _require_exact_dict,
    _require_exact_list,
    _require_nonnegative_exact_int,
    _require_positive_exact_int,
    _require_sha256,
)
from _lcm.simulation.agent_devices import simulation_agent_devices
from _lcm.simulation.agent_groups import ComponentProgress, group_codes, group_sizes
from _lcm.simulation.chunk_offload import chunk_host_device
from _lcm.simulation.programs import forward_regimes_by_period
from _lcm.simulation.random_address import RANDOM_ADDRESS_VERSION
from _lcm.solution.artifacts import fingerprint_flat_params
from _lcm.solution.block_major import (
    RetainedComponentValues,
    invariant_components,
)
from _lcm.solution.component_fragments import (
    FORMAT_VERSION,
    FRAGMENT_DIRECTORY,
    PLAN_FILE,
    PLAN_FORMAT,
    Coordinate,
    Fragment,
    FragmentPanel,
    LeafAddress,
    array_checksum,
    canonical_json,
    failure_job,
    failure_name,
    fragment_job,
    fragment_name,
    read_fragment,
    sha256_hex,
    write_fragment,
    write_json_atomically,
)
from _lcm.transition_checks import validate_transitions
from _lcm.typing import (
    FlatParams,
    FrozenJSONValue,
    InitialConditions,
    JSONValue,
    frozen_host_array,
    read_only_host_array,
)
from _lcm.utils.containers import freeze_json, thaw_json
from _lcm.utils.logging import LogLevel, get_logger
from lcm.exceptions import ExecutionPlanningError, SolutionIntegrityError
from lcm.model import _VALUES_RETAINED_ON_THE_HOST, Model
from lcm.result import SimulationResult
from lcm.solver_api import ResultRetention, SolutionResult, ValueStore
from lcm.typing import (
    RegimeName,
    StateName,
    UserInitialConditions,
    UserParams,
    ValueND,
)

__all__ = [
    "CollectedComponentJobs",
    "ComponentJobPlan",
    "collect_component_jobs",
    "load_component_job_plan",
    "plan_component_jobs",
    "run_component_job",
]

_SCHEDULE_REMEDY = (
    "Build the model with ExecutionConfig(invariant_block_widths={<state>: 1}, "
    "invariant_block_schedule=InvariantBlockSchedule.BLOCK_MAJOR)."
)


@dataclass(frozen=True, kw_only=True)
class ComponentJobPlan:
    """The task manifest of one set of component jobs."""

    directory: Path
    """The directory holding the plan and the jobs' fragments."""

    plan_id: str
    """Identifier of this plan; fragments of another plan are refused."""

    digest: str
    """SHA-256 of the plan file every fragment records."""

    state_name: StateName
    """The blocked state whose codes are divided."""

    codes: tuple[int, ...]
    """Every code of the state, in grid order."""

    jobs: tuple[tuple[int, ...], ...]
    """The codes of each job, each in grid order."""

    identity: frozendict[str, FrozenJSONValue]
    """Model, parameter, precision, build and solve-configuration identity."""

    seed: int | None
    """Simulation seed, or `None` for a plan that does not simulate."""

    n_agents: int | None
    """Number of simulated agents, or `None` for a plan that does not simulate."""

    initial_conditions_sha256: str | None
    """Digest of the planned population, or `None` for a plan that does not simulate."""

    job_rows_sha256: tuple[str, ...] | None
    """Digest of each job's original rows, or `None` for a solve-only plan."""

    code_counts: tuple[int, ...] | None
    """Agents holding each code, in grid order, or `None` for a solve-only plan."""

    @property
    def simulates(self) -> bool:
        """Whether the jobs simulate their codes' agents."""
        return self.seed is not None


@dataclass(frozen=True, kw_only=True, eq=False)
class CollectedComponentJobs:
    """The complete result of a set of component jobs."""

    plan: ComponentJobPlan
    """The plan the jobs ran."""

    solution: SolutionResult
    """Every value, as the single-process block-major solve publishes it."""

    simulation: SimulationResult | None
    """The whole population's panel, or `None` for a plan that does not simulate."""


def plan_component_jobs(
    *,
    model: Model,
    params: UserParams,
    directory: Path,
    n_jobs: int | None = None,
    assignment: tuple[tuple[int, ...], ...] | None = None,
    initial_conditions: UserInitialConditions | pd.DataFrame | None = None,
    seed: int | None = None,
) -> ComponentJobPlan:
    """Divide the blocked state's codes into jobs and write the task manifest.

    Args:
        model: A block-major model.
        params: The parameters every job solves with.
        directory: Where the plan and the fragments go; absent or empty.
        n_jobs: Number of jobs, each taking a contiguous run of codes in grid
            order, larger runs first. Give this or `assignment`.
        assignment: The codes of each job. Every code appears in exactly one
            nonempty job.
        initial_conditions: The population every job simulates its codes'
            agents of, or `None` for jobs that only solve. Give it together
            with `seed`.
        seed: The simulation seed, given together with `initial_conditions`.

    Returns:
        The plan, as every job reads it back.

    Raises:
        ExecutionPlanningError: The model is not block-major, the split is
            invalid, only one of `initial_conditions` and `seed` is given, or
            `directory` is not empty.

    """
    _fail_if_not_block_major(model=model)
    state_name, codes = _get_model_components(model=model)
    jobs = _split_codes(codes=codes, n_jobs=n_jobs, assignment=assignment)
    if (initial_conditions is None) != (seed is None):
        msg = (
            "A simulating plan needs both initial_conditions and seed; pass both "
            "to simulate in the jobs, or neither to solve only."
        )
        raise ExecutionPlanningError(msg)
    if seed is not None and type(seed) is not int:
        msg = "A simulation seed must be an exact integer."
        raise ExecutionPlanningError(msg)
    n_agents = (
        None
        if initial_conditions is None
        else _n_agents(initial_conditions=initial_conditions)
    )
    if n_agents == 0:
        msg = "A simulating component plan requires a nonempty overall population."
        raise ExecutionPlanningError(msg)
    if directory.exists() and any(directory.iterdir()):
        msg = (
            f"The plan directory {directory} is not empty; a plan never adopts the "
            "files of another plan. Pass a new or empty directory."
        )
        raise ExecutionPlanningError(msg)
    if initial_conditions is None:
        flat_params = model._process_params(params=params)  # noqa: SLF001
        planned_rows = None
    else:
        canonical, flat_params, supplied_frames = model._canonical_feasibility_inputs(  # noqa: SLF001
            initial_conditions=initial_conditions, params=params
        )
        if supplied_frames.entries:
            raise ExecutionPlanningError(
                "Component job populations require ordinary state columns; "
                "tagged current IID inputs are not represented by their population "
                "digest and worker transport."
            )
        planned_rows = _planned_rows(
            model=model,
            jobs=jobs,
            codes=codes,
            initial_conditions=canonical,
            n_agents=cast("int", n_agents),
        )
    (directory / FRAGMENT_DIRECTORY).mkdir(parents=True, exist_ok=True)
    write_json_atomically(
        path=directory / PLAN_FILE,
        payload={
            "format": PLAN_FORMAT,
            "format_version": FORMAT_VERSION,
            "plan_id": uuid.uuid4().hex,
            "identity": _identity(model=model, flat_params=flat_params),
            "state_name": state_name,
            "codes": list(codes),
            "jobs": [list(job) for job in jobs],
            "simulation": None
            if initial_conditions is None or planned_rows is None
            else {
                "seed": seed,
                "n_agents": n_agents,
                "initial_conditions_sha256": _initial_conditions_sha256(
                    initial_conditions=initial_conditions
                ),
                "job_rows_sha256": list(planned_rows[0]),
                "code_counts": list(planned_rows[1]),
            },
        },
    )
    return load_component_job_plan(directory=directory)


def load_component_job_plan(*, directory: Path) -> ComponentJobPlan:
    """Read the task manifest a launcher wrote into `directory`.

    Raises:
        SolutionIntegrityError: The plan file is missing or not a plan.

    """
    path = directory / PLAN_FILE
    try:
        payload = path.read_bytes()
        plan = _require_exact_dict(
            value=json.loads(payload), label="component job plan"
        )
        format_version = _require_nonnegative_exact_int(
            value=plan["format_version"], label="component plan format version"
        )
        if (plan["format"], format_version) != (PLAN_FORMAT, FORMAT_VERSION):
            msg = f"{path} is not a {PLAN_FORMAT!r} version {FORMAT_VERSION} plan."
            raise SolutionIntegrityError(msg)
        simulation = (
            None
            if plan["simulation"] is None
            else _require_exact_dict(value=plan["simulation"], label="simulation plan")
        )
        seed = None if simulation is None else simulation["seed"]
        if simulation is not None and type(seed) is not int:
            msg = "A simulation seed must be an exact integer."
            raise SolutionIntegrityError(msg)
        codes = tuple(
            _require_nonnegative_exact_int(value=code, label="component plan code")
            for code in _require_exact_list(
                value=plan["codes"], label="component codes"
            )
        )
        jobs = tuple(
            tuple(
                _require_nonnegative_exact_int(value=code, label="component job code")
                for code in _require_exact_list(value=job, label="component job codes")
            )
            for job in _require_exact_list(value=plan["jobs"], label="component jobs")
        )
        _split_codes(codes=codes, n_jobs=None, assignment=jobs)
        job_rows_sha256 = (
            None
            if simulation is None
            else tuple(
                _require_sha256(value=digest, label="component job rows")
                for digest in _require_exact_list(
                    value=simulation["job_rows_sha256"],
                    label="component job row digests",
                )
            )
        )
        if job_rows_sha256 is not None and len(job_rows_sha256) != len(jobs):
            msg = "Job row digests do not match the planned code jobs."
            raise SolutionIntegrityError(msg)
        n_agents = (
            None
            if simulation is None
            else _require_positive_exact_int(
                value=simulation["n_agents"], label="simulation population count"
            )
        )
        code_counts = (
            None
            if simulation is None
            else tuple(
                _require_nonnegative_exact_int(value=count, label="code population")
                for count in _require_exact_list(
                    value=simulation["code_counts"], label="code populations"
                )
            )
        )
        if code_counts is not None and (
            len(code_counts) != len(codes) or sum(code_counts) != n_agents
        ):
            msg = (
                f"Code populations {code_counts!r} do not give one count per code "
                f"of {codes!r} summing to the population of {n_agents}."
            )
            raise SolutionIntegrityError(msg)
        return ComponentJobPlan(
            directory=directory,
            plan_id=str(plan["plan_id"]),
            digest=sha256_hex(payload),
            state_name=str(plan["state_name"]),
            codes=codes,
            jobs=jobs,
            identity=freeze_json(cast("Mapping[str, JSONValue]", plan["identity"])),
            seed=cast("int | None", seed),
            n_agents=n_agents,
            initial_conditions_sha256=None
            if simulation is None
            else _require_sha256(
                value=simulation["initial_conditions_sha256"],
                label="initial population digest",
            ),
            job_rows_sha256=job_rows_sha256,
            code_counts=code_counts,
        )
    except (OSError, KeyError, TypeError, ValueError, ExecutionPlanningError) as error:
        msg = f"{path} cannot be read as a component job plan: {error}"
        raise SolutionIntegrityError(msg) from error


def run_component_job(
    *,
    model: Model,
    params: UserParams,
    directory: Path,
    job: int,
    log_level: LogLevel,
    initial_conditions: UserInitialConditions | pd.DataFrame | None = None,
    max_compilation_workers: int | None = None,
) -> Path:
    """Run one job of a plan and publish its fragment.

    The job solves each of its codes through every period on the block-major
    engine. When the plan simulates, it simulates the agents holding its
    codes while their values are on the device, on the chunks and with the
    random keys the whole population's simulation gives them. Whatever the job
    raises, it records the failure, publishes no fragment and re-raises.

    Args:
        model: The block-major model the plan was made for.
        params: The parameters the plan was made with.
        directory: The plan directory.
        job: Index of the job in the plan.
        log_level: Console verbosity of the solve and simulation. Numerical
            runtime checks remain enabled.
        initial_conditions: The planned population; required exactly when the
            plan simulates.
        max_compilation_workers: Maximum threads for parallel XLA compilation.

    Returns:
        The path of the published fragment.

    Raises:
        ExecutionPlanningError: The job is not in the plan, the model or
            parameters do not reproduce the plan's identity, or the population
            is missing, unexpected or differs from the plan's.

    """
    _fail_if_not_block_major(model=model)
    model._sealed_bindings.fail_if_moved()  # noqa: SLF001
    plan = load_component_job_plan(directory=directory)
    if type(job) is not int or not 0 <= job < len(plan.jobs):
        msg = (
            f"Job {job} is not a job of the plan in {directory}, which has "
            f"{len(plan.jobs)} jobs numbered from 0."
        )
        raise ExecutionPlanningError(msg)
    flat_params = model._process_params(params=params)  # noqa: SLF001
    _fail_if_identity_differs(
        model=model,
        plan=plan,
        identity=_identity(model=model, flat_params=flat_params),
        source=f"job {job}",
    )
    _fail_if_population_differs(plan=plan, initial_conditions=initial_conditions)
    fragments = directory / FRAGMENT_DIRECTORY
    codes = plan.jobs[job]
    try:
        if plan.simulates:
            retained, panel = _simulate_job(
                model=model,
                params=params,
                plan=plan,
                codes=codes,
                initial_conditions=initial_conditions,
                log_level=log_level,
                max_compilation_workers=max_compilation_workers,
            )
        else:
            retained = _solve_job(
                model=model,
                flat_params=flat_params,
                codes=codes,
                log_level=log_level,
                max_compilation_workers=max_compilation_workers,
            )
            panel = None
        path = fragments / fragment_name(job=job)
        write_fragment(
            path=path,
            header=frozendict(
                {
                    "plan_sha256": plan.digest,
                    "plan_id": plan.plan_id,
                    "job": job,
                    "codes": list(codes),
                    "identity": dict(plan.identity),
                    "execution": _execution_record(model=model, log_level=log_level),
                }
            ),
            coordinates=retained.coordinates,
            # Jobs run with device value storage only, so every block is already
            # NumPy and `np.asarray` returns it unchanged.
            values=frozendict(
                {
                    code: frozendict(
                        {
                            coordinate: np.asarray(block)
                            for coordinate, block in retained.host_blocks(
                                code=code
                            ).items()
                        }
                    )
                    for code in codes
                }
            ),
            panel=panel,
        )
    except BaseException as error:
        # The job's own error is what the caller sees, even when the record
        # cannot be written.
        with contextlib.suppress(OSError):
            write_json_atomically(
                path=fragments / failure_name(job=job),
                payload={
                    "plan_sha256": plan.digest,
                    "job": job,
                    "codes": list(codes),
                    "error_type": type(error).__name__,
                    "message": str(error),
                },
            )
        raise
    (fragments / failure_name(job=job)).unlink(missing_ok=True)
    return path


def collect_component_jobs(
    *,
    model: Model,
    params: UserParams,
    directory: Path,
    log_level: LogLevel,
    max_compilation_workers: int | None = None,
) -> CollectedComponentJobs:
    """Verify every job's fragment and return the complete result.

    Each fragment must belong to this plan, reproduce its identity, cover
    exactly its job's codes and pass every checksum; every job must have
    published exactly one fragment and no failure record; every fragment must
    come from one kind of execution. Only then are the values handed to the
    block-major retention a single-process solve builds, and the simulated rows
    restored to the population's order.

    Args:
        model: The block-major model the plan was made for.
        params: The parameters the plan was made with.
        directory: The plan directory.
        log_level: Console verbosity. Must match the workers' log level and
            recorded execution configuration. Numerical checks remain enabled.
        max_compilation_workers: Maximum threads for parallel XLA compilation.

    Returns:
        The plan, the complete solution and, when the plan simulates, the
        complete simulation.

    Raises:
        ExecutionPlanningError: The model or parameters do not reproduce the
            plan's identity, or a job is missing, failed, duplicated, stale or
            ran on another kind of execution. Every such job is named.
        SolutionIntegrityError: A fragment is unreadable, partial or fails a
            checksum.

    """
    _fail_if_not_block_major(model=model)
    model._sealed_bindings.fail_if_moved()  # noqa: SLF001
    plan = load_component_job_plan(directory=directory)
    flat_params = model._process_params(params=params)  # noqa: SLF001
    _fail_if_identity_differs(
        model=model,
        plan=plan,
        identity=_identity(model=model, flat_params=flat_params),
        source="the collector",
    )
    fragments = _complete_fragments(
        plan=plan, execution=_execution_record(model=model, log_level=log_level)
    )
    log = get_logger(log_level=log_level)
    validate_transitions(
        regimes=model._regimes,  # noqa: SLF001
        flat_params=flat_params,
        ages=model._time,  # noqa: SLF001
        logger=log,
        process_grid_resolver=None,
        memory=model._transition_memory(flat_params=flat_params),  # noqa: SLF001
        producers=model._simulate_entry_operations,  # noqa: SLF001
    )
    preparation, _ = model._prepare_solution(  # noqa: SLF001
        flat_params=flat_params,
        log=log,
        retention=ResultRetention.VALUES_AND_REPLAY,
        process_grid_resolver=None,
        call_id=None,
        validation_materializer=None,
    )
    schedule, _ = model._component_schedule(  # noqa: SLF001
        preparation=preparation,
        codes=None,
        flat_params=flat_params,
        log=log,
        max_compilation_workers=max_compilation_workers,
        process_grid_resolver=None,
        call_id=None,
        validation_materializer=None,
    )
    # DeclaredAuthority.values is a coordinate mapping, not a pandas object.
    value_dtypes = frozendict(
        {
            coordinate: descriptor.dtype
            for coordinate, descriptor in preparation.declared_authority.values.items()  # noqa: PD011
        }
    )
    retained = _retain_fragments(
        retained=schedule.retention(progress=ComponentProgress()),
        fragments=fragments,
        plan=plan,
        value_dtypes=value_dtypes,
    )
    solution, _ = model._finish_solution(  # noqa: SLF001
        preparation=preparation,
        internal_result=_VALUES_RETAINED_ON_THE_HOST,
        flat_params=flat_params,
        log=log,
        call_id=None,
        component_values=schedule.finish(
            progress=ComponentProgress(retained=retained.retained_codes)
        ),
        validation_materializer=None,
    )
    simulation = (
        _collected_simulation(
            model=model,
            flat_params=flat_params,
            plan=plan,
            fragments=fragments,
            solution=solution,
            value_dtypes=value_dtypes,
        )
        if plan.simulates
        else None
    )
    return CollectedComponentJobs(plan=plan, solution=solution, simulation=simulation)


def _fail_if_not_block_major(*, model: Model) -> None:
    """Refuse a model whose solve is not the block-major schedule."""
    if not model.durable_identity:
        raise ExecutionPlanningError(
            "Component jobs cannot use an ephemeral model; durable_identity=True "
            "is required."
        )
    if not model._solves_block_major:  # noqa: SLF001
        msg = (
            "Component jobs run the block-major engine, but the model's "
            "invariant_block_schedule is "
            f"{model._execution.invariant_block_schedule!r}. "  # noqa: SLF001
            f"{_SCHEDULE_REMEDY} BLOCK_MAJOR is required."
        )
        raise ExecutionPlanningError(msg)
    if model._execution.value_storage_kind != "device":  # noqa: SLF001
        msg = (
            "Component jobs write each code's values to job files of their own; "
            "ExecutionConfig.value_storage="
            f"{model._execution.value_storage!r} would not apply. Use "  # noqa: SLF001
            "value_storage='device'."
        )
        raise ExecutionPlanningError(msg)


def _split_codes(
    *,
    codes: tuple[int, ...],
    n_jobs: int | None,
    assignment: tuple[tuple[int, ...], ...] | None,
) -> tuple[tuple[int, ...], ...]:
    """Return the codes of each job, each job in grid order.

    Raises:
        ExecutionPlanningError: Neither or both of `n_jobs` and `assignment`
            are given, `n_jobs` is out of range, or the assignment names an
            unknown code, repeats or misses one, or holds an empty job.

    """
    if (n_jobs is None) == (assignment is None):
        msg = (
            "Give the jobs as n_jobs or assignment, not both and not neither: "
            f"n_jobs={n_jobs!r}, assignment={assignment!r}."
        )
        raise ExecutionPlanningError(msg)
    if assignment is None:
        if type(n_jobs) is not int or not 1 <= n_jobs <= len(codes):
            msg = (
                f"n_jobs={n_jobs} must be at least one and at most {len(codes)}, "
                "the number of codes, so that every job holds a code."
            )
            raise ExecutionPlanningError(msg)
        return tuple(
            tuple(int(code) for code in part)
            for part in np.array_split(np.asarray(codes), n_jobs)
        )
    jobs = assignment
    if any(type(code) is not int for job in jobs for code in job):
        msg = "Every assignment code must be an exact original integer code."
        raise ExecutionPlanningError(msg)
    failures = []
    unknown = sorted({*job for job in jobs} - set(codes))
    if unknown:
        failures.append(f"codes {unknown!r} are not codes of the state {codes!r}")
    assigned = [*job for job in jobs]
    repeated = sorted({code for code in assigned if assigned.count(code) > 1})
    if repeated:
        failures.append(f"codes {repeated!r} are assigned twice")
    missing = sorted(set(codes) - set(assigned))
    if missing:
        failures.append(f"codes {missing!r} are missing from every job")
    empty = [index for index, job in enumerate(jobs) if not job]
    if empty:
        failures.append(f"jobs {empty!r} are empty")
    if failures:
        msg = (
            "The assignment must give every code to exactly one nonempty job: "
            + "; ".join(failures)
            + "."
        )
        raise ExecutionPlanningError(msg)
    return tuple(tuple(code for code in codes if code in job) for job in jobs)


def _identity(
    *, model: Model, flat_params: FlatParams
) -> frozendict[str, FrozenJSONValue]:
    """Return what every job and the collector must reproduce exactly."""
    execution = model._execution  # noqa: SLF001
    return freeze_json(
        {
            "model_fingerprint": model._model_fingerprint(flat_params=flat_params),  # noqa: SLF001
            "params_fingerprint": model._params_fingerprint(flat_params=flat_params),  # noqa: SLF001
            "flat_params_sha256": fingerprint_flat_params(flat_params),
            "program_fingerprint": model._program_fingerprint(flat_params=flat_params),  # noqa: SLF001
            "precision": "float64" if jax.config.read("jax_enable_x64") else "float32",
            "pylcm_version": _version.__version__,
            "pylcm_source_sha256": _pylcm_source_sha256(),
            "solve_config": {
                "invariant_block_widths": dict(
                    sorted(execution.invariant_block_widths.items())
                ),
                "invariant_block_schedule": execution.invariant_block_schedule.value,
                "sharded_states": sorted(execution.sharded_states),
                "axis_widths": dict(sorted(execution.axis_widths.items())),
                "axis_widths_by_regime": {
                    regime: dict(sorted(widths.items()))
                    for regime, widths in sorted(
                        execution.axis_widths_by_regime.items()
                    )
                },
                "covered_axes": sorted(execution.covered_axes),
                "simulation_sharding": execution.simulation_sharding,
                "donate_buffers": execution.donate_buffers,
                "arithmetic": execution.arithmetic,
            },
        }
    )


@functools.cache
def _pylcm_source_sha256() -> str:
    """Digest every Python source of the imported `lcm` and `_lcm` packages."""
    digest = hashlib.sha256()
    for package in (lcm, _lcm):
        root = Path(package.__file__).parent
        for path in sorted(root.rglob("*.py")):
            for part in (
                f"{package.__name__}/{path.relative_to(root).as_posix()}".encode(),
                path.read_bytes(),
            ):
                digest.update(len(part).to_bytes(8, byteorder="big"))
                digest.update(part)
    return digest.hexdigest()


def _get_model_components(*, model: Model) -> tuple[StateName, tuple[int, ...]]:
    """Return the actual model's blocked state and codes in grid order."""
    (state_name,) = model._execution.invariant_block_widths  # noqa: SLF001
    codes = tuple(
        component.code
        for component in invariant_components(
            regimes=model._regimes,  # noqa: SLF001
            state_name=state_name,
        )
    )
    return state_name, codes


# Who brings a model to a component plan, as named in its error messages:
# `"job 3"` or `"the collector"`.
type PlanParticipant = str


def _fail_if_identity_differs(
    *,
    model: Model,
    plan: ComponentJobPlan,
    identity: frozendict[str, FrozenJSONValue],
    source: PlanParticipant,
) -> None:
    """Refuse a model, parameters or build that do not reproduce the plan's."""
    state_name, codes = _get_model_components(model=model)
    if plan.state_name != state_name or plan.codes != codes:
        msg = (
            f"The component plan in {plan.directory} names state {plan.state_name!r} "
            f"and codes {plan.codes!r}, not the actual model's blocked state "
            f"{state_name!r} and canonical codes {codes!r}."
        )
        raise ExecutionPlanningError(msg)
    differing = sorted(
        key
        for key in set(plan.identity) | set(identity)
        if canonical_json(plan.identity.get(key)) != canonical_json(identity.get(key))
    )
    if differing:
        msg = (
            f"The model and parameters of {source} do not reproduce the plan in "
            f"{plan.directory}: {differing!r} differ. Run every job and the "
            "collector with the model, parameters, precision and pylcm build the "
            "plan was made with, or make a new plan."
        )
        raise ExecutionPlanningError(msg)


def _fail_if_population_differs(
    *,
    plan: ComponentJobPlan,
    initial_conditions: UserInitialConditions | pd.DataFrame | None,
) -> None:
    """Refuse a population the plan does not simulate."""
    if not plan.simulates:
        if initial_conditions is not None:
            msg = (
                "The plan is solve-only, so its jobs simulate nothing; omit "
                "initial_conditions, or make a simulating plan."
            )
            raise ExecutionPlanningError(msg)
        return
    if initial_conditions is None:
        msg = (
            "The plan simulates; pass the initial_conditions it was made with "
            "to every job."
        )
        raise ExecutionPlanningError(msg)
    if (
        _initial_conditions_sha256(initial_conditions=initial_conditions)
        != plan.initial_conditions_sha256
    ):
        msg = (
            "The initial_conditions differ from the population the plan was "
            "made with; pass that population to every job, or make a new plan."
        )
        raise ExecutionPlanningError(msg)


def _n_agents(*, initial_conditions: UserInitialConditions | pd.DataFrame) -> int:
    """Return the number of agents of a population."""
    if isinstance(initial_conditions, pd.DataFrame):
        return len(initial_conditions)
    (count,) = {len(column) for column in initial_conditions.values()}
    return count


def _initial_conditions_sha256(
    *, initial_conditions: UserInitialConditions | pd.DataFrame
) -> str:
    """Digest a population: every column's name, dtype, shape and bytes."""
    columns: dict[str, np.ndarray]
    if isinstance(initial_conditions, pd.DataFrame):
        columns = {
            str(name): (
                np.asarray(column.to_numpy())
                if pd.api.types.is_numeric_dtype(column)
                else np.asarray(column.astype(str).to_numpy(), dtype=np.str_)
            )
            for name, column in initial_conditions.items()
        }
    else:
        columns = {
            str(name): np.asarray(jax.device_get(column))
            for name, column in initial_conditions.items()
        }
    digest = hashlib.sha256()
    for name in sorted(columns):
        array = np.ascontiguousarray(columns[name])
        for part in (
            name.encode(),
            array.dtype.str.encode(),
            canonical_json(list(array.shape)),
            array.tobytes(),
        ):
            digest.update(len(part).to_bytes(8, byteorder="big"))
            digest.update(part)
    return digest.hexdigest()


def _planned_rows(
    *,
    model: Model,
    jobs: tuple[tuple[int, ...], ...],
    codes: tuple[int, ...],
    initial_conditions: InitialConditions,
    n_agents: int,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Bind each job to the canonical population's rows; count each code's rows.

    Returns:
        The digest of each job's original rows, and the number of agents
        holding each code, in grid order.

    """
    route = model._regimes[model._regime_names_by_id[0]].simulation.programs.grouping  # noqa: SLF001
    if route is None:
        msg = "Simulating component jobs require the model's invariant agent grouping."
        raise ExecutionPlanningError(msg)
    if tuple(route.codes) != codes:
        msg = (
            f"The agent grouping orders the codes {tuple(route.codes)!r}, not "
            f"the grid order {codes!r}."
        )
        raise ExecutionPlanningError(msg)
    population_codes = (
        np.asarray(jax.device_get(initial_conditions[route.state_name]))
        if route.state_name in initial_conditions
        else None
    )
    keys = group_codes(route=route, codes=population_codes, n_real=n_agents)
    digests = tuple(
        _job_row_checksum(
            job=job,
            codes=job_codes,
            rows=np.flatnonzero(np.isin(keys, job_codes)).astype(np.int64),
        )
        for job, job_codes in enumerate(jobs)
    )
    counts = group_sizes(route=route, codes=population_codes, n_real=n_agents)
    return digests, counts


def _job_row_checksum(*, job: int, codes: tuple[int, ...], rows: np.ndarray) -> str:
    """Checksum the ordered original rows owned by one planned job."""
    return array_checksum(
        identity=frozendict({"kind": "component-job-rows", "job": job, "codes": codes}),
        array=rows,
    )


def _execution_record(
    *, model: Model, log_level: LogLevel
) -> frozendict[str, FrozenJSONValue]:
    """Record the actual compiler, execution mode, native build and device budget."""
    execution = model._execution  # noqa: SLF001
    devices = [device for device in jax.devices() if device.id in execution.device_ids]
    native_manifest = _installed_native_directory() / "native-manifest.json"
    return freeze_json(
        {
            "backend": jax.default_backend(),
            "device_kinds": sorted({device.device_kind for device in devices}),
            "n_devices": len(execution.device_ids),
            "device_memory_bytes": execution.device_memory_bytes,
            "jax_version": jax.__version__,
            "jaxlib_version": jaxlib.__version__,
            "xla_flags": os.environ.get("XLA_FLAGS", ""),
            "log_level": log_level,
            "enable_jit": model.enable_jit,
            "jax_disable_jit": bool(jax.config.jax_disable_jit),
            "jax_default_prng_impl": jax.config.jax_default_prng_impl,
            "jax_random_seed_offset": jax.config.jax_random_seed_offset,
            "jax_threefry_partitionable": jax.config.jax_threefry_partitionable,
            "action_partitions": dict(sorted(execution.action_partitions.items())),
            "native_build_fingerprint": (
                json.loads(native_manifest.read_bytes())["fingerprint"]
                if native_manifest.is_file()
                else None
            ),
        }
    )


def _solve_job(
    *,
    model: Model,
    flat_params: FlatParams,
    codes: tuple[int, ...],
    log_level: LogLevel,
    max_compilation_workers: int | None,
) -> RetainedComponentValues:
    """Solve the job's codes, each through every period, and retain them."""
    log = get_logger(log_level=log_level)
    validate_transitions(
        regimes=model._regimes,  # noqa: SLF001
        flat_params=flat_params,
        ages=model._time,  # noqa: SLF001
        logger=log,
        process_grid_resolver=None,
        memory=model._transition_memory(flat_params=flat_params),  # noqa: SLF001
        producers=model._simulate_entry_operations,  # noqa: SLF001
    )
    preparation, _ = model._prepare_solution(  # noqa: SLF001
        flat_params=flat_params,
        log=log,
        retention=ResultRetention.VALUES_AND_REPLAY,
        process_grid_resolver=None,
        call_id=None,
        validation_materializer=None,
    )
    schedule, _ = model._component_schedule(  # noqa: SLF001
        preparation=preparation,
        codes=codes,
        flat_params=flat_params,
        log=log,
        max_compilation_workers=max_compilation_workers,
        process_grid_resolver=None,
        call_id=None,
        validation_materializer=None,
    )
    progress = ComponentProgress()
    for component in schedule.components:
        blocks, progress = schedule.solve_component(
            code=component.code, progress=progress
        )
        progress = schedule.retain_component(
            code=component.code, blocks=blocks, progress=progress
        )
    schedule.flush_feasibility_warnings(progress=progress)
    return schedule.retention(progress=progress)


def _simulate_job(
    *,
    model: Model,
    params: UserParams,
    plan: ComponentJobPlan,
    codes: tuple[int, ...],
    initial_conditions: UserInitialConditions | pd.DataFrame | None,
    log_level: LogLevel,
    max_compilation_workers: int | None,
) -> tuple[RetainedComponentValues, FragmentPanel]:
    """Solve the job's codes while simulating their agents; return both."""
    result, retained = model._simulate_codes(  # noqa: SLF001
        params=params,
        initial_conditions=cast("UserInitialConditions", initial_conditions),
        solution=None,
        seed=plan.seed,
        log_level=log_level,
        max_compilation_workers=max_compilation_workers,
        component_codes=codes,
    )
    if retained is None:
        msg = "A selected simulation returned no retention of its codes."
        raise ExecutionPlanningError(msg)
    rows = result._agent_rows  # noqa: SLF001
    if rows is None:
        msg = "A selected simulation did not report the rows it simulated."
        raise ExecutionPlanningError(msg)
    raw_results = result.raw_results
    regimes = tuple(
        (regime, tuple(sorted(int(period) for period in raw_results[regime])))
        for regime in model._regime_names_by_id  # noqa: SLF001 - component publication uses the model layout
        if regime in raw_results
    )
    if len(regimes) != len(raw_results):
        raise SolutionIntegrityError("A component job returned an unknown regime.")
    entries = tuple(
        pair
        for regime, periods in regimes
        for period in periods
        for pair in _data_leaves(
            regime=regime, period=period, data=raw_results[regime][period]
        )
    )
    devices = _selected_devices(model=model)
    host_leaves = jax.device_get(tuple(leaf for _, leaf in entries))
    return retained, FragmentPanel(
        n_agents=cast("int", plan.n_agents),
        agent_batch_size=int(cast("int", result._agent_batch_size)),  # noqa: SLF001
        rows=frozen_host_array(np.array(rows, dtype=np.int64)),
        regimes=regimes,
        leaves=frozendict(
            {
                address: read_only_host_array(value=leaf)
                for (address, _), leaf in zip(entries, host_leaves, strict=True)
            }
        ),
        layouts=frozendict(
            {
                address: _leaf_layout(leaf=leaf, devices=devices)
                for address, leaf in entries
            }
        ),
    )


def _data_leaves(
    *, regime: RegimeName, period: int, data: PeriodRegimeSimulationData
) -> tuple[tuple[LeafAddress, ValueND], ...]:
    """Return every leaf of one regime-period's raw result with its address."""
    leaves: list[tuple[LeafAddress, ValueND]] = []
    for field in fields(PeriodRegimeSimulationData):
        value = getattr(data, field.name)
        name = PERSISTED_FIELD_NAMES.get(field.name, field.name)
        if isinstance(value, Mapping):
            leaves.extend(
                ((regime, int(period), name, str(key)), value[key])
                for key in sorted(value)
            )
        else:
            leaves.append(((regime, int(period), name, None), value))
    return tuple(leaves)


def _complete_fragments(
    *, plan: ComponentJobPlan, execution: frozendict[str, FrozenJSONValue]
) -> tuple[Fragment, ...]:
    """Return one verified fragment per job, in job order.

    Raises:
        ExecutionPlanningError: A job failed, is duplicated, is stale, is
            missing, or the jobs ran on different kinds of execution.
        SolutionIntegrityError: A fragment fails verification.

    """
    directory = plan.directory / FRAGMENT_DIRECTORY
    names = (
        sorted(path.name for path in directory.iterdir()) if directory.is_dir() else []
    )
    failed = sorted(
        job for name in names if (job := failure_job(name=name)) is not None
    )
    read = [
        (fragment_job(name=name), read_fragment(path=directory / name))
        for name in names
        if fragment_job(name=name) is not None
    ]
    problems: dict[str, list[str]] = {
        "failed": [],
        "duplicated": [],
        "stale": [],
        "missing": [],
    }
    by_job: dict[int, Fragment] = {}
    for filed_job, fragment in read:
        name = fragment.path.name
        if fragment.plan_sha256 != plan.digest or fragment.plan_id != plan.plan_id:
            problems["stale"].append(
                f"{name} belongs to another plan (job {filed_job})"
            )
            continue
        if canonical_json(dict(fragment.identity)) != canonical_json(
            dict(plan.identity)
        ):
            problems["stale"].append(
                f"{name} reproduces another identity (job {filed_job})"
            )
            continue
        if (
            not 0 <= fragment.job < len(plan.jobs)
            or fragment.codes != plan.jobs[fragment.job]
        ):
            problems["stale"].append(
                f"{name} covers codes {fragment.codes!r}, which are not those of "
                f"job {fragment.job}"
            )
            continue
        if fragment.job != filed_job or fragment.job in by_job:
            problems["duplicated"].append(
                f"{name} holds job {fragment.job}, whose codes "
                f"{fragment.codes!r} another fragment covers or should cover"
            )
            continue
        by_job[fragment.job] = fragment
    for job in failed:
        if job in by_job:
            problems["duplicated"].append(
                f"job {job} published a fragment and also recorded a failure; "
                f"rerun job {job} to replace both"
            )
            del by_job[job]
        else:
            problems["failed"].append(
                f"job {job} recorded a failure in {failure_name(job=job)}"
            )
    problems["missing"].extend(
        f"job {job} (codes {codes!r}) published no fragment"
        for job, codes in enumerate(plan.jobs)
        if job not in by_job and job not in failed
    )
    reported = [
        f"{kind}: " + "; ".join(problems[kind])
        for kind in ("failed", "duplicated", "stale", "missing")
        if problems[kind]
    ]
    if reported:
        msg = (
            f"The component jobs in {plan.directory} are incomplete, so no result "
            "is collected. "
            + ". ".join(reported)
            + ". Rerun the named jobs; a rerun replaces its fragment and failure "
            "record."
        )
        raise ExecutionPlanningError(msg)
    fragments = tuple(by_job[job] for job in range(len(plan.jobs)))
    _fail_if_execution_differs(fragments=fragments, execution=execution)
    return fragments


def _fail_if_execution_differs(
    *, fragments: tuple[Fragment, ...], execution: frozendict[str, FrozenJSONValue]
) -> None:
    """Require all workers to reproduce the collector's admitted execution."""
    executions = {
        canonical_json(dict(fragment.execution)): fragment.job for fragment in fragments
    }
    if len(executions) > 1:
        msg = (
            "The jobs ran on different kinds of execution, whose values need not "
            "agree bit for bit: "
            + "; ".join(
                f"job {fragment.job}: {thaw_json(fragment.execution)!r}"
                for fragment in fragments
            )
            + ". Rerun the jobs on one kind of node."
        )
        raise ExecutionPlanningError(msg)
    if next(iter(executions)) != canonical_json(dict(execution)):
        msg = (
            "The jobs' execution does not reproduce the collector's compiler, "
            "logging, execution mode, native build or device configuration. "
            "Run every job and the collector with the same admitted execution."
        )
        raise ExecutionPlanningError(msg)


def _retain_fragments(
    *,
    retained: RetainedComponentValues,
    fragments: tuple[Fragment, ...],
    plan: ComponentJobPlan,
    value_dtypes: frozendict[Coordinate, str],
) -> RetainedComponentValues:
    """Return `retained` with every code's verified blocks added, in grid order.

    Raises:
        SolutionIntegrityError: A block's dtype is not the model's value dtype.

    """
    # Fragment.values maps original codes to arrays, rather than pandas columns.
    blocks_by_code = {
        code: (fragment.coordinates, fragment.values[code])  # noqa: PD011
        for fragment in fragments
        for code in fragment.codes
    }
    for code in plan.codes:
        coordinates, blocks = blocks_by_code[code]
        mismatched = [
            coordinate
            for coordinate in coordinates
            if str(blocks[coordinate].dtype) != value_dtypes[coordinate]
        ]
        if mismatched:
            msg = (
                f"Code {code} holds values at {mismatched!r} whose dtype is not "
                "the model's value dtype at this precision."
            )
            raise SolutionIntegrityError(msg)
        retained = retained.retain_host(
            code=code, blocks=blocks, coordinates=coordinates
        )
    return retained


def _planned_population(
    *, plan: ComponentJobPlan
) -> tuple[int, tuple[str, ...], tuple[int, ...]]:
    """Return a simulating plan's agent count, job row digests and code counts.

    Raises:
        SolutionIntegrityError: The plan does not simulate.

    """
    if (
        plan.n_agents is None
        or plan.job_rows_sha256 is None
        or plan.code_counts is None
    ):
        msg = f"The component plan in {plan.directory} does not simulate."
        raise SolutionIntegrityError(msg)
    return plan.n_agents, plan.job_rows_sha256, plan.code_counts


def _collected_simulation(
    *,
    model: Model,
    flat_params: FlatParams,
    plan: ComponentJobPlan,
    fragments: tuple[Fragment, ...],
    solution: SolutionResult,
    value_dtypes: frozendict[Coordinate, str],
) -> SimulationResult:
    """Restore every job's rows to one panel of the whole population.

    Raises:
        SolutionIntegrityError: A fragment holds no panel, the rows do not
            cover the population exactly once, or the jobs' panels disagree in
            structure or chunk width.

    """
    panels = tuple(
        fragment.panel for fragment in fragments if fragment.panel is not None
    )
    if len(panels) != len(fragments):
        msg = "Every fragment of a simulating plan holds a panel; one does not."
        raise SolutionIntegrityError(msg)
    n_agents, job_rows_sha256, counts = _planned_population(plan=plan)
    for fragment, panel in zip(fragments, panels, strict=True):
        if (
            _job_row_checksum(job=fragment.job, codes=fragment.codes, rows=panel.rows)
            != job_rows_sha256[fragment.job]
        ):
            msg = f"Job {fragment.job} holds rows other than its planned original rows."
            raise SolutionIntegrityError(msg)
        planned = sum(counts[plan.codes.index(code)] for code in fragment.codes)
        if len(panel.rows) != planned:
            msg = (
                f"Job {fragment.job} holds {len(panel.rows)} rows, not the "
                f"{planned} agents the plan counts for codes {fragment.codes!r}."
            )
            raise SolutionIntegrityError(msg)
    rows = np.concatenate([panel.rows for panel in panels])
    covered = np.zeros(n_agents, dtype=np.int64)
    np.add.at(covered, rows[(rows >= 0) & (rows < n_agents)], 1)
    widths = {panel.agent_batch_size for panel in panels}
    if (
        {panel.n_agents for panel in panels} != {n_agents}
        or len(widths) != 1
        or len(rows) != n_agents
        or not np.all(covered == 1)
    ):
        msg = (
            "The jobs' panels do not hold every agent of the population exactly "
            "once on one chunk width."
        )
        raise SolutionIntegrityError(msg)
    populated = tuple(panel for panel in panels if len(panel.rows))
    _validate_raw_fields(model=model, panels=populated, value_dtypes=value_dtypes)
    structures = {
        (
            panel.regimes,
            frozenset(
                (address, leaf.dtype.str, leaf.shape[1:])
                for address, leaf in panel.leaves.items()
            ),
        )
        for panel in populated
    }
    if len(structures) != 1:
        msg = "The jobs' panels disagree in regimes, periods, leaves or dtypes."
        raise SolutionIntegrityError(msg)
    template = populated[0]
    (width,) = widths
    shardings = _reference_shardings(
        model=model,
        plan=plan,
        width=width,
        populated=populated,
    )
    fields_by_cell: dict[
        tuple[RegimeName, int], dict[str, dict[str | None, jax.Array]]
    ] = {}
    for address, leaf in template.leaves.items():
        regime, period, field_name, key = address
        full = np.empty((n_agents, *leaf.shape[1:]), dtype=leaf.dtype)
        for panel in populated:
            full[panel.rows] = panel.leaves[address]
        fields_by_cell.setdefault((regime, period), {}).setdefault(field_name, {})[
            key
        ] = jax.device_put(full, shardings[address])
    raw_results = frozendict(
        {
            regime: frozendict(
                {
                    period: _rebuild_data(
                        fields_by_name=frozendict(
                            {
                                name: frozendict(keyed)
                                for name, keyed in fields_by_cell.get(
                                    (regime, period), {}
                                ).items()
                            }
                        )
                    )
                    for period in periods
                }
            )
            for regime, periods in template.regimes
        }
    )
    regimes = model._regimes  # noqa: SLF001
    return SimulationResult(
        raw_results=raw_results,
        regimes=regimes,
        flat_params=flat_params,
        step_to_regime_to_V_arr=cast("ValueStore", solution.values),
        ages=model._time,  # noqa: SLF001
        simulation_output_dtypes=model.simulation_output_dtypes,
        agent_batch_size=widths.pop(),
        nested_policy_regimes=frozenset(
            regime_name
            for regime_name, regime in regimes.items()
            if regime.simulation.replay_route.consumer_route == "nnbegm_nested"
        ),
        randomness=frozendict(
            {
                "address_version": RANDOM_ADDRESS_VERSION,
                "prng_impl": "threefry2x32",
                "taste_prng_impl": "threefry2x32",
                "precision": cast("str", plan.identity["precision"]),
            }
        ),
        solution=solution,
    )


def _reference_shardings(
    *,
    model: Model,
    plan: ComponentJobPlan,
    width: int,
    populated: tuple[FragmentPanel, ...],
) -> frozendict[LeafAddress, jax.sharding.Sharding]:
    """Return, per raw leaf, where the single-process simulation leaves it.

    The single-process simulation cuts each code's agents into chunks of
    `width`. Several chunks are each moved to the host assembly device as they
    finish and assembled there; a single chunk stays on the layout it was
    computed on, which the one job holding every agent recorded.

    Raises:
        SolutionIntegrityError: A single chunk's recorded layout is missing, not
            on the selected devices, or does not fit its leaf.

    """
    _, _, counts = _planned_population(plan=plan)
    n_chunks = sum(-(-count // width) for count in counts)
    template = populated[0]
    if n_chunks > 1:
        host = chunk_host_device(
            agent_devices=simulation_agent_devices(
                regimes=model._regimes,  # noqa: SLF001
                device_ids=model._execution.device_ids,  # noqa: SLF001
            )
        )
        return frozendict(
            {
                address: jax.sharding.make_single_device_sharding(host)
                for address in template.leaves
            }
        )
    if len(populated) != 1:
        msg = (
            f"{len(populated)} jobs hold agents of a population the plan "
            "simulates in one chunk."
        )
        raise SolutionIntegrityError(msg)
    devices = _selected_devices(model=model)
    n_agents = cast("int", plan.n_agents)
    shardings: dict[LeafAddress, jax.sharding.Sharding] = {}
    for address, leaf in template.leaves.items():
        shape = (n_agents, *leaf.shape[1:])
        try:
            sharding = _sharding_from_layout(
                layout=template.layouts[address], devices=devices
            )
            sharding.shard_shape(shape)
        except (KeyError, TypeError, ValueError, IndexError) as error:
            msg = (
                f"Raw leaf {address!r} of shape {shape} has no usable recorded "
                f"layout {dict(template.layouts.get(address, {}))!r}: {error}"
            )
            raise SolutionIntegrityError(msg) from error
        shardings[address] = sharding
    return frozendict(shardings)


def _selected_devices(*, model: Model) -> tuple[jax.Device, ...]:
    """Return the model's selected devices, in the order positions refer to."""
    return placed_devices_for_ids(
        submesh_device_ids=(),
        visible_device_ids=model._execution.device_ids,  # noqa: SLF001
    )


def _leaf_layout(
    *, leaf: ValueND, devices: tuple[jax.Device, ...]
) -> frozendict[str, JSONValue]:
    """Describe one raw leaf's layout in positions of the selected devices.

    A layout on devices outside the selection or of an unsupported sharding is
    described as such; collection refuses it where it would be needed.
    """
    sharding = leaf.sharding
    position = {device: index for index, device in enumerate(devices)}
    if not sharding.device_set <= set(devices):
        return frozendict({"kind": "outside_selection"})
    if jax.sharding.is_single_device_sharding(sharding):
        (device,) = sharding.device_set
        return frozendict(
            {
                "kind": "single_device",
                "device": position[device],
                "memory_kind": sharding.memory_kind,
            }
        )
    if isinstance(sharding, jax.sharding.NamedSharding):
        mesh = sharding.mesh
        spec: list[JSONValue] = []
        for entry in sharding.spec:
            if entry is None or isinstance(entry, str):
                spec.append(entry)
            elif isinstance(entry, tuple) and all(
                isinstance(name, str) for name in entry
            ):
                spec.append(list(entry))
            else:
                return frozendict({"kind": "unsupported", "sharding": repr(sharding)})
        return frozendict(
            {
                "kind": "named",
                "mesh_shape": [int(size) for size in mesh.devices.shape],
                "mesh_devices": [position[device] for device in mesh.devices.flat],
                "axis_names": [str(name) for name in mesh.axis_names],
                "spec": spec,
                "memory_kind": sharding.memory_kind,
            }
        )
    return frozendict({"kind": "unsupported", "sharding": type(sharding).__name__})


def _sharding_from_layout(
    *, layout: frozendict[str, JSONValue], devices: tuple[jax.Device, ...]
) -> jax.sharding.Sharding:
    """Rebuild a recorded layout on the selected devices.

    Raises:
        ValueError: The layout is not one `_leaf_layout` describes on the
            selected devices.

    """
    memory_kind = layout.get("memory_kind")
    if memory_kind is not None and type(memory_kind) is not str:
        msg = f"Memory kind {memory_kind!r} is not a string."
        raise ValueError(msg)
    if layout.get("kind") == "single_device":
        return jax.sharding.make_single_device_sharding(
            devices[_device_position(value=layout["device"], devices=devices)],
            memory_kind=memory_kind,
        )
    if layout.get("kind") == "named":
        mesh_devices = [
            devices[_device_position(value=value, devices=devices)]
            for value in _require_exact_list(
                value=layout["mesh_devices"], label="mesh devices"
            )
        ]
        mesh_shape = tuple(
            _require_positive_exact_int(value=size, label="mesh shape")
            for size in _require_exact_list(
                value=layout["mesh_shape"], label="mesh shape"
            )
        )
        mesh = jax.sharding.Mesh(
            np.asarray(mesh_devices, dtype=object).reshape(mesh_shape),
            axis_names=tuple(
                str(name)
                for name in _require_exact_list(
                    value=layout["axis_names"], label="mesh axis names"
                )
            ),
        )
        spec = jax.sharding.PartitionSpec(
            *(
                tuple(entry) if type(entry) is list else entry
                for entry in _require_exact_list(
                    value=layout["spec"], label="partition spec"
                )
            )
        )
        return jax.sharding.NamedSharding(mesh, spec, memory_kind=memory_kind)
    msg = f"Layout {dict(layout)!r} cannot be placed on the selected devices."
    raise ValueError(msg)


def _device_position(*, value: JSONValue, devices: tuple[jax.Device, ...]) -> int:
    """Return a recorded device position after checking it names a selected device."""
    position = _require_nonnegative_exact_int(value=value, label="device position")
    if position >= len(devices):
        msg = f"Device position {position} is not one of {len(devices)} devices."
        raise ValueError(msg)
    return position


def _validate_raw_fields(
    *,
    model: Model,
    panels: tuple[FragmentPanel, ...],
    value_dtypes: frozendict[Coordinate, str],
) -> None:
    """Require model-owned raw cells, names and fixed-field representations."""
    regimes = model._regimes  # noqa: SLF001
    forward = forward_regimes_by_period(regimes=regimes, n_steps=model.n_steps)
    expected_regimes = tuple(
        (
            name,
            tuple(
                step
                for step, active in enumerate(forward)
                if any(key == name for key, _ in active)
            ),
        )
        for name in model._regime_names_by_id  # noqa: SLF001 - component publication uses the model layout
    )
    expected: set[LeafAddress] = set()
    for step, active in enumerate(forward):
        for name, regime in active:
            expected.update(
                (name, step, field_name, None)
                for field_name in (
                    "V_arr",
                    "in_regime",
                    PERSISTED_FIELD_NAMES["own_member"],
                    "nested_policy_fallback",
                )
            )
            expected.update(
                (name, step, "states", state) for state in regime.simulation.state_names
            )
            expected.update(
                (name, step, "actions", action)
                for action in regime.simulation.action_names
            )
    for panel in panels:
        if panel.regimes != expected_regimes or set(panel.leaves) != expected:
            msg = (
                "A fragment's raw regimes, periods or fields do not match the "
                "model's forward simulation outputs."
            )
            raise SolutionIntegrityError(msg)
        for (name, step, field_name, _), leaf in panel.leaves.items():
            regime = regimes[name]
            trailing = (len(regime.members),) if field_name == "V_arr" else ()
            dtype = (
                np.dtype(value_dtypes[(step, name)])
                if field_name == "V_arr"
                else np.dtype(np.int32)
                if field_name == PERSISTED_FIELD_NAMES["own_member"]
                else np.dtype(np.bool_)
                if field_name in {"in_regime", "nested_policy_fallback"}
                else None
            )
            if leaf.shape != (len(panel.rows), *trailing) or (
                dtype is not None and leaf.dtype != dtype
            ):
                msg = (
                    f"Raw field {(name, step, field_name)!r} has shape "
                    f"{leaf.shape!r} and dtype {leaf.dtype!s}, incompatible with "
                    "the model's agent and member axes or field dtype."
                )
                raise SolutionIntegrityError(msg)


def _rebuild_data(
    *, fields_by_name: frozendict[str, frozendict[str | None, jax.Array]]
) -> PeriodRegimeSimulationData:
    """Rebuild one regime-period's raw result from its collected leaves.

    An array field has its leaf under the key `None`; a mapping field has one
    leaf per entry, in the entries' order, and none when it is empty.
    """
    values: dict[str, ValueND | frozendict[str, ValueND]] = {}
    for field in fields(PeriodRegimeSimulationData):
        keyed = fields_by_name.get(
            PERSISTED_FIELD_NAMES.get(field.name, field.name), {}
        )
        values[field.name] = (
            keyed[None]
            if None in keyed
            else frozendict(
                {key: leaf for key, leaf in keyed.items() if key is not None}
            )
        )
    return PeriodRegimeSimulationData(**values)  # ty: ignore[invalid-argument-type]
