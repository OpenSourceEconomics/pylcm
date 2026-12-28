"""Re-run a single captured regime-period without solving the ones above it.

`_lcm.solution.period_capture` writes the inputs; this module runs them back
through the same funnel the solve loop uses, so a replay repeats every step the
original call took rather than approximating it.

The split is what keeps the import graph acyclic: the capture side is imported
by the backward-induction loop, and the replay side imports that loop.

Two entry points differ in how faithfully they reproduce the captured run, and
each says so in the scope it reports. `replay_period` restores the capture's
logical pytrees and lets the backend place them, so it reports `logical`.
`replay_period_on_recorded_layout` puts every array back on the sharding the
capture recorded, checks the compiled placements and transfer plan against it,
and reports `layout`.
"""

import dataclasses
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast

import cloudpickle
import jax
import numpy as np

from _lcm.engine import Regime, StateActionSpace, _RegimeSharding
from _lcm.execution.abstract_program_inputs import (
    abstract_program_inputs,
    planned_for_moving_reads,
)
from _lcm.execution.core_program import (
    CoreExecutionDisposition,
    MaterializedCoreProgram,
    SolveBuildContext,
    _value_read_argument_leaf,
    core_program_graph,
    core_program_order,
    materialize_core_program,
    select_programs,
)
from _lcm.execution.internal_outputs import (
    ResolvedProducer,
    assert_width_invariant_internal_outputs,
    consumed_producer_names,
    internal_input_templates,
    resolve_producer,
    topological_program_order,
)
from _lcm.execution.output_layout import PlannedCore, resolve_output_layout
from _lcm.execution.value_transfer import (
    ResolvedValueTransfer,
    ValueTransferKind,
    resolve_value_transfer,
)
from _lcm.solution.backward_induction import (
    _assert_lowered_output_roles,
    _attach_resolved_output_layout,
    _edge_kwargs,
    _resolve_program_for_execution,
    _resolve_value_input_transfer_plan,
    _run_period_kernel,
)
from _lcm.solution.period_capture import (
    _PAYLOAD_NAME,
    CAPTURE_FORMAT_VERSION,
    CAPTURE_FORMAT_VERSION_NAME,
    LAYOUTS_KEY,
    CoreLayoutDescriptor,
    LeafLayoutDescriptor,
    PeriodCompileInputs,
    PeriodKernelKwargs,
    PeriodLayouts,
    ShardingDescriptor,
    _describe_transfer,
    describe_core,
    describe_sharding,
    rebuild_sharding,
)
from _lcm.time import TimeAxis, age_at
from _lcm.typing import RegimeName, ValueND
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import ExecutionPlanningError
from lcm.solver_api import ArtifactKey, KernelOutput
from lcm.typing import ContinuousState, DiscreteState

# How faithfully a replay reproduced the captured run:
# - `logical` — leaves agree in tree, shape and dtype; placement is the
#   backend's default, whatever the solve used.
# - `layout` — every input leaf was restored on its recorded sharding and every
#   compiled input, output and transfer placement matched the recorded one.
# - `resource` — additionally reinstates residency context and donation
#   ownership, and is admitted under them. No entry point in this module
#   produces it; the label exists so a layout-faithful replay is not read as one.
type PeriodReplayScope = Literal["logical", "layout", "resource"]

# One leaf of flattened period kernel kwargs: an array, or one of the values the
# kwargs carry that are not pytrees themselves.
type _KernelKwargsLeaf = (
    ValueND
    | jax.ShapeDtypeStruct
    | StateActionSpace
    | TimeAxis
    | logging.Logger
    | frozenset[ArtifactKey]
    | str
    | int
    | bool
)


# Width per execution axis of every core.
type CoreTileWidths = frozendict[str, frozendict[str, int]]

type _Unpickled = object  # noqa: PAN001 - an unpickled capture entry holds any object until the reader narrows it


@dataclasses.dataclass(frozen=True, kw_only=True)
class PeriodCapturePayload:
    """What a period capture records, as replay reads it back."""

    regime: Regime
    """The captured regime."""

    period: int
    """Index of the captured period in the model horizon."""

    kernel_kwargs: PeriodKernelKwargs
    """The arguments the period adapter was called with.

    Every regime's next-period value is present: one the capture did not hold
    is its template.
    """

    core_tile_widths: frozendict[str, frozendict[str, int]]
    """Width per execution axis of every core, keyed by core name."""

    layouts: PeriodLayouts | None = None
    """The device layout the period ran on, when the capture recorded one."""


@dataclasses.dataclass(frozen=True)
class PeriodReplay:
    """One regime-period re-run from a capture."""

    regime_name: RegimeName
    """Name of the regime the captured kernel belongs to."""

    period: int
    """Index of the captured period in the model horizon."""

    age: float | None
    """Age at capture, or `None` for a period model."""

    output: KernelOutput
    """What the kernel returned: the value array and its artifact channels."""

    scope: PeriodReplayScope = "logical"
    """How faithfully this replay reproduced the captured run."""


def replay_period(*, directory: Path) -> PeriodReplay:
    """Re-run the regime-period captured in `directory`.

    The cores are lowered and compiled for this one period only, so the call
    costs one kernel rather than a backward induction. The returned `V_arr` is
    what a solve on the backend's default placement produces for that
    regime-period. A solve that spread the regime over several devices compiled
    different per-device programs, which may round differently in the last
    place; `replay_period_on_recorded_layout` repeats that placement.

    Args:
        directory: A capture directory written during a solve.

    Returns:
        The captured identity and the kernel's result.

    """
    payload = _load_capture_payload(directory=directory)

    regime = payload.regime
    period = payload.period
    kernel_kwargs = payload.kernel_kwargs
    core_tile_widths = payload.core_tile_widths

    output = run_recorded_period(
        regime=regime,
        compiled_cores=_compile_cores_for_one_period(
            regime=regime,
            period=period,
            kernel_kwargs=kernel_kwargs,
            core_tile_widths=core_tile_widths,
        ),
        kernel_kwargs=kernel_kwargs,
    )
    return PeriodReplay(
        regime_name=kernel_kwargs.regime_name,
        period=period,
        age=age_at(ages=kernel_kwargs.ages, step=period),
        output=output,
        scope="logical",
    )


def run_recorded_period(
    *,
    regime: Regime,
    compiled_cores: frozendict[str, PlannedCore],
    kernel_kwargs: PeriodKernelKwargs,
) -> KernelOutput:
    """Dispatch one recorded regime-period through the solve's own funnel."""
    return _run_period_kernel(
        regime=regime,
        regime_name=kernel_kwargs.regime_name,
        period=kernel_kwargs.period,
        compiled_cores=compiled_cores,
        capture_target=None,
        state_action_space=kernel_kwargs.state_action_space,
        flat_params=kernel_kwargs.flat_params,
        ages=kernel_kwargs.ages,
        next_regime_to_V_arr=kernel_kwargs.next_regime_to_V_arr,
        next_regime_to_continuation=kernel_kwargs.next_regime_to_continuation,
        logger=kernel_kwargs.logger,
        next_edge_to_V_arr=kernel_kwargs.next_edge_to_V_arr,
        period_solution=kernel_kwargs.period_solution,
        retain_replay=kernel_kwargs.retain_replay,
        selected_artifact_keys=kernel_kwargs.selected_artifact_keys,
    )


def _load_capture_payload(*, directory: Path) -> PeriodCapturePayload:
    """Load one period's captured regime, inputs, widths and layout block.

    Raises:
        ValueError: If the capture was written in another format.
    """
    version_path = directory / CAPTURE_FORMAT_VERSION_NAME
    version = (
        version_path.read_text(encoding="utf-8") if version_path.is_file() else None
    )
    if version != str(CAPTURE_FORMAT_VERSION):
        msg = (
            f"The period capture in {directory} was written in another format "
            f"({version!r}; this version reads {CAPTURE_FORMAT_VERSION}). Capture "
            "the period again."
        )
        raise ValueError(msg)
    with (directory / _PAYLOAD_NAME).open("rb") as stream:
        payload = cloudpickle.load(stream)
    if not isinstance(payload, dict):
        msg = "A period capture payload must be a dictionary."
        raise TypeError(msg)
    _fail_if_capture_entries_are_malformed(payload)
    raw = payload["kernel_kwargs"]
    held = raw["next_regime_to_V_arr"]
    core_tile_widths = _normalize_core_tile_widths(raw=payload["core_tile_widths"])
    if "next_value_templates" in payload:
        # The capture held only the values the solve had computed. Every other
        # regime keeps its place as a template on the default device, where
        # every unpickled array lands; no program reads it, and nothing is
        # allocated for it.
        default = jax.sharding.make_single_device_sharding(jax.devices()[0])
        held = frozendict(
            {
                name: held[name]
                if name in held
                else jax.ShapeDtypeStruct(
                    template.shape, template.dtype, sharding=default
                )
                for name, template in payload["next_value_templates"].items()
            }
        )
    kernel_kwargs = PeriodKernelKwargs(
        **raw
        | {
            "next_regime_to_V_arr": held,
            "period_solution": frozendict(raw["period_solution"]),
        }
    )
    layouts = payload.get(LAYOUTS_KEY)
    if layouts is not None and not isinstance(layouts, PeriodLayouts):
        msg = f"A capture's {LAYOUTS_KEY!r} block must be a PeriodLayouts."
        raise TypeError(msg)
    return PeriodCapturePayload(
        regime=payload["regime"],
        period=payload["period"],
        kernel_kwargs=kernel_kwargs,
        core_tile_widths=core_tile_widths,
        layouts=layouts,
    )


def _fail_if_capture_entries_are_malformed(
    obj: dict[str, object],  # noqa: PAN001, IMM001 - pickle: an unpickled payload holds any object until narrowed
    /,
) -> None:
    """Refuse a capture lacking a required entry or holding one at the wrong type.

    The error names that entry.
    """
    for key in ("regime", "period", "kernel_kwargs", "core_tile_widths"):
        if key not in obj:
            msg = f"Period capture is missing required {key!r}."
            raise ValueError(msg)
    for key, valid in (
        ("regime", isinstance(obj["regime"], Regime)),
        ("period", isinstance(obj["period"], int)),
        ("kernel_kwargs", isinstance(obj["kernel_kwargs"], dict)),
        ("core_tile_widths", isinstance(obj["core_tile_widths"], Mapping)),
    ):
        if not valid:
            msg = (
                f"Period capture entry {key!r} has the wrong type "
                f"({type(obj[key]).__name__})."
            )
            raise TypeError(msg)


def _normalize_core_tile_widths(*, raw: _Unpickled) -> CoreTileWidths:
    """Validate and freeze the portable width map stored in a capture."""
    if not isinstance(raw, Mapping):
        msg = "Period capture 'core_tile_widths' must be a mapping."
        raise TypeError(msg)

    # Every failure is named: the type failures in one `TypeError`, raised first,
    # then the nonpositive widths in one `ValueError`.
    found = tuple(
        _core_tile_width_errors(core_name=core_name, raw_widths=raw[core_name])
        for core_name in in_message_order(frozenset(raw))
    )
    type_errors = tuple(error for errors, _ in found for error in errors)
    if type_errors:
        raise TypeError(format_messages(type_errors))
    value_errors = tuple(error for _, errors in found for error in errors)
    if value_errors:
        raise ValueError(format_messages(value_errors))
    return frozendict(
        {core_name: frozendict(raw_widths) for core_name, raw_widths in raw.items()}
    )


def _core_tile_width_errors(
    *, core_name: _Unpickled, raw_widths: _Unpickled
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Name what is malformed in one core's captured widths: type, value errors."""
    if not isinstance(core_name, str) or not core_name:
        return (
            f"Captured core names must be non-empty strings, not {core_name!r}.",
        ), ()
    if not isinstance(raw_widths, Mapping):
        return (
            (f"Captured tile widths for core {core_name!r} must be a mapping.",),
            (),
        )
    type_errors = []
    value_errors = []
    for axis_name in in_message_order(frozenset(raw_widths)):
        width = raw_widths[axis_name]
        if not isinstance(axis_name, str) or not axis_name:
            type_errors.append(
                f"Captured tile-width names for core {core_name!r} must be "
                f"non-empty strings, not {axis_name!r}."
            )
        elif type(width) is not int:
            type_errors.append(
                f"Captured tile width for {core_name!r}/{axis_name!r} must be "
                "an exact integer."
            )
        elif width <= 0:
            value_errors.append(
                f"Captured tile width for {core_name!r}/{axis_name!r} must be positive."
            )
    return tuple(type_errors), tuple(value_errors)


def _require_exact_core_tile_widths(
    *,
    raw: CoreTileWidths,
    core_names: frozenset[str],
) -> frozendict[str, frozendict[str, int]]:
    """Require one captured width map for every selected replay core."""
    widths = _normalize_core_tile_widths(raw=raw)
    expected = core_names
    actual = frozenset(widths)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        msg = (
            "Captured core_tile_widths must match the selected replay cores "
            f"exactly; missing={missing!r}, extra={extra!r}."
        )
        raise ValueError(msg)
    return widths


def _compile_cores_for_one_period(
    *,
    regime: Regime,
    period: int,
    kernel_kwargs: PeriodCompileInputs,
    core_tile_widths: CoreTileWidths,
    core_donations: frozendict[str, tuple[str, ...]] = frozendict({}),
    recorded_core_layouts: frozendict[str, CoreLayoutDescriptor] | None = None,
    replay_devices_by_id: frozendict[int, jax.Device] = frozendict({}),
) -> frozendict[str, PlannedCore]:
    """Lower and compile the cores of a single period.

    The solve loop compiles every regime-period up front and deduplicates
    identical cores across them. A replay wants neither: it needs exactly the
    cores this one period calls.

    A capture pins one width per core, so a producer's record set holds a single
    candidate and its width-invariance check can only pass. It runs anyway, so
    the solve loop and the replay reach a graph's producers through one routine.

    `core_tile_widths` must pin exactly one width mapping per core.

    A core donates exactly the arguments `core_donations` names for it, which is
    empty unless the caller reinstates a captured lowering's donation. The
    placement it lowers against depends on the caller:
    - `replay_period` lowers against the arrays it is handed, at the backend's
      default placement.
    - `replay_period_on_recorded_layout` passes the recorded core layouts. It
      reinstates each recorded value transfer instead of inferring it from the
      stored input alone, and lowers against the same operand descriptors the
      solve does: committed inputs keep their layout, uncommitted ones take the
      source value's mesh, replicated.
    """
    period_kernel = regime.solution.period_kernels[period]
    context = _core_build_context_for_one_period(
        regime=regime, period=period, kernel_kwargs=kernel_kwargs
    )
    graph = select_programs(
        graph=core_program_graph(kernel=period_kernel),
        retain_replay=kernel_kwargs.retain_replay,
        selected_artifact_keys=kernel_kwargs.selected_artifact_keys,
    )
    if any(program.invariant_binding is not None for program in graph.values()):
        msg = (
            f"Regime {kernel_kwargs.regime_name!r} is solved one invariant code "
            f"at a time in period {period}, and such a period cannot be replayed."
        )
        raise ExecutionPlanningError(msg)
    captured_widths = _require_exact_core_tile_widths(
        raw=core_tile_widths,
        core_names=frozenset(graph),
    )

    compiled: dict[str, PlannedCore] = {}
    producers: dict[str, ResolvedProducer] = {}
    consumed = consumed_producer_names(graph=graph)
    declared = core_program_order(kernel=period_kernel)
    for core_name in topological_program_order(
        graph=graph, order=tuple(name for name in declared if name in graph)
    ):
        declaration = graph[core_name]
        materialized = materialize_core_program(program=declaration, context=context)
        templates = internal_input_templates(
            program=materialized, producers=frozendict(producers)
        )
        widths = captured_widths[core_name]
        source_value_template = kernel_kwargs.next_regime_to_V_arr[
            kernel_kwargs.regime_name
        ]
        # The solve planned this program when one of its reads moves its value,
        # and recorded a plan only then; the replay restores that plan and plans
        # the program for it alike. Without a record, the reads are resolved
        # as the logical replay's own planned program would take them.
        recorded = (
            None if recorded_core_layouts is None else recorded_core_layouts[core_name]
        )
        input_transfer_plan = (
            None
            if recorded is None
            else _restore_input_transfer_plan(
                program=dataclasses.replace(
                    materialized, disposition=CoreExecutionDisposition.PLANNED
                )
                if recorded.input_transfer_plan
                else materialized,
                recorded=recorded,
                devices_by_id=replay_devices_by_id,
            )
        )
        materialized = planned_for_moving_reads(
            program=materialized,
            transfers=_resolve_value_input_transfer_plan(
                program=materialized,
                source_value_template=source_value_template,
                source=(kernel_kwargs.regime_name, period, core_name),
            )
            if input_transfer_plan is None
            else input_transfer_plan,
            consumer=(kernel_kwargs.regime_name, period, core_name),
        )
        if input_transfer_plan is not None:
            # Lower against the operand descriptors the solve lowers against: an
            # uncommitted operand takes the source value's mesh, replicated. A
            # concrete lowering leaves that choice to JAX, which picks among the
            # committed inputs' meshes — the wrong one whenever the inputs span
            # several same-device meshes under different axis names.
            materialized = abstract_program_inputs(
                program=materialized,
                transfers=input_transfer_plan,
                execution_sharding=source_value_template.sharding,
                consumer=(kernel_kwargs.regime_name, period, core_name),
            )
        resolved = _resolve_program_for_execution(
            program=materialized,
            tile_widths=widths,
            source_value_template=source_value_template,
            source=(kernel_kwargs.regime_name, period, core_name),
            input_transfer_plan=input_transfer_plan,
            abstract_inputs=input_transfer_plan is not None,
        )
        if core_name in consumed:
            producer = resolve_producer(program=resolved, templates=templates)
            assert_width_invariant_internal_outputs(candidates=(producer,))
            producers[core_name] = producer
        state_action_space = context.state_action_space
        state_order = state_action_space.state_names
        layout = resolve_output_layout(
            core_key=core_name,
            value_template=context.next_regime_to_V_arr[kernel_kwargs.regime_name],
            state_order=state_order,
            output_roles=resolved.output_roles,
        )
        donated = tuple(core_donations.get(core_name, ()))
        jitted = jax.jit(
            resolved.function,
            static_argnames=tuple(
                axis.width_keyword for axis in resolved.requirements.axes
            ),
            out_shardings=layout.out_shardings,
            donate_argnames=donated or None,
        )
        lowered = jitted.lower(
            **resolved.arguments, **templates, **resolved.static_kwargs
        )
        _assert_lowered_output_roles(
            lowered=lowered,
            output_roles=resolved.output_roles,
            layout=layout,
            label=(f"{kernel_kwargs.regime_name} {core_name} (replay period {period})"),
        )
        executable = lowered.compile()
        compiled[core_name] = _attach_resolved_output_layout(
            compiled=executable,
            layout=layout,
            tile_widths=resolved.tile_widths,
            input_transfer_plan=resolved.input_transfer_plan,
            internal_input_templates=templates,
            donated_arguments=donated,
            name=core_name,
        )
    return frozendict(compiled)


def _core_build_context_for_one_period(
    *,
    regime: Regime,
    period: int,
    kernel_kwargs: PeriodCompileInputs,
) -> SolveBuildContext:
    """Build the immutable program context shared by replay and memory analysis."""
    # A source declaring gated edges reads its targets' folded continuation in
    # place of their raw V, so the kernel is compiled against a pytree the raw
    # mapping does not carry. The projection comes from the solve loop's own
    # builder rather than a second copy of it, which is what keeps the argument
    # tree and logical shapes a replay lowers against match production. Placement
    # is whatever the caller already put on the arrays in `kernel_kwargs`; this
    # builder neither reads nor asserts it.
    edge_kwargs = _edge_kwargs(
        regime=regime,
        regime_name=kernel_kwargs.regime_name,
        next_edge_to_V_arr=kernel_kwargs.next_edge_to_V_arr,
    )
    return SolveBuildContext(
        state_action_space=kernel_kwargs.state_action_space,
        next_regime_to_V_arr=kernel_kwargs.next_regime_to_V_arr,
        next_regime_to_continuation=kernel_kwargs.next_regime_to_continuation,
        flat_params=kernel_kwargs.flat_params,
        period=period,
        ages=kernel_kwargs.ages,
        edge_regime_to_V_arr=edge_kwargs.get("edge_regime_to_V_arr"),
    )


_SUPPORTED_LAYOUT_ROUTES = frozenset(
    {"_lcm.solution.grid_search._GridSearchPeriodKernel"}
)


def replay_period_on_recorded_layout(
    *,
    directory: Path,
    devices: tuple[jax.Device, ...],
) -> PeriodReplay:
    """Re-run a captured regime-period on the device layout it was solved on.

    Every array input is placed back on its recorded sharding before anything is
    lowered, so the cores are compiled against the production placement rather
    than the backend's default. The restored placements, the compiled
    executables' input and output shardings, and the resolved value-transfer
    plan are each checked against the capture, so the returned `layout` scope is
    established rather than assumed.

    The cores are lowered with the donation the capture recorded, so a core the
    solve dispatched as its donating variant donates here too. Donated inputs are
    consumed by the call and unreadable afterwards: replaying the same directory
    again needs freshly admitted copies, which means loading the capture again
    rather than reusing the arrays this call was handed.

    The scope is never `resource`: residency context and donation ownership are
    not reinstated here, so a run that fits only because the replay owns its
    inputs outright is not evidence about the solve's admission.

    Args:
        directory: A capture directory written during a solve.
        devices: Devices standing in for the recorded ones, in recorded order.
            Only leaves the solve committed are re-placed through them, because
            committing a leaf the solve left uncommitted makes the jit call
            refuse the mix. A leaf the solve left uncommitted stays uncommitted
            and is lowered, as in the solve, on the source value's mesh,
            replicated.

    Returns:
        The captured identity, the kernel's result, and scope `layout`.

    Raises:
        ValueError: The capture records no layouts, was taken on a route this
            entry point does not support, the device count differs from the
            recorded one, or a restored or compiled placement differs from the
            recorded descriptor.

    """
    payload = _load_capture_payload(directory=directory)
    kernel_kwargs, compiled_cores = prepare_recorded_period(
        payload=payload, directory=directory, devices=devices
    )
    output = run_recorded_period(
        regime=payload.regime,
        compiled_cores=compiled_cores,
        kernel_kwargs=kernel_kwargs,
    )
    return PeriodReplay(
        regime_name=kernel_kwargs.regime_name,
        period=payload.period,
        age=age_at(ages=kernel_kwargs.ages, step=payload.period),
        output=output,
        scope="layout",
    )


def prepare_recorded_period(
    *,
    payload: PeriodCapturePayload,
    directory: Path,
    devices: tuple[jax.Device, ...],
) -> tuple[PeriodKernelKwargs, frozendict[str, PlannedCore]]:
    """Restore and check the recorded layout without executing the period."""
    layouts = _require_period_layouts(payload=payload, directory=directory)
    recorded_cores = _require_recorded_cores(layouts=layouts, directory=directory)

    device_by_recorded_id = _device_substitution(
        recorded_ids=layouts.device_ids, devices=devices
    )
    recorded_cores = frozendict(
        {
            name: _substitute_core_layout(
                core=core, device_by_recorded_id=device_by_recorded_id
            )
            for name, core in recorded_cores.items()
        }
    )
    regime = payload.regime
    period = payload.period
    kernel_kwargs = _restore_recorded_layout(
        kernel_kwargs=payload.kernel_kwargs,
        leaves=layouts.leaves,
        device_by_recorded_id=device_by_recorded_id,
    )
    kernel_kwargs = _restore_state_action_space_layout(kernel_kwargs=kernel_kwargs)

    compiled_cores = _compile_cores_for_one_period(
        regime=regime,
        period=period,
        kernel_kwargs=kernel_kwargs,
        core_tile_widths=payload.core_tile_widths,
        recorded_core_layouts=recorded_cores,
        replay_devices_by_id=frozendict({int(device.id): device for device in devices}),
        core_donations=frozendict(
            {
                core_name: core.donated_arguments
                for core_name, core in recorded_cores.items()
            }
        ),
    )
    _assert_cores_match_recorded_layout(
        compiled_cores=compiled_cores, recorded=recorded_cores
    )

    return kernel_kwargs, compiled_cores


def _require_period_layouts(
    *, payload: PeriodCapturePayload, directory: Path
) -> PeriodLayouts:
    """Return the capture's layout block, refusing a capture that has none."""
    layouts = payload.layouts
    if layouts is None:
        msg = (
            f"The capture in {directory} records no {LAYOUTS_KEY!r} block, so its "
            "device layout cannot be reinstated. Replay it with replay_period, "
            "which reports scope 'logical'."
        )
        raise ValueError(msg)
    if layouts.route not in _SUPPORTED_LAYOUT_ROUTES:
        msg = (
            f"replay_period_on_recorded_layout supports only the period kernels "
            f"{sorted(_SUPPORTED_LAYOUT_ROUTES)!r}; the capture in {directory} is of "
            f"the kernel {layouts.route!r}. Replay it with "
            "`lcm.persistence.replay_period`, which compiles and runs the same "
            "period on the default device layout."
        )
        raise ValueError(msg)
    return layouts


def _require_recorded_cores(
    *, layouts: PeriodLayouts, directory: Path
) -> frozendict[str, CoreLayoutDescriptor]:
    """Return the recorded core layouts, refusing a capture missing any of them.

    A core whose executable published no input or output shardings — the eager
    route's is one — is recorded as absent, and there is nothing to reinstate
    its placement from.
    """
    absent = sorted(
        core_name for core_name, core in layouts.cores.items() if core is None
    )
    if absent:
        msg = (
            f"The capture in {directory} records no device layout for core(s) "
            f"{absent!r}: the executables that ran published no input or output "
            "shardings, so their placement cannot be reinstated. Replay it with "
            "replay_period, which reports scope 'logical'."
        )
        raise ValueError(msg)
    return frozendict(
        {
            core_name: core
            for core_name, core in layouts.cores.items()
            if core is not None
        }
    )


def _device_substitution(
    *, recorded_ids: tuple[int, ...], devices: tuple[jax.Device, ...]
) -> frozendict[int, jax.Device]:
    """Pair each recorded device id with the device standing in for it."""
    if len(devices) != len(recorded_ids):
        msg = (
            "A layout-faithful replay needs one device per recorded device: "
            f"recorded {len(recorded_ids)} ({recorded_ids!r}), given {len(devices)} "
            f"({tuple(device.id for device in devices)!r})."
        )
        raise ValueError(msg)
    return frozendict(zip(recorded_ids, devices, strict=True))


def _substitute_sharding(
    *,
    descriptor: ShardingDescriptor,
    device_by_recorded_id: frozendict[int, jax.Device],
) -> ShardingDescriptor:
    """Translate physical ids, preserving mesh order, axes and partition semantics."""
    return dataclasses.replace(
        descriptor,
        device_ids=tuple(
            int(device_by_recorded_id[device_id].id)
            for device_id in descriptor.device_ids
        ),
    )


def _substitute_core_layout(
    *,
    core: CoreLayoutDescriptor,
    device_by_recorded_id: frozendict[int, jax.Device],
) -> CoreLayoutDescriptor:
    """Move every expected executable/transfer placement into the replay namespace."""

    def mapped(descriptor: ShardingDescriptor) -> ShardingDescriptor:
        return _substitute_sharding(
            descriptor=descriptor, device_by_recorded_id=device_by_recorded_id
        )

    return dataclasses.replace(
        core,
        lowered_out_shardings=tuple(mapped(s) for s in core.lowered_out_shardings),
        compiled_input_shardings=tuple(
            (name, mapped(s)) for name, s in core.compiled_input_shardings
        ),
        compiled_output_shardings=tuple(
            (name, mapped(s)) for name, s in core.compiled_output_shardings
        ),
        input_transfer_plan=tuple(
            dataclasses.replace(
                transfer,
                stored_sharding=mapped(transfer.stored_sharding),
                source_sharding=mapped(transfer.source_sharding),
            )
            for transfer in core.input_transfer_plan
        ),
    )


def _restore_input_transfer_plan(
    *,
    program: MaterializedCoreProgram,
    recorded: CoreLayoutDescriptor,
    devices_by_id: frozendict[int, jax.Device],
) -> tuple[ResolvedValueTransfer, ...]:
    """Reinstate captured transfer intent using the materialized logical addresses.

    Stored placement does not determine the required consumer placement: a
    continuously sharded reader needs the complete line even on the same mesh.
    Read addresses come from the current declaration, never by parsing repr
    strings in the capture. The rebuilt operator must match every captured field.
    """
    # Ordinary execution owns transfers only for planned cores.
    reads = (
        program.requirements.value_reads
        if program.disposition is CoreExecutionDisposition.PLANNED
        else ()
    )
    if len(reads) != len(recorded.input_transfer_plan):
        raise ValueError(
            f"Core {recorded.name!r} declares {len(reads)} value reads but the "
            f"capture records {len(recorded.input_transfer_plan)} transfers."
        )
    transfers: list[ResolvedValueTransfer] = []
    for read, expectation in zip(reads, recorded.input_transfer_plan, strict=True):
        if (repr(read.target), repr(read.source)) != (
            expectation.target,
            expectation.source,
        ):
            raise ValueError(
                f"Core {recorded.name!r} declares a different value-read address "
                "than the capture recorded."
            )
        transfer = resolve_value_transfer(
            target=read.target,
            source=read.source,
            kind=ValueTransferKind(expectation.kind),
            stored_template=_value_read_argument_leaf(program=program, read=read),
            source_sharding=rebuild_sharding(
                descriptor=expectation.source_sharding,
                device_by_recorded_id=devices_by_id,
            ),
        )
        observed = _describe_transfer(transfer=transfer)
        if observed != expectation:
            raise ValueError(
                f"Core {recorded.name!r} could not restore a value transfer: "
                f"expected {expectation!r}, got {observed!r}."
            )
        transfers.append(transfer)
    return tuple(transfers)


def _restore_recorded_layout(
    *,
    kernel_kwargs: PeriodKernelKwargs,
    leaves: tuple[LeafLayoutDescriptor, ...],
    device_by_recorded_id: frozendict[int, jax.Device],
) -> PeriodKernelKwargs:
    """Place every array leaf back on its recorded sharding and check it landed.

    The placement is checked leaf by leaf rather than trusted: `device_put` onto
    an equivalent-but-different sharding would otherwise pass silently and every
    later check would compare a layout nobody recorded.

    A leaf the solve left uncommitted is left uncommitted here. Committing it
    would pin an argument the production lowering let XLA place with the rest,
    and a jit call mixing a pinned scalar with a sharded array is refused
    outright. Its placement is checked all the same, so a backend whose default
    differs from the recorded one is caught rather than silently accepted.
    """
    flat, treedef = jax.tree_util.tree_flatten_with_path(kernel_kwargs.arguments())
    by_path = {descriptor.tree_path: descriptor for descriptor in leaves}
    restored: list[_KernelKwargsLeaf] = []
    for path, leaf in flat:
        key = jax.tree_util.keystr(path)
        descriptor = by_path.get(key)
        if descriptor is None or not isinstance(leaf, jax.Array | jax.ShapeDtypeStruct):
            restored.append(leaf)
            continue
        if isinstance(leaf, jax.ShapeDtypeStruct):
            # A value the capture held no array for moves as its template.
            placed = jax.ShapeDtypeStruct(
                leaf.shape,
                leaf.dtype,
                sharding=rebuild_sharding(
                    descriptor=descriptor.sharding,
                    device_by_recorded_id=device_by_recorded_id,
                )
                if descriptor.committed
                else leaf.sharding,
            )
        elif descriptor.committed:
            placed = jax.device_put(
                leaf,
                rebuild_sharding(
                    descriptor=descriptor.sharding,
                    device_by_recorded_id=device_by_recorded_id,
                ),
            )
        else:
            placed = leaf
        _assert_recorded_sharding(
            actual=placed.sharding,
            recorded=(
                _substitute_sharding(
                    descriptor=descriptor.sharding,
                    device_by_recorded_id=device_by_recorded_id,
                )
                if descriptor.committed
                else descriptor.sharding
            ),
            label=f"restored input {key}",
        )
        restored.append(placed)
    return PeriodKernelKwargs(**jax.tree.unflatten(treedef, restored))


def _restore_state_action_space_layout(
    *, kernel_kwargs: PeriodKernelKwargs
) -> PeriodKernelKwargs:
    """Place the state-action space's grids where the solve's builder put them.

    The state-action space is not a pytree, so a capture records no descriptor
    for its grids and they come back from the pickle unplaced. Their placement
    is re-derived by the rules `Regime.state_action_space` applies, from inputs
    whose layout was restored:
    - a grid whose points are a runtime parameter (`<name>__points`) is that
      parameter array, so it takes the restored parameter itself, after a check
      that the values agree;
    - a distributed state is split along its own axis of the regime's mesh,
      which the regime's restored value template carries;
    - every other grid stays where the pickle put it, which the solve's lowering
      treats like any other uncommitted operand.

    The compiled-input check then compares the result with the recorded placement.

    Raises:
        ValueError: A runtime-points parameter disagrees with the captured grid.

    """
    regime_name = kernel_kwargs.regime_name
    regime_params = kernel_kwargs.flat_params[regime_name]
    template_sharding = kernel_kwargs.next_regime_to_V_arr[regime_name].sharding
    plan = (
        _RegimeSharding(
            mesh=template_sharding.mesh,
            distributed_state_names=tuple(template_sharding.mesh.axis_names),
        )
        if isinstance(template_sharding, jax.NamedSharding)
        and isinstance(template_sharding.mesh, jax.sharding.Mesh)
        else None
    )

    def placed(
        *, name: str, grid: ContinuousState | DiscreteState
    ) -> ContinuousState | DiscreteState:
        points = regime_params.get(f"{name}__points")
        if points is not None:
            if not np.array_equal(np.asarray(points), np.asarray(grid)):
                msg = (
                    f"The captured grid {name!r} of regime {regime_name!r} differs "
                    f"from its runtime parameter '{name}__points'."
                )
                raise ValueError(msg)
            grid = cast("ContinuousState | DiscreteState", points)
        if plan is not None and name in plan.distributed_state_names:
            return jax.device_put(grid, plan.state_sharding(name))
        return grid

    space: StateActionSpace = kernel_kwargs.state_action_space
    return dataclasses.replace(
        kernel_kwargs,
        state_action_space=space.replace(
            states=frozendict(
                {
                    name: placed(name=name, grid=grid)
                    for name, grid in space.states.items()
                }
            ),
            continuous_actions=frozendict(
                {
                    name: placed(name=name, grid=grid)
                    for name, grid in space.continuous_actions.items()
                }
            ),
        ),
    )


def _assert_cores_match_recorded_layout(
    *,
    compiled_cores: frozendict[str, PlannedCore],
    recorded: frozendict[str, CoreLayoutDescriptor],
) -> None:
    """Check every replayed core against the placement the capture recorded.

    Every recorded entry is a descriptor here: a capture with an absent core
    layout block is refused by `_require_recorded_cores` before any core is
    compiled.
    """
    if set(compiled_cores) != set(recorded):
        msg = (
            "The replayed cores do not match the recorded ones: "
            f"replayed={sorted(compiled_cores)!r}, recorded={sorted(recorded)!r}."
        )
        raise ValueError(msg)
    errors = []
    for core_name in in_message_order(compiled_cores):
        observed = describe_core(name=core_name, core=compiled_cores[core_name])
        expectation = recorded[core_name]
        if observed is None:
            errors.append(
                f"The executable replayed for core {core_name!r} publishes no "
                "input or output shardings, so it cannot be checked against the "
                "recorded placement."
            )
            continue
        errors.extend(
            (
                *_shardings_mismatches(
                    actual=observed.lowered_out_shardings,
                    recorded=expectation.lowered_out_shardings,
                    label=f"core {core_name!r} lowered out_shardings",
                ),
                *_named_shardings_mismatches(
                    actual=observed.compiled_input_shardings,
                    recorded=expectation.compiled_input_shardings,
                    label=f"core {core_name!r} compiled input",
                ),
                *_named_shardings_mismatches(
                    actual=observed.compiled_output_shardings,
                    recorded=expectation.compiled_output_shardings,
                    label=f"core {core_name!r} compiled output",
                ),
            )
        )
        if observed.input_transfer_plan != expectation.input_transfer_plan:
            errors.append(
                f"core {core_name!r} resolved a different value-transfer plan than "
                f"the capture recorded: expected {expectation.input_transfer_plan!r}, "
                f"got {observed.input_transfer_plan!r}."
            )
        if observed.variant != expectation.variant:
            errors.append(
                f"core {core_name!r} was lowered as the {observed.variant!r} variant, "
                f"but the capture recorded {expectation.variant!r} "
                f"(donated {expectation.donated_arguments!r})."
            )
    if errors:
        raise ValueError(format_messages(tuple(errors)))


def _shardings_mismatches(
    *,
    actual: tuple[ShardingDescriptor, ...],
    recorded: tuple[ShardingDescriptor, ...],
    label: str,
) -> tuple[str, ...]:
    """Compare two positional placement lists, naming every difference."""
    if len(actual) != len(recorded):
        return (
            (
                f"{label} has {len(actual)} leaves, but the capture recorded "
                f"{len(recorded)}."
            ),
        )
    return tuple(
        mismatch
        for index, (observed, expectation) in enumerate(
            zip(actual, recorded, strict=True)
        )
        if (
            mismatch := _recorded_sharding_mismatch(
                actual=observed, recorded=expectation, label=f"{label} leaf {index}"
            )
        )
        is not None
    )


def _named_shardings_mismatches(
    *,
    actual: tuple[tuple[str, ShardingDescriptor], ...],
    recorded: tuple[tuple[str, ShardingDescriptor], ...],
    label: str,
) -> tuple[str, ...]:
    """Compare two path-keyed placement lists, naming every difference."""
    if tuple(name for name, _ in actual) != tuple(name for name, _ in recorded):
        return (
            (
                f"{label} shardings name different arguments: "
                f"expected {tuple(name for name, _ in recorded)!r}, "
                f"got {tuple(name for name, _ in actual)!r}."
            ),
        )
    return tuple(
        mismatch
        for (name, observed), (_, expectation) in zip(actual, recorded, strict=True)
        if (
            mismatch := _recorded_sharding_mismatch(
                actual=observed, recorded=expectation, label=f"{label} {name}"
            )
        )
        is not None
    )


def _assert_recorded_sharding(
    *,
    actual: jax.sharding.Sharding | ShardingDescriptor,
    recorded: ShardingDescriptor,
    label: str,
) -> None:
    """Refuse a placement that differs from the recorded descriptor."""
    mismatch = _recorded_sharding_mismatch(
        actual=actual, recorded=recorded, label=label
    )
    if mismatch is not None:
        raise ValueError(mismatch)


def _recorded_sharding_mismatch(
    *,
    actual: jax.sharding.Sharding | ShardingDescriptor,
    recorded: ShardingDescriptor,
    label: str,
) -> str | None:
    """Name how a placement differs from the recorded descriptor, if it does."""
    observed = (
        actual
        if isinstance(actual, ShardingDescriptor)
        else describe_sharding(sharding=actual)
    )
    if observed == recorded:
        return None
    return (
        f"{label} does not match the recorded layout: "
        f"expected {recorded!r}, got {observed!r}."
    )
