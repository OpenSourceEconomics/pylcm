"""Validate a numerical capture against a fresh model and replay one adapter."""

import dataclasses
import logging
import time
from collections.abc import Callable
from enum import Enum, auto
from pathlib import Path
from typing import Final, cast, get_args

import jax
import numpy as np
from jax._src.lax.lax import _convert_element_type

from _lcm.engine import Regime, placed_devices_for_ids
from _lcm.execution.core_program import core_program_graph
from _lcm.execution.execution_plan import ResolvedExecution
from _lcm.execution.output_layout import PlannedCore
from _lcm.execution.value_transfer import ValueInputChannel
from _lcm.execution.workspace_planning import compiler_memory_reservation
from _lcm.persistence.period import read_period_archive
from _lcm.solution.backward_induction import (
    _build_base_state_action_spaces,
)
from _lcm.solution.period_capture import (
    CoreLayoutDescriptor,
    LeafLayoutDescriptor,
    PeriodKernelContext,
    PeriodKernelKwargs,
    PeriodLayouts,
    ShardingDescriptor,
    ValueTransferDescriptor,
    describe_array_leaves,
    rebuild_sharding,
)
from _lcm.solution.period_replay import (
    PeriodCapturePayload,
    prepare_recorded_period,
    run_recorded_period,
)
from _lcm.solution.public_period_capture import (
    SourceIdentity,
    load_period_capture,
    optimized_hlo_records,
    period_identity,
    validate_capture_route,
)
from _lcm.solution.v_topology import _get_regime_V_shapes_and_shardings
from _lcm.time import TimeAxis
from _lcm.typing import FlatParams, FrozenJSONValue, ReadOnlyHostArray, RegimeName
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages
from _lcm.utils.logging import LogLevel, RunPolicy, get_logger
from lcm.period_capture import CapturedPeriodReplay


@dataclasses.dataclass(frozen=True, kw_only=True)
class _HostKernelKwargs(PeriodKernelContext):
    """Period kernel arguments whose value arrays are still host NumPy arrays."""

    next_regime_to_V_arr: frozendict[
        RegimeName, ReadOnlyHostArray | jax.ShapeDtypeStruct
    ]
    """Next period's persisted value array per regime the period reads.

    Every other regime keeps its place as its template, so it never reaches the
    device.
    """

    logger: logging.Logger
    """Logger the adapter reports through."""

    period_solution: frozendict[RegimeName, ReadOnlyHostArray]
    """Persisted value arrays of the regimes already solved in this period."""


def replay_public_period(
    *,
    directory: Path,
    flat_params: FlatParams,
    regimes: frozendict[str, Regime],
    ages: TimeAxis,
    execution: ResolvedExecution,
    enable_jit: bool,
    source_identity: SourceIdentity,
    model_fingerprint: str,
    params_fingerprint: str,
    require_reference: bool,
    validate_selection: Callable[[], None],
) -> CapturedPeriodReplay:
    """Bind, compile and validate one captured period before dispatching it."""
    record = load_period_capture(directory=directory)
    metadata = record.metadata
    expected_identity = period_identity(
        model_fingerprint=model_fingerprint,
        params_fingerprint=params_fingerprint,
        source_identity=source_identity,
        execution=execution,
    )
    if metadata.get("identity") != expected_identity:
        raise ValueError(
            "Period capture identity is incompatible with this model and runtime."
        )
    if require_reference and not record.completed:
        raise ValueError(
            "Period capture has no completed reference; "
            "use require_reference=False for inputs only."
        )
    capture = _parse_capture_metadata(metadata)
    if isinstance(capture, _Malformed):
        raise ValueError(  # noqa: TRY004 - the established refusal of a non-object
            "Period capture metadata must be a JSON object."
        )
    name, period = capture.regime, capture.period
    validate_capture_route(
        periods=((name, period),),
        regimes=regimes,
        execution=execution,
        enable_jit=enable_jit,
    )
    entry_metadata, arrays, _ = read_period_archive(path=directory / "entry.h5")
    if entry_metadata != metadata:
        raise ValueError("Period capture changed while being read.")
    # Parameter structure was checked by Model. Defer only optional numerical
    # selection checks until the checksummed capture identity and policy bind.
    if capture.call_policy.runtime_checks:
        validate_selection()
    layouts = capture.layouts
    devices = placed_devices_for_ids(
        submesh_device_ids=layouts.device_ids, visible_device_ids=execution.device_ids
    )
    kernel_kwargs = _restore_public_inputs(
        arrays=frozendict(arrays),
        regimes=regimes,
        flat_params=flat_params,
        execution=execution,
        name=name,
        period=period,
        ages=ages,
        retain_replay=capture.retain_replay,
        call_policy=capture.call_policy,
    )
    kernel_kwargs = _restore_array_leaves(
        kernel_kwargs=kernel_kwargs,
        leaves=layouts.leaves,
        device_by_recorded_id=frozendict(
            {int(device.id): device for device in devices}
        ),
    )
    observed_leaves = describe_array_leaves(tree=kernel_kwargs)
    if tuple(
        (leaf.tree_path, leaf.shape, leaf.dtype, leaf.weak_type)
        for leaf in observed_leaves
    ) != tuple(
        (leaf.tree_path, leaf.shape, leaf.dtype, leaf.weak_type)
        for leaf in layouts.leaves
    ):
        raise ValueError(
            "Captured input layout identity is incompatible with reconstructed inputs."
        )
    kernel_kwargs, cores = prepare_recorded_period(
        payload=PeriodCapturePayload(
            regime=regimes[name],
            period=period,
            kernel_kwargs=kernel_kwargs,
            layouts=layouts,
            core_tile_widths=capture.widths,
        ),
        directory=directory,
        devices=devices,
    )
    hlo = optimized_hlo_records(compiled_cores=cores)
    _validate_recorded_admission(
        cores=cores,
        records=capture.admission,
        budget=execution.device_memory_bytes,
    )
    if hlo != capture.optimized_hlo:
        raise ValueError(
            "Replayed optimized HLO identity is incompatible "
            "with the captured executable."
        )
    jax.block_until_ready(
        (kernel_kwargs.next_regime_to_V_arr, kernel_kwargs.period_solution)
    )
    started = time.perf_counter()
    output = run_recorded_period(
        regime=regimes[name], compiled_cores=cores, kernel_kwargs=kernel_kwargs
    )
    jax.block_until_ready(output.value)
    seconds = time.perf_counter() - started
    reference_matches = None
    if record.reference is not None:
        actual = np.asarray(output.value)
        reference_matches = (
            actual.shape == record.reference.shape
            and actual.dtype == record.reference.dtype
            and actual.tobytes() == record.reference.tobytes()
            and all(
                np.array_equal(func(actual), func(record.reference))
                for func in (np.isnan, np.isposinf, np.isneginf)
            )
        )
    return CapturedPeriodReplay(
        value=output.value,
        reference_matches=reference_matches,
        optimized_hlo_matches=True,
        in_context_seconds=record.in_context_seconds,
        replay_seconds=seconds,
        capture=record,
    )


def _restore_public_inputs(
    *,
    arrays: frozendict[str, ReadOnlyHostArray],
    regimes: frozendict[str, Regime],
    flat_params: FlatParams,
    execution: ResolvedExecution,
    name: str,
    period: int,
    ages: TimeAxis,
    retain_replay: bool,
    call_policy: RunPolicy,
) -> _HostKernelKwargs:
    """Validate persisted values against fresh topology and rebuild adapter inputs."""
    topology = _get_regime_V_shapes_and_shardings(
        regimes=regimes,
        flat_params=flat_params,
        device_ids=execution.device_ids,
    )
    values: dict[str, dict[str, ReadOnlyHostArray]] = {
        "next_regime_to_V_arr": {},
        "period_solution": {},
    }
    dtype = np.dtype("float64" if jax.config.jax_enable_x64 else "float32")
    for key, array in arrays.items():
        channel, regime_name = key.split("/", 1)
        if channel not in values or regime_name not in topology:
            raise ValueError("Captured input address is incompatible with this model.")
        if array.shape != topology[regime_name].shape or array.dtype != dtype:
            raise ValueError(
                "Captured input shape or dtype is incompatible with this model."
            )
        values[channel][regime_name] = array
    if set(values["next_regime_to_V_arr"]) != set(regimes):
        raise ValueError("Captured continuation value coordinates are incomplete.")
    read = _next_values_read(regime=regimes[name], period=period)
    return _HostKernelKwargs(
        regime_name=name,
        period=period,
        state_action_space=_build_base_state_action_spaces(
            regimes=regimes, flat_params=flat_params
        )[name],
        flat_params=flat_params,
        ages=ages,
        # Recover each operand from its regime address, independent of JSON order.
        next_regime_to_V_arr=frozendict(
            {
                key: values["next_regime_to_V_arr"][key]
                if key in read
                else jax.ShapeDtypeStruct(
                    values["next_regime_to_V_arr"][key].shape,
                    values["next_regime_to_V_arr"][key].dtype,
                )
                for key in topology
            }
        ),
        next_regime_to_continuation=frozendict({}),
        next_edge_to_V_arr=frozendict({}),
        period_solution=frozendict(values["period_solution"]),
        logger=get_logger(
            log_level=call_policy.log_level,
            runtime_checks=call_policy.runtime_checks,
        ),
        retain_replay=retain_replay,
        selected_artifact_keys=frozenset(),
    )


def _next_values_read(*, regime: Regime, period: int) -> frozenset[RegimeName]:
    """Name the regimes whose next-period value one period's programs read."""
    graph = core_program_graph(kernel=regime.solution.period_kernels[period])
    return frozenset(
        cast("RegimeName", read.source.path[0])
        for program in graph.values()
        for read in program.requirements.value_reads
        if read.source.channel
        in (
            ValueInputChannel.NEXT_REGIME_VALUE,
            ValueInputChannel.EDGE_REFERENCE_VALUE,
        )
    )


def _restore_array_leaves(
    *,
    kernel_kwargs: _HostKernelKwargs,
    leaves: tuple[LeafLayoutDescriptor, ...],
    device_by_recorded_id: frozendict[int, jax.Device],
) -> PeriodKernelKwargs:
    """Upload host values directly to recorded devices and restore weak typing."""
    descriptors = {leaf.tree_path: leaf for leaf in leaves}
    flat, treedef = jax.tree_util.tree_flatten_with_path(kernel_kwargs.arguments())
    restored = []
    for path, leaf in flat:
        value = leaf
        descriptor = descriptors.get(jax.tree_util.keystr(path))
        if isinstance(value, np.ndarray | jax.ShapeDtypeStruct):
            # Persisted V arrays are committed in production. Fresh parameter
            # leaves are already JAX arrays and may legitimately be uncommitted.
            if (
                descriptor is None
                or not descriptor.committed
                or value.shape != descriptor.shape
                or str(value.dtype) != descriptor.dtype
            ):
                raise ValueError(
                    "Captured value layout is incompatible with its payload."
                )
            sharding = rebuild_sharding(
                descriptor=descriptor.sharding,
                device_by_recorded_id=device_by_recorded_id,
            )
            # A value the period does not read moves as its template.
            value = (
                jax.ShapeDtypeStruct(
                    value.shape,
                    value.dtype,
                    sharding=sharding,
                    weak_type=descriptor.weak_type,
                )
                if isinstance(value, jax.ShapeDtypeStruct)
                else jax.device_put(value, sharding)
            )
        if (
            isinstance(value, jax.Array)
            and descriptor is not None
            and value.weak_type != descriptor.weak_type
        ):
            # JAX's public conversion forces strong typing. Its internal
            # conversion preserves the dtype and values while restoring this
            # abstract property; the runtime identity pins the JAX version.
            restored.append(
                _convert_element_type(
                    operand=value,
                    new_dtype=value.dtype,
                    weak_type=descriptor.weak_type,
                )
            )
        else:
            restored.append(value)
    return PeriodKernelKwargs(**jax.tree_util.tree_unflatten(treedef, restored))


def _validate_recorded_admission(
    *,
    cores: frozendict[str, PlannedCore],
    records: frozendict[str, _AdmissionRecord],
    budget: int | None,
) -> None:
    """Recheck the selected executable under its recorded production residency."""
    if set(cores) != set(records):
        raise ValueError("Captured admission core identities differ.")
    incompatible = []
    over_budget = []
    for name in in_message_order(cores):
        core = cores[name]
        record = records[name]
        memory = compiler_memory_reservation(
            compiled=core.compiled, widths=core.tile_widths
        )
        resident = record.resident_bytes
        if (
            record.budget_bytes != budget
            or record.reservation_bytes != memory.reservation_bytes
            or record.peak_bytes != memory.peak_bytes
            or (budget is None) != (resident is None)
            or (resident is not None and resident < 0)
        ):
            incompatible.append(
                "Captured admission is incompatible with the replay executable: "
                f"core={name!r}, captured={record.archive_text()}, "
                f"replay_budget={budget!r}, "
                f"replay_reservation={memory.reservation_bytes!r}, "
                f"replay_peak={memory.peak_bytes!r}."
            )
        elif (
            budget is not None
            and resident is not None
            and resident + memory.reservation_bytes > budget
        ):
            over_budget.append(name)
    errors = (
        *incompatible,
        *(
            (
                (
                    "Replay exceeds the recorded admission budget for cores "
                    f"{tuple(over_budget)!r}."
                ),
            )
            if over_budget
            else ()
        ),
    )
    if errors:
        raise ValueError(format_messages(errors))


class _Malformed(Enum):
    """Marks a JSON value that is not at the type its record declares."""

    WRONG = auto()


_WRONG: Final = _Malformed.WRONG


def _json_type_name(value: FrozenJSONValue) -> str:
    """Name a frozen JSON node by the JSON container it was decoded from."""
    if isinstance(value, frozendict):
        return "dict"
    if isinstance(value, tuple):
        return "list"
    return type(value).__name__


# Read one JSON value at its declared type, or mark it as at the wrong type.
type _Parse[Parsed] = Callable[[FrozenJSONValue], Parsed | _Malformed]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _AdmissionRecord:
    """One captured core's admission."""

    budget_bytes: int | None
    """The device-memory budget the core was admitted under, if any."""

    resident_bytes: int | None
    """Bytes already resident when the core was admitted, under a budget."""

    reservation_bytes: int
    """The compiler's memory reservation for the core."""

    peak_bytes: int
    """The compiler's peak memory for the core."""

    def archive_text(self) -> str:
        """Render the record as the archive's JSON object prints, keys sorted."""
        entries = (
            ("budget_bytes", self.budget_bytes),
            ("peak_bytes", self.peak_bytes),
            ("reservation_bytes", self.reservation_bytes),
            ("resident_bytes", self.resident_bytes),
        )
        return "{" + ", ".join(f"{key!r}: {value!r}" for key, value in entries) + "}"


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CaptureMetadata:
    """The capture-archive metadata entries replay reads."""

    regime: RegimeName
    """Name of the captured regime."""

    period: int
    """The captured period."""

    layouts: PeriodLayouts
    """The device layout the period ran on."""

    widths: frozendict[str, frozendict[str, int]]
    """Width per execution axis of every core, keyed by core name."""

    admission: frozendict[str, _AdmissionRecord]
    """Each core's admission, keyed by core name."""

    optimized_hlo: frozendict[str, frozendict[str, str]]
    """Each core's optimized HLO identity, keyed by core name."""

    retain_replay: bool
    """Whether the captured call retained replay artifacts."""

    call_policy: RunPolicy
    """The call policy of the captured call."""


def _parse_capture_metadata(raw: FrozenJSONValue, /) -> _CaptureMetadata | _Malformed:
    """Read capture metadata; a malformed entry is refused by name."""
    if not isinstance(raw, frozendict):
        return _WRONG
    record = "metadata"
    return _CaptureMetadata(
        regime=_entry(raw=raw, record=record, key="regime", parse=_string),
        period=_entry(raw=raw, record=record, key="period", parse=_integer),
        layouts=_entry(raw=raw, record=record, key="layouts", parse=_parse_layouts),
        widths=_entry(
            raw=raw,
            record=record,
            key="widths",
            parse=_frozendict_of(value=_frozendict_of(value=_integer)),
        ),
        admission=_entry(
            raw=raw,
            record=record,
            key="admission",
            parse=_frozendict_of(value=_parse_admission),
        ),
        optimized_hlo=_entry(
            raw=raw,
            record=record,
            key="optimized_hlo",
            parse=_frozendict_of(value=_frozendict_of(value=_string)),
        ),
        retain_replay=_entry(
            raw=raw, record=record, key="retain_replay", parse=_boolean
        ),
        call_policy=_entry(
            raw=raw, record=record, key="call_policy", parse=_parse_call_policy
        ),
    )


def _parse_call_policy(raw: FrozenJSONValue, /) -> RunPolicy | _Malformed:
    """Read a call policy; a missing, extra or malformed entry is refused.

    A capture without an explicit policy is refused rather than given a default.
    """
    if isinstance(raw, frozendict) and (
        extra := set(raw) - set(RunPolicy.__annotations__)
    ):
        unknown = sorted(str(key) for key in extra)
        msg = f"The period capture's call_policy record holds unknown {unknown}."
        raise ValueError(msg)
    if not isinstance(raw, frozendict):
        return _WRONG
    record = "call_policy"
    return RunPolicy(
        log_level=_entry(raw=raw, record=record, key="log_level", parse=_log_level),
        runtime_checks=_entry(
            raw=raw, record=record, key="runtime_checks", parse=_boolean
        ),
    )


def _parse_admission(raw: FrozenJSONValue, /) -> _AdmissionRecord | _Malformed:
    """Read an admission record; a malformed entry is refused by name."""
    if not isinstance(raw, frozendict):
        return _WRONG
    record = "admission"
    return _AdmissionRecord(
        budget_bytes=_entry(
            raw=raw, record=record, key="budget_bytes", parse=_optional_integer
        ),
        resident_bytes=_entry(
            raw=raw, record=record, key="resident_bytes", parse=_optional_integer
        ),
        reservation_bytes=_entry(
            raw=raw, record=record, key="reservation_bytes", parse=_integer
        ),
        peak_bytes=_entry(raw=raw, record=record, key="peak_bytes", parse=_integer),
    )


def _parse_layouts(raw: FrozenJSONValue, /) -> PeriodLayouts | _Malformed:
    """Read a layout block; a malformed entry is refused by name."""
    if not isinstance(raw, frozendict):
        return _WRONG
    record = "layouts"
    return PeriodLayouts(
        route=_entry(raw=raw, record=record, key="route", parse=_string),
        device_ids=_entry(
            raw=raw, record=record, key="device_ids", parse=_tuple_of(item=_integer)
        ),
        leaves=_entry(
            raw=raw, record=record, key="leaves", parse=_tuple_of(item=_parse_leaf)
        ),
        cores=_entry(
            raw=raw,
            record=record,
            key="cores",
            parse=_frozendict_of(value=_optional_core),
        ),
    )


def _optional_core(raw: FrozenJSONValue, /) -> CoreLayoutDescriptor | _Malformed | None:
    """Read a core layout record, or `None` for a core recorded as absent."""
    return None if raw is None else _parse_core(raw)


def _parse_core(raw: FrozenJSONValue, /) -> CoreLayoutDescriptor | _Malformed:
    """Read a core layout record; a malformed entry is refused by name.

    Each compiled placement is a `[path, sharding]` pair.
    """
    if not isinstance(raw, frozendict):
        return _WRONG
    record = "core"
    named_shardings = _tuple_of(item=_tuple_of(item=_path_or_sharding))
    name = _entry(raw=raw, record=record, key="name", parse=_string)
    lowered_out_shardings = _entry(
        raw=raw,
        record=record,
        key="lowered_out_shardings",
        parse=_tuple_of(item=_parse_sharding),
    )
    compiled_input_shardings = _entry(
        raw=raw, record=record, key="compiled_input_shardings", parse=named_shardings
    )
    compiled_output_shardings = _entry(
        raw=raw, record=record, key="compiled_output_shardings", parse=named_shardings
    )
    input_transfer_plan = _entry(
        raw=raw,
        record=record,
        key="input_transfer_plan",
        parse=_tuple_of(item=_parse_transfer),
    )
    donated_arguments = _entry(
        raw=raw,
        record=record,
        key="donated_arguments",
        parse=_tuple_of(item=_string),
    )
    variant = _entry(raw=raw, record=record, key="variant", parse=_string)
    if donated_arguments:
        raise ValueError("Public capture replay does not support donated inputs.")
    return CoreLayoutDescriptor(
        name=name,
        lowered_out_shardings=lowered_out_shardings,
        compiled_input_shardings=tuple(
            _named_sharding(pair) for pair in compiled_input_shardings
        ),
        compiled_output_shardings=tuple(
            _named_sharding(pair) for pair in compiled_output_shardings
        ),
        input_transfer_plan=input_transfer_plan,
        donated_arguments=(),
        variant=variant,
    )


def _named_sharding(
    pair: tuple[str | ShardingDescriptor, ...],
) -> tuple[str, ShardingDescriptor]:
    """Read one `[path, sharding]` pair of a compiled placement."""
    path, sharding = pair
    if not isinstance(path, str) or isinstance(sharding, str):
        raise TypeError("Invalid compiled placement in the period capture.")
    return path, sharding


def _path_or_sharding(raw: FrozenJSONValue, /) -> str | ShardingDescriptor | _Malformed:
    """Read one item of a compiled placement pair: a path or a sharding record."""
    if isinstance(raw, str) and type(raw) is str:
        return raw
    return _parse_sharding(raw)


def _parse_transfer(raw: FrozenJSONValue, /) -> ValueTransferDescriptor | _Malformed:
    """Read a transfer record; a malformed entry is refused by name."""
    if not isinstance(raw, frozendict):
        return _WRONG
    record = "transfer"
    return ValueTransferDescriptor(
        kind=_entry(raw=raw, record=record, key="kind", parse=_string),
        target=_entry(raw=raw, record=record, key="target", parse=_string),
        source=_entry(raw=raw, record=record, key="source", parse=_string),
        stored_sharding=_entry(
            raw=raw, record=record, key="stored_sharding", parse=_parse_sharding
        ),
        source_sharding=_entry(
            raw=raw, record=record, key="source_sharding", parse=_parse_sharding
        ),
        expected_shape=_entry(
            raw=raw,
            record=record,
            key="expected_shape",
            parse=_tuple_of(item=_integer),
        ),
        expected_dtype=_entry(
            raw=raw, record=record, key="expected_dtype", parse=_string
        ),
    )


def _parse_leaf(raw: FrozenJSONValue, /) -> LeafLayoutDescriptor | _Malformed:
    """Read an array-leaf record; a malformed entry is refused by name."""
    if not isinstance(raw, frozendict):
        return _WRONG
    record = "leaf"
    return LeafLayoutDescriptor(
        tree_path=_entry(raw=raw, record=record, key="tree_path", parse=_string),
        shape=_entry(
            raw=raw, record=record, key="shape", parse=_tuple_of(item=_integer)
        ),
        dtype=_entry(raw=raw, record=record, key="dtype", parse=_string),
        weak_type=_entry(raw=raw, record=record, key="weak_type", parse=_boolean),
        committed=_entry(raw=raw, record=record, key="committed", parse=_boolean),
        sharding=_entry(raw=raw, record=record, key="sharding", parse=_parse_sharding),
    )


def _parse_sharding(raw: FrozenJSONValue, /) -> ShardingDescriptor | _Malformed:
    """Read a sharding record; a malformed entry is refused by name."""
    if not isinstance(raw, frozendict):
        return _WRONG
    record = "sharding"
    names = _tuple_of(item=_string)
    return ShardingDescriptor(
        kind=_entry(raw=raw, record=record, key="kind", parse=_string),
        device_ids=_entry(
            raw=raw, record=record, key="device_ids", parse=_tuple_of(item=_integer)
        ),
        partition_spec=_entry(
            raw=raw,
            record=record,
            key="partition_spec",
            parse=_optional(parse=_tuple_of(item=_partition_entry)),
        ),
        mesh_axis_names=_entry(
            raw=raw, record=record, key="mesh_axis_names", parse=_optional(parse=names)
        ),
        mesh_axis_sizes=_entry(
            raw=raw,
            record=record,
            key="mesh_axis_sizes",
            parse=_optional(parse=_tuple_of(item=_integer)),
        ),
        memory_kind=_entry(
            raw=raw, record=record, key="memory_kind", parse=_optional_string
        ),
    )


def _partition_entry(
    raw: FrozenJSONValue, /
) -> str | tuple[str, ...] | _Malformed | None:
    """Read one partition-spec entry: an axis name, a tuple of them, or `None`."""
    if raw is None or (isinstance(raw, str) and type(raw) is str):
        return raw
    return _tuple_of(item=_string)(raw)


def _entry[Parsed](
    *,
    raw: frozendict[str, FrozenJSONValue],
    record: str,
    key: str,
    parse: _Parse[Parsed],
) -> Parsed:
    """Read the entry `key` of a JSON object, refusing a missing or malformed one."""
    if key not in raw:
        msg = f"The period capture's {record} record is missing {key!r}."
        raise ValueError(msg)
    parsed = parse(raw[key])
    if isinstance(parsed, _Malformed):
        msg = (
            f"The period capture's {record} record holds {key!r} at the wrong "
            f"type ({_json_type_name(raw[key])})."
        )
        raise TypeError(msg)
    return parsed


# Exact types, so a JSON `true` is never taken for an integer.
def _string(raw: FrozenJSONValue, /) -> str | _Malformed:
    return raw if isinstance(raw, str) and type(raw) is str else _WRONG


def _optional_string(raw: FrozenJSONValue, /) -> str | _Malformed | None:
    return None if raw is None else _string(raw)


def _integer(raw: FrozenJSONValue, /) -> int | _Malformed:
    return raw if isinstance(raw, int) and type(raw) is int else _WRONG


def _optional_integer(raw: FrozenJSONValue, /) -> int | _Malformed | None:
    return None if raw is None else _integer(raw)


def _boolean(raw: FrozenJSONValue, /) -> bool | _Malformed:
    return raw if isinstance(raw, bool) else _WRONG


def _log_level(raw: FrozenJSONValue, /) -> LogLevel | _Malformed:
    if (
        isinstance(raw, str)
        and type(raw) is str
        and raw in get_args(LogLevel.__value__)
    ):
        return cast("LogLevel", raw)
    return _WRONG


def _optional[Parsed](*, parse: _Parse[Parsed]) -> _Parse[Parsed | None]:
    """Read `null` as `None` and anything else with `parse`."""

    def read(raw: FrozenJSONValue, /) -> Parsed | _Malformed | None:
        return None if raw is None else parse(raw)

    return read


def _tuple_of[Item](*, item: _Parse[Item]) -> _Parse[tuple[Item, ...]]:
    """Read a JSON array whose every element `item` reads."""

    def read(raw: FrozenJSONValue, /) -> tuple[Item, ...] | _Malformed:
        if not isinstance(raw, tuple):
            return _WRONG
        items = []
        for element in raw:
            parsed = item(element)
            if isinstance(parsed, _Malformed):
                return _WRONG
            items.append(parsed)
        return tuple(items)

    return read


def _frozendict_of[Value](*, value: _Parse[Value]) -> _Parse[frozendict[str, Value]]:
    """Read a JSON object with string keys whose every value `value` reads."""

    def read(raw: FrozenJSONValue, /) -> frozendict[str, Value] | _Malformed:
        if not isinstance(raw, frozendict):
            return _WRONG
        entries = {}
        for key, entry in raw.items():
            if type(key) is not str:
                return _WRONG
            parsed = value(entry)
            if isinstance(parsed, _Malformed):
                return _WRONG
            entries[key] = parsed
        return frozendict(entries)

    return read
