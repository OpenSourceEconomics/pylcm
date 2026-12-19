"""Bind public capture requests and record the production dispatch boundary."""

import dataclasses
import enum
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import NoReturn

import jax
import jaxlib
import numpy as np
from jaxlib import (
    _hlo,  # ty: ignore[missing-module-member] - installed native API has no stub
)

from _lcm.egm.upper_envelope._exact_affine.ffi import _installed_native_directory
from _lcm.engine import Regime, placed_devices_for_ids
from _lcm.execution.execution_plan import ResolvedExecution
from _lcm.execution.output_layout import PlannedCore
from _lcm.execution.workspace_planning import compiler_memory_reservation
from _lcm.persistence.period import read_period_archive, write_period_archive
from _lcm.solution.period_capture import (
    PeriodKernelKwargs,
    _period_layouts,
    padded_next_values,
)
from _lcm.time import age_at
from _lcm.typing import (
    DataclassInstance,
    FrozenJSONValue,
    JSONValue,
    RegimeName,
    ValueTemplate,
)
from _lcm.utils.containers import freeze_json, in_message_order
from _lcm.utils.error_messages import format_messages
from _lcm.utils.logging import get_run_policy
from lcm.period_capture import PeriodCapture, PeriodCaptureRecord

_GRID_SEARCH_ROUTE = "_lcm.solution.grid_search._GridSearchPeriodKernel"

# What `plain_metadata` converts: an enum, a dataclass instance, a mapping keyed
# by name or number, a tuple, a frozenset of names or numbers, or a JSON scalar.
# The source identity of a public `PeriodCapture`, which freezes the
# `Mapping` it is given to a `frozendict`.
type SourceIdentity = frozendict[str, str]

type _Metadata = (
    enum.Enum
    | DataclassInstance
    | frozendict[str, _Metadata]
    | frozendict[int, _Metadata]
    | tuple[_Metadata, ...]
    | frozenset[str | int]
    | str
    | bool
    | int
    | float
    | None
)

#: One `name = value : type` entry of a flat MLIR attribute dictionary.
_ATTRIBUTE_ENTRY = r'[A-Za-z_][\w.$]* = [^{}\[\]"\n,]+'

#: A flat MLIR attribute dictionary of scalar entries.
_ATTRIBUTE_DICTIONARY = re.compile(
    rf"\{{{_ATTRIBUTE_ENTRY}(?:, {_ATTRIBUTE_ENTRY})*\}}"
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class CaptureContext:
    """Carry validated selection and identities through the ordinary solve chain."""

    request: PeriodCapture
    identity: frozendict[str, FrozenJSONValue]


@dataclasses.dataclass(frozen=True, kw_only=True)
class CapturedEntry:
    """Identify a durable entry without retaining its numerical inputs."""

    directory: Path
    digest: str


def prepare_period_capture(
    *,
    request: PeriodCapture,
    regimes: frozendict[RegimeName, Regime],
    execution: ResolvedExecution,
    enable_jit: bool,
    model_fingerprint: str,
    params_fingerprint: str,
) -> CaptureContext:
    """Refuse unsupported selections before solve planning or numerical dispatch."""
    validate_capture_route(
        periods=request.steps,
        regimes=regimes,
        execution=execution,
        enable_jit=enable_jit,
    )
    for name, period in request.steps:
        target = request.directory / f"{name}@{period}"
        if target.exists():
            raise FileExistsError(f"Period capture target already exists: {target}")
    return CaptureContext(
        request=request,
        identity=period_identity(
            model_fingerprint=model_fingerprint,
            params_fingerprint=params_fingerprint,
            source_identity=frozendict(request.source_identity),
            execution=execution,
        ),
    )


def validate_capture_route(
    *,
    periods: tuple[tuple[str, int], ...],
    regimes: frozendict[RegimeName, Regime],
    execution: ResolvedExecution,
    enable_jit: bool,
) -> None:
    """Admit ordinary GridSearch values without opaque continuation payloads."""
    if not enable_jit or jax.config.jax_disable_jit or execution.invariant_block_widths:
        raise ValueError(
            "Period capture requires JIT and an unblocked GridSearch route."
        )
    if any(
        regime.solution.continuation_template is not None for regime in regimes.values()
    ):
        raise ValueError("Period capture does not support continuation payloads.")
    for name, period in periods:
        if name not in regimes or period not in regimes[name].active_periods:
            raise ValueError(f"Inactive period capture target: {name}@{period}")
        regime = regimes[name]
        kernel_type = type(regime.solution.period_kernels[period])
        route = f"{kernel_type.__module__}.{kernel_type.__qualname__}"
        if route != _GRID_SEARCH_ROUTE or regime.gated_edges:
            raise ValueError("Period capture supports ordinary GridSearch values only.")


def period_identity(
    *,
    model_fingerprint: str,
    params_fingerprint: str,
    source_identity: SourceIdentity,
    execution: ResolvedExecution,
) -> frozendict[str, FrozenJSONValue]:
    """Bind mathematical identity separately from strict execution provenance."""
    source_root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for package in ("lcm", "_lcm"):
        for path in sorted((source_root / package).rglob("*.py")):
            digest.update(str(path.relative_to(source_root)).encode())
            digest.update(b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    devices = placed_devices_for_ids(
        submesh_device_ids=execution.device_ids, visible_device_ids=execution.device_ids
    )
    native_directory = _installed_native_directory()
    native_manifest = json.loads(
        (native_directory / "native-manifest.json").read_bytes()
    )
    return freeze_json(
        {
            "model": model_fingerprint,
            "parameters": params_fingerprint,
            "source": dict(source_identity),
            "installed_source_sha256": digest.hexdigest(),
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
            "x64": bool(jax.config.jax_enable_x64),
            "xla_flags": os.environ.get("XLA_FLAGS", ""),
            "matmul_precision": jax.config.jax_default_matmul_precision,
            "native_build": native_manifest["fingerprint"],
            "native_libraries": {
                name: hashlib.sha256((native_directory / name).read_bytes()).hexdigest()
                for name in native_manifest["libraries"]
            },
            "execution": plain_metadata(execution),
            "devices": [
                {
                    "id": int(device.id),
                    "kind": device.device_kind,
                    "platform": device.platform,
                    "runtime": device.client.platform_version,
                }
                for device in devices
            ],
        }
    )


def capture_public_entry(
    *,
    context: CaptureContext | None,
    regime: Regime,
    period: int,
    kernel_kwargs: PeriodKernelKwargs,
    compiled_cores: frozendict[str, PlannedCore],
    admission: frozendict[str, frozendict[str, int | None]],
    next_value_templates: frozendict[RegimeName, ValueTemplate],
) -> CapturedEntry | None:
    """Commit numerical entry inputs before the selected adapter is dispatched.

    The entry records every regime's next-period value. A regime the solve holds
    no value for is written as zeros made on the host, laid out like its
    template, so the padding never occupies the device.
    """
    if (
        context is None
        or (kernel_kwargs.regime_name, period) not in context.request.steps
    ):
        return None
    # Gated-edge values belong to the regimes declaring the edges. A target without
    # gated edges of its own never reads them, so its entry records none.
    if kernel_kwargs.next_regime_to_continuation or (
        regime.gated_edges and kernel_kwargs.next_edge_to_V_arr
    ):
        raise ValueError("Unsupported continuation or edge inputs in period capture.")
    kernel_kwargs = dataclasses.replace(
        kernel_kwargs, next_edge_to_V_arr=frozendict({})
    )
    if kernel_kwargs.selected_artifact_keys or any(
        core.donated_arguments for core in compiled_cores.values()
    ):
        raise ValueError(
            "Period capture supports values without donation or selected artifacts."
        )
    layouts = _period_layouts(
        regime=regime,
        period=period,
        kernel_kwargs=kernel_kwargs,
        compiled_cores=compiled_cores,
        next_value_templates=next_value_templates,
    )
    call_policy = get_run_policy(kernel_kwargs.logger)
    metadata = frozendict(
        {
            "identity": context.identity,
            "regime": kernel_kwargs.regime_name,
            "period": period,
            "age": age_at(ages=kernel_kwargs.ages, step=period),
            "layouts": plain_metadata(layouts),
            "widths": frozendict(
                {name: core.tile_widths for name, core in compiled_cores.items()}
            ),
            "admission": plain_metadata(admission),
            "optimized_hlo": plain_metadata(
                optimized_hlo_records(compiled_cores=compiled_cores)
            ),
            "retain_replay": kernel_kwargs.retain_replay,
            "call_policy": frozendict(
                {
                    "log_level": call_policy.log_level,
                    "runtime_checks": call_policy.runtime_checks,
                }
            ),
        }
    )
    next_values = padded_next_values(
        next_regime_to_V_arr=kernel_kwargs.next_regime_to_V_arr,
        templates=next_value_templates,
    )
    arrays = frozendict(
        {
            **{
                f"next_regime_to_V_arr/{name}": np.asarray(value)
                if isinstance(value, jax.Array)
                else np.zeros(value.shape, dtype=value.dtype)
                for name, value in next_values.items()
            },
            **{
                f"period_solution/{name}": np.asarray(array)
                for name, array in kernel_kwargs.period_solution.items()
            },
        }
    )
    directory = context.request.directory / f"{metadata['regime']}@{period}"
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir()
    digest = write_period_archive(
        path=directory / "entry.h5", metadata=metadata, arrays=arrays
    )
    return CapturedEntry(directory=directory, digest=digest)


def complete_public_capture(
    *, entry: CapturedEntry, value: jax.Array | np.ndarray, seconds: float
) -> None:
    """Append a completed reference bound to the already durable entry."""
    array = np.asarray(value)
    write_period_archive(
        path=entry.directory / "completed.h5",
        metadata=frozendict({"entry_sha256": entry.digest, "seconds": seconds}),
        arrays=frozendict(
            {
                "value": array,
                "nan": np.isnan(array),
                "positive_inf": np.isposinf(array),
                "negative_inf": np.isneginf(array),
            }
        ),
    )


def load_period_capture(*, directory: Path) -> PeriodCaptureRecord:
    """Read a public capture, distinguishing entry-only from completed evidence."""
    metadata, _arrays, digest = read_period_archive(path=directory / "entry.h5")
    reference = None
    seconds = None
    if (directory / "completed.h5").exists():
        completed, arrays, _ = read_period_archive(path=directory / "completed.h5")
        if completed.get("entry_sha256") != digest or set(arrays) != {
            "value",
            "nan",
            "positive_inf",
            "negative_inf",
        }:
            raise ValueError("Completed reference belongs to a different entry.")
        reference = arrays["value"]
        for name, func in (
            ("nan", np.isnan),
            ("positive_inf", np.isposinf),
            ("negative_inf", np.isneginf),
        ):
            if not np.array_equal(arrays[name], func(reference)):
                raise ValueError("Completed reference nonfinite masks differ.")
        seconds = completed["seconds"]
        if type(seconds) is not float or not np.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid completed reference timing.")
        reference.flags.writeable = False
    return PeriodCaptureRecord(
        metadata=metadata,
        reference=reference,
        in_context_seconds=seconds,
    )


def optimized_hlo_records(
    *, compiled_cores: frozendict[str, PlannedCore]
) -> frozendict[str, frozendict[str, str]]:
    """Require compiler evidence and identify complete optimized HLO modules."""
    options = _hlo.HloPrintOptions.canonical()
    options.canonicalize_computations = True  # noqa: IMM013 - configures a fresh XLA print-options object, a library API
    options.print_ids = False  # noqa: IMM013 - configures a fresh XLA print-options object, a library API
    options.print_large_constants = True  # noqa: IMM013 - configures a fresh XLA print-options object, a library API
    options.print_backend_config = True  # noqa: IMM013 - configures a fresh XLA print-options object, a library API
    compiled_by_core = frozendict(
        {
            name: compiled
            for name, core in compiled_cores.items()
            if isinstance(compiled := core.compiled, jax.stages.Compiled)
        }
    )
    if len(compiled_by_core) != len(compiled_cores):
        raise TypeError("Period capture requires a compiled JAX executable.")
    executables = frozendict(
        {
            name: executable
            for name, compiled in compiled_by_core.items()
            if (executable := compiled.runtime_executable()) is not None
        }
    )
    refusals = tuple(
        refusal
        for name in in_message_order(compiled_by_core)
        if (
            refusal := f"Core {name!r} exposes no runtime executable."
            if name not in executables
            else _gpu_capture_refusal(
                name=name,
                compiled=compiled_by_core[name],
                tile_widths=compiled_cores[name].tile_widths,
            )
            if any(
                device.platform == "gpu" for device in executables[name].local_devices()
            )
            else None
        )
        is not None
    )
    if refusals:
        raise ValueError(format_messages(refusals))
    canonical_by_core = frozendict(
        {
            name: _canonicalize_optimized_hlo(
                "\n".join(
                    module.to_string(options) for module in executable.hlo_modules()
                )
            )
            for name, executable in executables.items()
        }
    )
    empty = tuple(
        f"Core {name!r} exposes no optimized HLO."
        for name in in_message_order(canonical_by_core)
        if not canonical_by_core[name]
    )
    if empty:
        raise ValueError(format_messages(empty))
    return frozendict(
        {
            name: frozendict(
                {
                    "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
                    "text": canonical,
                }
            )
            for name, canonical in canonical_by_core.items()
        }
    )


def _gpu_capture_refusal(
    *, name: str, compiled: jax.stages.Compiled, tile_widths: frozendict[str, int]
) -> str | None:
    """Name why a GPU executable's compiler evidence is unusable, if it is."""
    if not any(
        isinstance(leaf, jax.ShapeDtypeStruct)
        and math.prod(leaf.shape) > 0
        and jax.dtypes.issubdtype(leaf.dtype, np.number)
        for leaf in jax.tree.leaves(compiled.out_info)
    ):
        return (
            f"Core {name!r}: GPU period capture/replay requires a nonempty "
            "numeric output."
        )
    analysis = compiled.memory_analysis()
    assignment = getattr(analysis, "serialized_buffer_assignment_proto", None)
    if not isinstance(assignment, bytes) or not assignment:
        return (
            f"Core {name!r}: GPU memory_analysis."
            "serialized_buffer_assignment_proto is unavailable. Public "
            "period capture/replay requires actual buffer-assignment "
            "metadata. Start a fresh process with "
            "JAX_ENABLE_COMPILATION_CACHE=false and retain compiler "
            "debug/HLO metadata. Cache-off does not guarantee that the "
            "runtime exposes this metadata."
        )
    memory = compiler_memory_reservation(compiled=compiled, widths=tile_widths)
    if any(record.output_bytes == 0 for record in memory.records):
        return (
            f"Core {name!r}: unsupported GPU output layout; every compiler "
            "memory record must report positive output allocation."
        )
    if any(record.peak_bytes == 0 for record in memory.records):
        return (
            f"Core {name!r}: compiler memory metadata is unavailable or "
            "inconsistent for a nonempty output. Start a fresh process with "
            "JAX_ENABLE_COMPILATION_CACHE=false and retain compiler "
            "debug/HLO metadata."
        )
    return None


class _BackendJsonNumber(str):
    """Retain a JSON numeric token without rounding or changing its spelling."""

    __slots__ = ()


def _backend_json_object(
    pairs: list[tuple[str, JSONValue]],  # noqa: IMM001 - JSON: the pair list `json.loads` hands its object hook
) -> frozendict[str, JSONValue]:
    """Reject ambiguous members, including differently escaped duplicate keys."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate backend JSON member: {key!r}")
        result[key] = value
    return frozendict(result)


def _reject_backend_json_constant(value: str) -> NoReturn:
    """Refuse constants outside the JSON grammar."""
    raise ValueError(f"Nonstandard backend JSON constant: {value}")


def _encode_backend_json(value: JSONValue) -> str:
    """Order members while retaining numeric tokens and array order."""
    if isinstance(value, _BackendJsonNumber):
        return str(value)
    if isinstance(value, frozendict):
        members = (
            f"{json.dumps(key)}:{_encode_backend_json(value[key])}"
            for key in sorted(value)
        )
        return "{" + ",".join(members) + "}"
    if isinstance(value, list):
        return "[" + ",".join(_encode_backend_json(item) for item in value) + "]"
    return json.dumps(value)


def _canonicalize_optimized_hlo(text: str) -> str:
    """Normalize backend JSON ordering without discarding configuration values.

    XLA can reorder JSON members when deserializing the same executable. Skip
    quoted HLO strings when finding configuration fields, and retain everything
    outside their JSON values except insignificant trailing whitespace.

    Some custom calls (Cholesky, eigendecomposition, triangular solve) print an
    MLIR attribute dictionary such as `{uplo = 76 : ui8}` instead of JSON. MLIR
    sorts dictionary attributes by name, so that text is canonical as printed and
    is retained verbatim.
    """
    decoder = json.JSONDecoder(
        parse_int=_BackendJsonNumber,
        parse_float=_BackendJsonNumber,
        parse_constant=_reject_backend_json_constant,
        object_pairs_hook=_backend_json_object,
    )
    pieces = []
    cursor = 0
    for match in re.finditer(r'"(?:\\.|[^"\\])*"|backend_config=', text):
        if match.group() != "backend_config=" or match.start() < cursor:
            continue
        attribute = _ATTRIBUTE_DICTIONARY.match(text, match.end())
        if attribute is None:
            value, end = decoder.raw_decode(text, match.end())
            encoded = _encode_backend_json(value)
        else:
            end = attribute.end()
            encoded = attribute.group()
        boundary = end
        while boundary < len(text) and text[boundary] in " \t":
            boundary += 1
        if boundary < len(text) and text[boundary] not in ",\n\r":
            raise ValueError("Malformed backend JSON boundary in optimized HLO.")
        pieces.append(text[cursor : match.end()])
        pieces.append(encoded)
        cursor = end
    pieces.append(text[cursor:])
    return "\n".join(line.rstrip() for line in "".join(pieces).splitlines()).rstrip()


def plain_metadata(value: _Metadata) -> FrozenJSONValue:
    """Convert known metadata containers into non-executable frozen JSON values."""
    if isinstance(value, enum.Enum):
        return plain_metadata(value.value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return frozendict(
            {
                field.name: plain_metadata(getattr(value, field.name))
                for field in dataclasses.fields(value)
            }
        )
    if isinstance(value, frozendict):
        return frozendict(
            {str(key): plain_metadata(item) for key, item in value.items()}
        )
    if isinstance(value, (tuple, frozenset)):
        items = sorted(value) if isinstance(value, frozenset) else value
        return tuple(plain_metadata(item) for item in items)
    if not isinstance(value, type) and (
        value is None or type(value) in (str, bool, int, float)
    ):
        return value
    raise TypeError(f"Unsupported period metadata type: {type(value).__name__}")
