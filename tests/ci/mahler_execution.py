"""Configure the heavy Mahler GPU workload from measured runner capacity."""

import csv
import ctypes
import json
import os
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NotRequired, Protocol
from uuid import UUID

import jax
from typing_extensions import TypedDict

from _lcm.typing import JSONValue
from lcm import ExecutionConfig, Model
from lcm.solvers import GridSearch
from lcm_examples.mahler_yum_2024 import create_model


class _DeviceMetadata(Protocol):
    """Selected-device identity and raw allocator counters."""

    @property
    def id(self) -> int: ...
    @property
    def local_hardware_id(self) -> int: ...
    @property
    def platform(self) -> str: ...
    @property
    def device_kind(self) -> str: ...
    def memory_stats(self) -> Mapping[str, JSONValue] | None: ...


class _DeviceObservation(TypedDict, closed=True):
    id: int
    local_hardware_id: int
    platform: str
    device_kind: str
    observed_at: str
    memory_stats: NotRequired[Mapping[str, JSONValue] | None]
    uuid: NotRequired[str]
    physical_total_bytes: NotRequired[int]
    physical_free_bytes: NotRequired[int]
    allocator_limit_bytes: NotRequired[int]
    allocator_used_bytes: NotRequired[int]


class _NvidiaObservation(TypedDict, closed=True):
    command: list[str]
    observed_at: str
    stdout: NotRequired[str]
    stderr: NotRequired[str]
    returncode: NotRequired[int]


class _CapacityReceipt(TypedDict, closed=True):
    status: Literal["collecting", "accepted", "refused"]
    started_at: str
    formula: str
    headroom_divisor: int
    units: dict[str, str]
    environment: dict[str, str | None]
    precision: Literal["32", "64"]
    devices: list[_DeviceObservation]
    finished_at: NotRequired[str]
    error: NotRequired[str]
    budget_bytes: NotRequired[int | Literal["device"] | None]
    nvidia_smi: NotRequired[_NvidiaObservation]


def create_mahler_gpu_model(*, report_path: Path) -> Model:
    """Build the `GridSearch` workload on one explicitly selected addressable GPU.

    The configuration fixes the `cell` width, an axis only `GridSearch` tiles.
    """
    config = create_mahler_execution_config(
        devices=tuple(jax.local_devices()[:1]), report_path=report_path
    )
    return create_model(execution_config=config, solver=GridSearch())


def create_mahler_execution_config(
    *, devices: tuple[_DeviceMetadata, ...], report_path: Path
) -> ExecutionConfig:
    """Record selected-device capacity and reserve half its available headroom.

    The half factor is this workload's configuration policy. Compiler admission
    accounts for represented storage and retained residency; additional runtime
    allocations still require headroom and measured acceptance.
    """
    observations: list[_DeviceObservation] = []
    receipt: _CapacityReceipt = {
        "status": "collecting",
        "started_at": _timestamp(),
        "formula": (
            "min(physical_free_bytes, "
            "allocator_limit_bytes - allocator_used_bytes) // 2"
        ),
        "headroom_divisor": 2,
        "units": {
            "nvidia_smi_memory": "MiB",
            "jax_memory_stats": "bytes",
            "budget": "bytes",
        },
        "environment": {
            name: os.environ.get(name)
            for name in (
                "CUDA_VISIBLE_DEVICES",
                "JAX_CUDA_VISIBLE_DEVICES",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_MEM_FRACTION",
            )
        },
        "precision": "64" if jax.config.x64_enabled else "32",
        "devices": observations,
    }
    try:
        config = _configure_observed_devices(
            devices=devices, observations=observations, receipt=receipt
        )
    except Exception as error:
        receipt.update(status="refused", error=f"{type(error).__name__}: {error}")
        raise ValueError(
            f"Cannot configure the Mahler GPU workload: {error}"
        ) from error
    else:
        receipt.update(status="accepted", budget_bytes=config.device_memory_bytes)
        return config
    finally:
        receipt["finished_at"] = _timestamp()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = report_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(report_path)


def _configure_observed_devices(
    *,
    devices: tuple[_DeviceMetadata, ...],
    observations: list[_DeviceObservation],
    receipt: _CapacityReceipt,
) -> ExecutionConfig:
    """Collect selected observations and apply the workload's headroom policy."""
    if not devices:
        raise ValueError("The workload must select at least one GPU.")
    for device in devices:
        observation: _DeviceObservation = {
            "id": device.id,
            "local_hardware_id": device.local_hardware_id,
            "platform": device.platform,
            "device_kind": device.device_kind,
            "observed_at": _timestamp(),
        }
        observations.append(observation)
        observation["memory_stats"] = device.memory_stats()
    rows = _read_nvidia_metadata(receipt=receipt)
    driver = _load_cuda_driver()
    remaining = []
    selected_ids = []
    selected_uuids = []
    for observation in observations:
        device_id, uuid, available = _available_device_bytes(
            observation=observation, rows=rows, driver=driver
        )
        if device_id in selected_ids or uuid in selected_uuids:
            raise ValueError("Selected GPU ids and UUIDs must be distinct.")
        selected_ids.append(device_id)
        selected_uuids.append(uuid)
        remaining.append(available)
    budget = min(remaining) // 2
    if budget <= 0:
        raise ValueError("Measured headroom yields no positive workload budget.")
    return ExecutionConfig(
        devices=tuple(selected_ids),
        axis_widths={"action_product": 64, "cell": 4096},
        device_memory_bytes=budget,
    )


def _available_device_bytes(
    *, observation: _DeviceObservation, rows: list[list[str]], driver: ctypes.CDLL
) -> tuple[int, str, int]:
    """Match one selected UUID and validate its independent capacity limits."""
    device_id = _nonnegative_integer(value=observation["id"], name="JAX id")
    ordinal = _nonnegative_integer(
        value=observation["local_hardware_id"], name="CUDA ordinal"
    )
    if observation["platform"] != "gpu":
        raise ValueError("The workload must select CUDA GPU devices.")
    uuid = _get_cuda_uuid(driver=driver, ordinal=ordinal)
    observation["uuid"] = uuid
    matched = [row for row in rows if row and row[0].strip() == uuid]
    if len(matched) != 1 or len(matched[0]) != 5:
        raise ValueError(f"Expected one complete NVIDIA record for {uuid}.")
    physical = matched[0]
    total = _mib_bytes(value=physical[3], name="physical total")
    free = _mib_bytes(value=physical[4], name="physical free")
    if free > total:
        raise ValueError(f"Physical free memory exceeds total for {uuid}.")
    stats = observation["memory_stats"]
    if not isinstance(stats, dict):
        raise TypeError(f"Missing JAX allocator statistics for {uuid}.")
    limit = _nonnegative_integer(value=stats.get("bytes_limit"), name="allocator limit")
    used = _nonnegative_integer(value=stats.get("bytes_in_use"), name="allocator use")
    if used > limit:
        raise ValueError(f"Allocator use exceeds its limit for {uuid}.")
    observation.update(
        physical_total_bytes=total,
        physical_free_bytes=free,
        allocator_limit_bytes=limit,
        allocator_used_bytes=used,
    )
    return device_id, uuid, min(free, limit - used)


def _timestamp() -> str:
    """Return the UTC observation time."""
    return datetime.now(UTC).isoformat()


def _read_nvidia_metadata(*, receipt: _CapacityReceipt) -> list[list[str]]:
    """Preserve the physical memory query before interpreting selected rows."""
    command = [
        "nvidia-smi",
        "--query-gpu=uuid,name,driver_version,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    observation: _NvidiaObservation = {"command": command, "observed_at": _timestamp()}
    receipt["nvidia_smi"] = observation
    result = subprocess.run(  # noqa: S603
        command, capture_output=True, text=True, timeout=10, check=False
    )
    observation.update(
        stdout=result.stdout, stderr=result.stderr, returncode=result.returncode
    )
    if result.returncode:
        raise ValueError(f"NVIDIA memory query failed with status {result.returncode}.")
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def _load_cuda_driver() -> ctypes.CDLL:
    """Use CUDA's own visibility mapping for ordinal-to-UUID identification."""
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuInit.restype = ctypes.c_int
    driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    driver.cuDeviceGet.restype = ctypes.c_int
    driver.cuDeviceGetUuid_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
    driver.cuDeviceGetUuid_v2.restype = ctypes.c_int
    result = driver.cuInit(0)
    if result:
        raise ValueError(f"CUDA initialization for device identity failed: {result}.")
    return driver


def _get_cuda_uuid(*, driver: ctypes.CDLL, ordinal: int) -> str:
    """Resolve a JAX CUDA ordinal through its driver handle and 16-byte UUID."""
    handle = ctypes.c_int()
    result = driver.cuDeviceGet(ctypes.byref(handle), ordinal)
    if result:
        raise ValueError(f"CUDA ordinal {ordinal} has no device handle: {result}.")
    raw_uuid = (ctypes.c_ubyte * 16)()
    result = driver.cuDeviceGetUuid_v2(ctypes.byref(raw_uuid), handle.value)
    if result:
        raise ValueError(f"CUDA UUID query failed for ordinal {ordinal}: {result}.")
    return f"GPU-{UUID(bytes=bytes(raw_uuid))}"


def _nonnegative_integer[Value](*, value: Value, name: str) -> int:
    """Require a complete integral memory count or device identifier."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}.")
    return value


def _mib_bytes(*, value: str, name: str) -> int:
    """Convert NVIDIA's integral MiB observation to bytes."""
    return _nonnegative_integer(value=int(value), name=name) * 2**20
