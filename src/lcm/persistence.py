"""User-facing snapshot dataclasses, snapshot loader, and solution save/load.

Debug snapshots keep their separate reproduction format. Durable solutions use
a versioned archive of labelled metadata and independently addressable
numerical payloads.

"""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cloudpickle
import jax

from _lcm.persistence.io import (
    SNAPSHOT_FORMAT_VERSION,
    _get_platform,
    _load_h5,
)
from _lcm.persistence.solution import load_solution_archive, save_solution_archive
from _lcm.solution import period_replay as _period_replay
from _lcm.solution.period_replay import PeriodReplay, replay_period
from _lcm.solution.public_period_capture import load_period_capture
from _lcm.typing import InitialConditions, PeriodToRegimeToVArr, SolutionResultBoundary
from lcm.model import Model
from lcm.period_capture import CapturedPeriodReplay, PeriodCapture, PeriodCaptureRecord
from lcm.result import SimulationResult
from lcm.solver_api import SolutionResult
from lcm.typing import UserParams


def replay_period_on_recorded_layout(
    *, directory: Path, devices: Sequence[jax.Device]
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
    return _period_replay.replay_period_on_recorded_layout(
        directory=directory, devices=tuple(devices)
    )


__all__ = [
    "CapturedPeriodReplay",
    "PeriodCapture",
    "PeriodCaptureRecord",
    "PeriodReplay",
    "SimulateSnapshot",
    "SolveSnapshot",
    "load_legacy_solution",
    "load_period_capture",
    "load_snapshot",
    "load_solution",
    "replay_period",
    "replay_period_on_recorded_layout",
    "save_solution",
]


# A field a debug snapshot pickles.
type _PickledField = Model | UserParams | InitialConditions | SimulationResult | None


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SolveSnapshot:
    """Snapshot of a solve run for offline reconstruction."""

    model: Model | None
    """The Model instance."""

    params: UserParams | None
    """User parameters passed to solve."""

    step_to_regime_to_V_arr: PeriodToRegimeToVArr | None
    """Immutable mapping of steps to regime value function arrays."""

    platform: str
    """Platform string, e.g. `"x86_64-Linux"`."""


@dataclass(frozen=True)
class SimulateSnapshot:
    """Snapshot of a simulate run for offline reconstruction."""

    model: Model | None
    """The Model instance."""

    params: UserParams | None
    """User parameters passed to simulate."""

    initial_conditions: InitialConditions | None
    """Immutable mapping of state names and `"regime_id"` to canonical-dtype arrays."""

    step_to_regime_to_V_arr: PeriodToRegimeToVArr | None
    """Immutable mapping of steps to regime value function arrays."""

    result: SimulationResult | None
    """SimulationResult object."""

    platform: str
    """Platform string, e.g. `"x86_64-Linux"`."""


# keyword-only-exempt: primary-argument=path
def load_snapshot(
    path: Path, *, exclude: Sequence[str] = ()
) -> SolveSnapshot | SimulateSnapshot:
    """Load a debug snapshot directory from disk.

    Args:
        path: Path to the snapshot directory (e.g. `solve_snapshot_001/`).
        exclude: Field names to skip loading
            (e.g. `["step_to_regime_to_V_arr"]` to save memory).
            Excluded fields are set to `None`.

    Returns:
        A `SolveSnapshot` or `SimulateSnapshot`.

    Raises:
        ValueError: If the snapshot was written in another format.

    """
    path = Path(path)

    with (path / "metadata.json").open(encoding="utf-8") as fh:
        metadata = json.load(fh)
    version = metadata.get("format_version")
    if version != SNAPSHOT_FORMAT_VERSION:
        msg = (
            f"The snapshot in {path} was written in another format ({version!r}; "
            f"this version reads {SNAPSHOT_FORMAT_VERSION}). Load it in the "
            "environment recorded beside it, as its REPRODUCE.md describes."
        )
        raise ValueError(msg)

    snapshot_type = metadata["snapshot_type"]
    current_platform = _get_platform()
    saved_platform = metadata["platform"]
    if saved_platform != current_platform:
        logger.warning(
            "Snapshot created on %s but loading on %s — environment may not match",
            saved_platform,
            current_platform,
        )

    fields = metadata["fields"]

    # Load pickle fields; an excluded or absent field stays `None`.
    pickled: dict[str, _PickledField] = {}
    for field_name in fields:
        pkl_path = path / f"{field_name}.pkl"
        if field_name not in exclude and pkl_path.exists():
            with pkl_path.open("rb") as fh:
                pickled[field_name] = cloudpickle.load(fh)
    # Each pickle holds the value its field name declares.
    model = cast("Model | None", pickled.get("model"))
    params = cast("UserParams | None", pickled.get("params"))

    # Load step_to_regime_to_V_arr from HDF5 if not excluded
    values: PeriodToRegimeToVArr | None = None
    h5_path = path / "arrays.h5"
    if h5_path.exists() and "step_to_regime_to_V_arr" not in exclude:
        values = _load_h5(h5_path)
    elif "step_to_regime_to_V_arr" not in exclude:
        logger.warning(
            "arrays.h5 not found in %s; step_to_regime_to_V_arr set to None",
            path,
        )

    if snapshot_type == "solve":
        return SolveSnapshot(
            model=model,
            params=params,
            step_to_regime_to_V_arr=values,
            platform=saved_platform,
        )
    if snapshot_type == "simulate":
        return SimulateSnapshot(
            model=model,
            params=params,
            initial_conditions=cast(
                "InitialConditions | None", pickled.get("initial_conditions")
            ),
            step_to_regime_to_V_arr=values,
            result=cast("SimulationResult | None", pickled.get("result")),
            platform=saved_platform,
        )
    msg = f"Unknown snapshot_type: {snapshot_type!r}"
    raise ValueError(msg)


def save_solution(
    *,
    solution: SolutionResultBoundary,
    path: Path,
) -> Path:
    """Atomically persist a complete labelled solution.

    Args:
        solution: Complete result returned by :meth:`lcm.Model.solve`.
        path: Destination archive path.

    Returns:
        The path where the object was saved.

    Raises:
        FileNotFoundError: If the parent directory does not exist.

    """
    return save_solution_archive(solution=solution, path=path)


def load_solution(
    *,
    path: Path,
    verify_checksums: bool = False,
) -> SolutionResult:
    """Load a complete solution lazily from a versioned archive.

    Args:
        path: Archive path.
        verify_checksums: Whether to verify every payload eagerly while keeping
            entries unloaded. Individual entries are always verified when
            materialized.

    Returns:
        A complete result whose value and artifact entries load independently.

    """
    return load_solution_archive(path=path, verify_checksums=verify_checksums)


def load_legacy_solution(*, path: Path) -> PeriodToRegimeToVArr:
    """Load a pre-schema value-only HDF5 file for explicit migration.

    Legacy files carry no model fingerprint, artifact schemas, omissions, or
    checksums and cannot authenticate a complete replay result.

    Args:
        path: Legacy HDF5 file path.

    Returns:
        The immutable period/regime value mapping stored in the legacy file.

    """
    return _load_h5(path)
