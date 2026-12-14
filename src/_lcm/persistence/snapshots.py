"""Snapshot writers for solve and simulate runs."""

import copy
from pathlib import Path

from _lcm.persistence.io import (
    _enforce_retention,
    _next_counter,
    _save_h5,
    _save_pkl,
    _write_environment_files,
    _write_metadata,
)
from _lcm.solution.contract import SolvedValues
from _lcm.typing import InitialConditions, PeriodToRegimeToVArr
from lcm.model import Model
from lcm.result import SimulationResult
from lcm.typing import UserParams


def _save_solve_snapshot(
    *,
    model: Model,
    params: UserParams,
    period_to_regime_to_V_arr: PeriodToRegimeToVArr | SolvedValues,
    log_path: Path,
    log_keep_n_latest: int,
) -> Path:
    """Save a solve snapshot directory to disk.

    Args:
        model: The Model instance.
        params: User parameters passed to solve.
        period_to_regime_to_V_arr: Value function arrays from solve.
        log_path: Parent directory for snapshot directories.
        log_keep_n_latest: Maximum number of snapshots to retain.

    Returns:
        Path to the created snapshot directory.

    """
    log_path.mkdir(parents=True, exist_ok=True)
    counter = _next_counter(parent_path=log_path, prefix="solve_snapshot")
    snap_dir = log_path / f"solve_snapshot_{counter:03d}"
    snap_dir.mkdir()

    _save_pkl(path=snap_dir / "model.pkl", obj=model)
    _save_pkl(path=snap_dir / "params.pkl", obj=params)
    _save_h5(
        path=snap_dir / "arrays.h5", period_to_regime_to_V_arr=period_to_regime_to_V_arr
    )
    _write_metadata(
        snap_dir=snap_dir, snapshot_type="solve", fields=["model", "params"]
    )
    _write_environment_files(snap_dir)

    _enforce_retention(
        parent_path=log_path, prefix="solve_snapshot", keep_n_latest=log_keep_n_latest
    )
    return snap_dir


def _save_simulate_snapshot(
    *,
    model: Model,
    params: UserParams,
    initial_conditions: InitialConditions,
    period_to_regime_to_V_arr: PeriodToRegimeToVArr,
    result: SimulationResult,
    log_path: Path,
    log_keep_n_latest: int,
) -> Path:
    """Save a simulate snapshot directory to disk.

    Args:
        model: The Model instance.
        params: User parameters passed to simulate.
        initial_conditions: Mapping of state names and "regime_id" to arrays.
        period_to_regime_to_V_arr: Value function arrays.
        result: SimulationResult object.
        log_path: Parent directory for snapshot directories.
        log_keep_n_latest: Maximum number of snapshots to retain.

    Returns:
        Path to the created snapshot directory.

    """
    prefix = "simulate_snapshot"
    log_path.mkdir(parents=True, exist_ok=True)
    counter = _next_counter(parent_path=log_path, prefix=prefix)
    snap_dir = log_path / f"{prefix}_{counter:03d}"
    snap_dir.mkdir()

    _save_pkl(path=snap_dir / "model.pkl", obj=model)
    _save_pkl(path=snap_dir / "params.pkl", obj=params)
    _save_pkl(path=snap_dir / "initial_conditions.pkl", obj=initial_conditions)
    _save_pkl(
        path=snap_dir / "result.pkl",
        obj=_strip_V_arr_from_result(result=result, model=model),
    )
    _save_h5(
        path=snap_dir / "arrays.h5", period_to_regime_to_V_arr=period_to_regime_to_V_arr
    )
    _write_metadata(
        snap_dir=snap_dir,
        snapshot_type="simulate",
        fields=["model", "params", "initial_conditions", "result"],
    )
    _write_environment_files(snap_dir)

    _enforce_retention(
        parent_path=log_path, prefix=prefix, keep_n_latest=log_keep_n_latest
    )
    return snap_dir


def _strip_V_arr_from_result(
    *, result: SimulationResult, model: Model
) -> SimulationResult:
    """Create a copy of result with value arrays and compiled callables stripped.

    `step_to_regime_to_V_arr` is dropped to avoid storing it both in the
    pickle and in the HDF5 file. `_regimes` is overwritten with the
    model's canonical `_regimes`, so call-local runtime executors and their
    compiled programs cannot enter the pickle. The canonical regimes carry
    the same metadata and cloud-pickle cleanly (model.pkl uses the same set).
    The consumed solution is dropped
    too: its value arrays are the ones already in the HDF5 file, and a
    solution read back from an archive holds lazy entries and a cache lock
    that cannot be pickled.
    """
    stripped = copy.copy(result)
    object.__setattr__(stripped, "_step_to_regime_to_V_arr", frozendict({}))
    object.__setattr__(stripped, "_regimes", model._regimes)  # noqa: SLF001
    object.__setattr__(stripped, "_solution", None)
    return stripped
