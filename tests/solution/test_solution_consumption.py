"""How a model consumes a solution it built itself versus one from elsewhere.

A result the engine built in this process is consumed by reference: the model
reads the buffers it allocated. A result from anywhere else — restored from an
archive, built by a plugin, produced by another instance — is copied into
private buffers and validated exactly once, and later consumption reuses that
validated view.
"""

import gc
import os
import subprocess
import sys
import textwrap
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import jax.numpy as jnp
import numpy as np
import pytest
from pandas.testing import assert_frame_equal

import _lcm.solution.generation as generation_consumer
import lcm.model as model_module
from _lcm.persistence import solution as solution_persistence
from _lcm.solution import fingerprint as fingerprint_module
from _lcm.solution import model_authority as model_authority_module
from lcm._solver_api import entries as entries_module
from lcm.persistence import load_solution
from tests.simulation.test_nnbegm_split_workflow_parity import (
    _INITIAL,
    _PARAMS,
    _build,
)
from tests.solution.test_solution_result import _small_grid_search_inputs
from tests.test_models.deterministic.regression import get_params

_REPO_ROOT = Path(__file__).resolve().parents[2]


class _CallCount(Protocol):
    calls: int


class _Counter[**P, R]:
    """Count calls to one wrapped function while delegating to it."""

    def __init__(self, target: Callable[P, R]) -> None:
        self.calls = 0
        self._target = target

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        self.calls += 1
        return self._target(*args, **kwargs)


def _count_leaf_copies(monkeypatch: pytest.MonkeyPatch) -> _CallCount:
    """Count leaf copies in the module whose lazy entries perform them."""
    counter = _Counter(entries_module._copy_artifact_array_leaf)
    monkeypatch.setattr(entries_module, "_copy_artifact_array_leaf", counter)
    return counter


def test_public_value_reads_still_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A value handed out at the public boundary is an independent buffer."""
    model, params, _initial_conditions = _small_grid_search_inputs()
    solution = model.solve(params=params, log_level="off")
    copies = _count_leaf_copies(monkeypatch)

    first = solution.values[0]["working_life"]
    second = solution.values[0]["working_life"]

    assert copies.calls == 2
    assert first is not second


def test_simulate_with_the_owning_model_copies_no_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine consumes its own result by reference."""
    model, params, initial_conditions = _small_grid_search_inputs()
    solution = model.solve(params=params, log_level="off")
    copies = _count_leaf_copies(monkeypatch)

    model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        solution=solution,
        log_level="off",
        seed=0,
    )

    assert copies.calls == 0


def test_repeated_solves_copy_no_buffers_after_the_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Labelling a solve's outputs borrows them; only the first solve observes
    the model-owned artifact templates."""
    model, params, _initial_conditions = _small_grid_search_inputs()
    model.solve(params=params, log_level="off")
    copies = _count_leaf_copies(monkeypatch)

    model.solve(params=get_params(n_periods=2, discount_factor=0.9), log_level="off")

    assert copies.calls == 0


def test_declared_authority_is_built_once_per_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model-owned part of a solution's authority is shared by every solve
    whose grids agree, whatever the other parameters are."""
    model, params, _initial_conditions = _small_grid_search_inputs()
    builds = _Counter(model_authority_module.build_solution_authority)
    monkeypatch.setattr(model_authority_module, "build_solution_authority", builds)
    monkeypatch.setattr(generation_consumer, "build_solution_authority", builds)
    structure_walks = _Counter(fingerprint_module.fingerprint_model_structure)
    monkeypatch.setattr(model_module, "fingerprint_model_structure", structure_walks)

    model.solve(params=params, log_level="off")
    model.solve(params=get_params(n_periods=2, discount_factor=0.9), log_level="off")

    assert builds.calls == 1
    assert structure_walks.calls == 0


def test_second_simulate_on_a_restored_solution_is_a_lookup(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A foreign result is validated and materialized once; the next consumer
    of the same object reads neither the archive nor a copy."""
    model, params, initial_conditions = _small_grid_search_inputs()
    path = tmp_path / "solution.lcm"
    model.solve(params=params, log_level="off").save(path=path)
    restored = load_solution(path=path)
    first = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        solution=restored,
        log_level="off",
        seed=0,
    )
    reads = _Counter(solution_persistence._read_and_verify_leaves)
    monkeypatch.setattr(solution_persistence, "_read_and_verify_leaves", reads)
    copies = _count_leaf_copies(monkeypatch)

    second = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        solution=restored,
        log_level="off",
        seed=0,
    )

    assert reads.calls == 0
    assert copies.calls == 0
    assert_frame_equal(first.to_dataframe(), second.to_dataframe())


def test_restored_solution_replays_like_the_owned_one(tmp_path: Path) -> None:
    model, params, initial_conditions = _small_grid_search_inputs()
    path = tmp_path / "solution.lcm"
    owned = model.solve(params=params, log_level="off")
    owned.save(path=path)
    restored = load_solution(path=path)

    from_owned = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        solution=owned,
        log_level="off",
        seed=0,
    )
    from_restored = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        solution=restored,
        log_level="off",
        seed=0,
    )

    assert_frame_equal(from_owned.to_dataframe(), from_restored.to_dataframe())


def test_owned_solution_with_other_params_is_refused_before_forward() -> None:
    """Ownership does not bypass the parameter check."""
    model, params, initial_conditions = _small_grid_search_inputs()
    solution = model.solve(params=params, log_level="off")

    with pytest.raises(
        model_module.InvalidSimulationInputError,
        match="params_fingerprint does not match",
    ):
        model.simulate(
            params=get_params(n_periods=2, discount_factor=0.9),
            initial_conditions=initial_conditions,
            solution=solution,
            log_level="off",
        )


def test_dropping_an_adaptive_solution_releases_its_generated_authority() -> None:
    """Solve-generated replay authority lives and dies with its result, not
    with the model that produced it."""
    model = _build("adaptive")
    solution = model.solve(params=_PARAMS, log_level="off")
    generated = weakref.ref(solution._engine_view)
    assert generated() is not None
    assert not hasattr(model, "_solution_authorities")

    del solution
    gc.collect()

    assert generated() is None


def test_adaptive_solution_replays_after_the_model_forgets_it() -> None:
    """Replaying an adaptive solution needs nothing the model holds beside it."""
    model = _build("adaptive")
    solution = model.solve(params=_PARAMS, log_level="off")
    model.solve(params=_PARAMS, log_level="off")
    gc.collect()

    direct = model.simulate(
        params=_PARAMS,
        initial_conditions=dict(_INITIAL),
        solution=solution,
        log_level="off",
        seed=42,
    )
    automatic = model.simulate(
        params=_PARAMS,
        initial_conditions=dict(_INITIAL),
        log_level="off",
        seed=42,
    )

    assert_frame_equal(direct.to_dataframe(), automatic.to_dataframe())


def test_a_copied_result_loses_ownership_and_is_validated() -> None:
    """`dataclasses.replace` yields a result the model no longer recognizes as
    its own; it takes the validated path and still replays identically."""
    from dataclasses import replace  # noqa: PLC0415

    model, params, initial_conditions = _small_grid_search_inputs()
    owned = model.solve(params=params, log_level="off")
    copied = replace(owned)
    assert copied._engine_view is None

    from_owned = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        solution=owned,
        log_level="off",
        seed=0,
    )
    from_copy = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        solution=copied,
        log_level="off",
        seed=0,
    )

    assert_frame_equal(from_owned.to_dataframe(), from_copy.to_dataframe())
    assert jnp.array_equal(
        owned.values[0]["working_life"], copied.values[0]["working_life"]
    )


_TWO_DEVICE_COPY_SCRIPT = textwrap.dedent(
    """
    import sys

    import jax
    import jax.numpy as jnp
    import numpy as np

    from lcm._solver_api.authority import _copy_artifact_array_leaf
    from tests.test_discrete_grid_values import _PARAMS, _value_grid_model

    n_devices, out = int(sys.argv[1]), sys.argv[2]
    assert jax.device_count() == n_devices, jax.devices()

    # An eager core computes a constant output under its device's default, so
    # the result is uncommitted and lives on that device.
    for device in jax.devices():
        for committed in (False, True):
            with jax.default_device(device):
                leaf = jnp.zeros(3) + 1.0
            if committed:
                leaf = jax.device_put(leaf, device)
            copied, _ = _copy_artifact_array_leaf(
            leaf=leaf, label="leaf", array_copier=None
        )
            assert copied.sharding == leaf.sharding, (copied.sharding, leaf.sharding)
            assert copied.committed is leaf.committed
            assert copied.unsafe_buffer_pointer() != leaf.unsafe_buffer_pointer()

    values = _value_grid_model(enable_jit=False).solve(
        params=_PARAMS, log_level="off"
    ).values
    np.savez(
        out,
        **{
            f"{period}/{regime}": np.asarray(value)
            for period, by_regime in values.items()
            for regime, value in by_regime.items()
        },
    )
    print("COPY-OK")
    """
)


def _eager_values_on(*, n_devices: int, out: Path) -> dict[str, np.ndarray]:
    env = {
        **os.environ,
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={n_devices}",
        "JAX_NUM_CPU_DEVICES": str(n_devices),
        "JAX_PLATFORMS": "cpu",
    }
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _TWO_DEVICE_COPY_SCRIPT, str(n_devices), str(out)],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        env=env,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:] + result.stdout[-2000:]
    assert "COPY-OK" in result.stdout, result.stdout[-2000:]
    with np.load(out, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def test_an_owned_value_on_another_device_is_copied_onto_that_device(
    tmp_path: Path,
) -> None:
    """Reading a value an eager core left uncommitted on device 1 keeps it there.

    With two devices, co-active regimes sit on different devices, and an eager
    core's constant output is uncommitted on its regime's device. The owned copy
    handed out by `solution.values` must keep that device and commitment, and
    the values are bitwise those of one device.
    """
    reference = _eager_values_on(n_devices=1, out=tmp_path / "one.npz")
    placed = _eager_values_on(n_devices=2, out=tmp_path / "two.npz")

    assert placed.keys() == reference.keys()
    for key, expected in reference.items():
        np.testing.assert_array_equal(placed[key], expected, err_msg=key)
