"""The engine package has no import-order cycles.

`_lcm.typing` imports type aliases from `lcm.typing`, and reaching
`lcm.typing` boots the public `lcm` package. When an `_lcm` submodule is
imported before `lcm` (as the benchmark suite does via `lcm_examples`),
that boot must not cycle back into a half-initialized `_lcm.typing`.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

import lcm
import lcm.consumption_savings_regime
import lcm.regime
import lcm.solver_api
import lcm.solvers
from lcm.consumption_savings_regime import (
    ConsumptionSavingsRegime,
    LiquidMargin,
    NestedConsumptionSavingsRegime,
)


def test_engine_submodule_imports_without_lcm_first() -> None:
    """An `_lcm` engine submodule imports cleanly in a fresh interpreter.

    Importing `_lcm.utils.dispatchers` as the first pylcm import — with no
    prior `import lcm` — must not raise a circular-import `ImportError`.
    """
    result = subprocess.run(
        [sys.executable, "-c", "import _lcm.utils.dispatchers"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "first",
    [
        "_lcm.simulation.initial_conditions",
        "_lcm.simulation.current_iid_entry",
        "_lcm.simulation.current_iid_overrides",
    ],
)
def test_current_entry_modules_import_before_the_public_model(*, first: str) -> None:
    """Each entry module can be the first pylcm import in a fresh interpreter."""
    modules = (
        first,
        "_lcm.simulation.initial_conditions",
        "_lcm.simulation.current_iid_entry",
        "_lcm.simulation.current_iid_overrides",
        "lcm.model",
    )
    result = subprocess.run(  # noqa: S603
        [  # noqa: S607
            "pixi",
            "run",
            "--frozen",
            "--no-install",
            "--manifest-path",
            os.environ["PIXI_PROJECT_MANIFEST"],
            "--environment",
            os.environ["PIXI_ENVIRONMENT_NAME"],
            "python",
            "-c",
            (
                "import importlib; "
                f"[importlib.import_module(name) for name in {modules!r}]"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_every_public_name_is_bound() -> None:
    """Every name `lcm.__all__` advertises resolves, so `from lcm import *` works.

    A name left in `__all__` after its implementation is dropped turns a star
    import into an `AttributeError`, and the failure names only the first
    casualty rather than the list.
    """
    unbound = [name for name in lcm.__all__ if not hasattr(lcm, name)]
    assert unbound == []


def test_every_solver_api_public_name_is_bound() -> None:
    """Every name advertised by the public solver boundary resolves."""
    unbound = [
        name for name in lcm.solver_api.__all__ if not hasattr(lcm.solver_api, name)
    ]

    assert unbound == []


def test_solver_names_live_only_in_the_solvers_module() -> None:
    """Solver declarations are published under `lcm.solvers`, not `lcm`."""
    solver_names = set(lcm.solvers.__all__)

    assert solver_names.isdisjoint(lcm.__all__)
    assert [name for name in solver_names if hasattr(lcm, name)] == []
    assert [name for name in solver_names if hasattr(lcm.regime, name)] == []
    assert [
        name for name in solver_names if hasattr(lcm.consumption_savings_regime, name)
    ] == []


def test_consumption_savings_declarations_share_their_own_module() -> None:
    """Specialized regime declarations are importable from their named module."""
    assert lcm.ConsumptionSavingsRegime is ConsumptionSavingsRegime
    assert lcm.NestedConsumptionSavingsRegime is NestedConsumptionSavingsRegime
    assert lcm.LiquidMargin is LiquidMargin


def test_joint_transition_is_exported_from_lcm() -> None:
    """`JointTransition` is available from the package's public namespace."""
    assert lcm.JointTransition.__name__ == "JointTransition"


def test_euler_gamma_is_public_and_equals_numpy_constant() -> None:
    """`lcm.EULER_GAMMA` is advertised and is the Euler-Mascheroni constant.

    Users add `scale * EULER_GAMMA` to utility to turn pylcm's mean-zero EV1
    taste shocks into location-0 shocks, so the value must be exactly the
    float64 literal NumPy publishes.
    """
    assert "EULER_GAMMA" in lcm.__all__
    assert np.euler_gamma == lcm.EULER_GAMMA
    assert lcm.EULER_GAMMA == 0.5772156649015329


def test_model_import_keeps_runtime_type_checking_decoratable() -> None:
    """NumPy host-array hints must resolve before JAX callables are decorated."""
    # Execute only the fixed import probe in the already active Pixi environment.
    result = subprocess.run(  # noqa: S603
        [  # noqa: S607
            "pixi",
            "run",
            "--frozen",
            "--no-install",
            "--manifest-path",
            os.environ["PIXI_PROJECT_MANIFEST"],
            "--environment",
            os.environ["PIXI_ENVIRONMENT_NAME"],
            "python",
            "-c",
            (
                "import warnings; "
                "from beartype.roar import BeartypeClawDecorWarning; "
                "warnings.simplefilter('error', BeartypeClawDecorWarning); "
                "import lcm.model"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_importing_lcm_leaves_gpu_preallocation_to_jax() -> None:
    """`import lcm` does not turn off JAX's GPU preallocation behind the user's back.

    The default device-memory budget is derived from the preallocated pool, and
    refuses an on-demand one.
    """
    environment = {
        key: value
        for key, value in os.environ.items()
        if key != "XLA_PYTHON_CLIENT_PREALLOCATE"
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, lcm; print(os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'))",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "None"


def test_importing_the_mahler_yum_example_builds_no_model() -> None:
    """The example's module-level model is built on first access, not at import.

    Building a `Model` resolves its execution config, which a device-default
    budget may refuse; an import must not be where that happens.
    """
    import lcm_examples.mahler_yum_2024 as mahler_yum  # noqa: PLC0415

    assert "MAHLER_YUM_MODEL" not in vars(mahler_yum)
