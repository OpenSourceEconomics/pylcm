"""Durable model fingerprints of every in-tree model are pinned to a checked-in table.

The digest covers the arrays a model fixes at build, and their dtype follows the
working float format, so the table records one row per format and each test reads
the row of the format the session runs under. What it never covers is execution
policy: two models differing only in ExecutionConfig widths are the same model.

The table binds the current Solver API identity, the dated `Model(edges=...)`
declarations, transition laws included, and the installed jax, jaxlib and numpy
versions, which seal every native numerical callable a model captures; regenerate
it deliberately whenever a model's declaration changes or the lock moves one of
those packages.
"""

import json
from pathlib import Path

import jax
import pytest

from lcm import ExecutionConfig
from lcm_examples import collective_household
from lcm_examples.collective_regimes import get_dissolution_model
from tests.hash_seed import run_with_hash_seed
from tests.test_models import (
    ds_app2_housing,
    n_nbegm_toy,
    nbegm_ride_along_toy,
    nbegm_stochastic_node_toy,
    negm_kinked_toy,
)
from tests.test_models.processes import get_multi_regime_model

_FIXTURE = Path(__file__).parents[1] / "data" / "fingerprints_slice4_base.json"

_MODELS = {
    "multi_regime_normal": lambda: get_multi_regime_model(
        n_periods=6, distribution_type="normal"
    ),
    "dissolution": get_dissolution_model,
    "marriage_market": collective_household.get_model,
    "ds_app2_housing": lambda: ds_app2_housing.build_model(n_grid=8),
    "negm_kinked_toy": negm_kinked_toy.build_model,
    "n_nbegm_toy": lambda: n_nbegm_toy.build_model(variant="n_nbegm"),
    "nbegm_ride_along_toy": nbegm_ride_along_toy.build_model,
    "nbegm_stochastic_node_toy": nbegm_stochastic_node_toy.build_model,
}


def _precision_key() -> str:
    """Return the working float format the current session builds arrays in."""
    return "64" if jax.config.jax_enable_x64 else "32"


def _pinned() -> dict[str, str]:
    return json.loads(_FIXTURE.read_text())[_precision_key()]


# Model-builder pairs differing only in a solver's declared execution width.
_POLICY_VARIANTS = {
    "nbegm_stochastic_node_width": (
        lambda: nbegm_stochastic_node_toy.build_model(variant="nbegm"),
        lambda: nbegm_stochastic_node_toy.build_model(
            variant="nbegm",
            execution_config=ExecutionConfig(axis_widths={"stochastic_node": 2}),
        ),
    ),
}


@pytest.mark.parametrize("key", sorted(_POLICY_VARIANTS))
def test_fingerprint_is_invariant_to_a_solvers_execution_policy(key: str) -> None:
    """ExecutionConfig widths do not change the model's durable fingerprint."""
    reference, varied = _POLICY_VARIANTS[key]

    assert (
        varied()._model_structure_fingerprint
        == reference()._model_structure_fingerprint
    )


@pytest.mark.parametrize("key", sorted(_MODELS))
def test_model_fingerprint_matches_its_pin(key: str) -> None:
    """Each listed model's durable fingerprint equals its checked-in pin."""
    assert _MODELS[key]()._model_structure_fingerprint == _pinned()[key]


def test_pinned_table_covers_every_listed_model() -> None:
    """The fixture table has one entry per model in the pinned set."""
    assert set(_pinned()) == set(_MODELS)


def test_pinned_table_covers_both_working_float_formats() -> None:
    """The fixture table records a row for each float format the suite runs under."""
    assert set(json.loads(_FIXTURE.read_text())) == {"32", "64"}


# One collective model and one EGM model, each built and solved in a child.
_SEEDED_SOLVES = {
    "collective": (
        "from lcm_examples import collective_regimes\n"
        "model = collective_regimes.get_dissolution_model()\n"
        "params = collective_regimes.get_params()\n"
    ),
    "dcegm": (
        "from lcm_examples.iskhakov_et_al_2017 import get_dcegm_model, get_params\n"
        "model, params = get_dcegm_model(n_periods=4), get_params(n_periods=4)\n"
    ),
}

_REPORT_FINGERPRINTS_AND_PROGRAM_KEYS = (
    "import os, pathlib\n"
    "import jax\n"
    "jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)\n"
    "jax.config.update('jax_persistent_cache_min_entry_size_bytes', -1)\n"
    "model.solve(params=params, log_level='off')\n"
    "cache = pathlib.Path(os.environ['JAX_COMPILATION_CACHE_DIR'])\n"
    "report({\n"
    "    'structure': model._model_structure_fingerprint,\n"
    "    'declaration': model._declaration_fingerprint,\n"
    "    'program_keys': sorted(entry.name for entry in cache.iterdir()),\n"
    "})\n"
)


@pytest.mark.parametrize("key", sorted(_SEEDED_SOLVES))
def test_hash_seed_changes_no_fingerprint_and_no_compiled_program(
    *, key: str, tmp_path: Path
) -> None:
    """Two processes with different string hashing compile the same programs.

    The order of a set of names differs between the two. The engine fills mappings
    from such sets, which is harmless only while every reader takes values by
    name. A reader that takes positions instead changes a fingerprint or the key
    of a compiled program, and fails here.
    """
    first, second = (
        run_with_hash_seed(
            script=_SEEDED_SOLVES[key] + _REPORT_FINGERPRINTS_AND_PROGRAM_KEYS,
            hash_seed=hash_seed,
            env={"JAX_COMPILATION_CACHE_DIR": str(tmp_path / f"cache-{hash_seed}")},
        )
        for hash_seed in (1, 2)
    )

    assert isinstance(first, dict)
    assert first["program_keys"]
    assert first == second
