"""The simulation certificate follows the published program into dispatch.

Refreshing the code seals cannot admit a changed candidate transport: each seeded
defect must also fail a statement check of the analysis.
"""

from pathlib import Path
from shutil import copyfile

import pytest

from tests.candidate_certificate import direct_flow
from tests.candidate_certificate.direct_flow import (
    direct_flow_mutation_specs,
    verify_direct_candidate_flow,
)
from tests.candidate_certificate.generate_sources import sha256_code

_PROFILED_HELPER_MUTATIONS = {
    "simulation_entry:fixed_solve_inventory_omitted": (
        "src/_lcm/solution/backward_induction.py",
        (
            "                fixed_input_arrays=(\n"
            "                    retained_input_arrays,"
        ),
        "                fixed_input_arrays=(\n                    (),",
    ),
    "simulation_entry:fixed_solve_inputs_rebound": (
        "src/_lcm/solution/backward_induction.py",
        "    capture_target = resolve_capture_target()",
        "    retained_input_arrays = ()\n    capture_target = resolve_capture_target()",
    ),
    "solution_runtime:fixed_source_owners_omitted": (
        "src/_lcm/solution/backward_induction.py",
        (
            "                fixed_input_arrays=(\n"
            "                    retained_input_arrays,\n"
            "                    _base_space_arrays(spaces=base_state_action_spaces),"
        ),
        (
            "                fixed_input_arrays=(\n"
            "                    retained_input_arrays,\n"
            "                    _base_space_arrays(spaces=frozendict()),"
        ),
    ),
}
# The start of the error each profiled case is named for.
_PROFILED_HELPER_DIAGNOSTICS = {
    "simulation_entry:fixed_solve_inventory_omitted": (
        "backward output-layout transport: fixed owner inputs changed"
    ),
    "simulation_entry:fixed_solve_inputs_rebound": (
        "backward output-layout transport: retained caller inputs rebound"
    ),
    "solution_runtime:fixed_source_owners_omitted": (
        "backward output-layout transport: fixed owner inputs changed"
    ),
}


@pytest.fixture(scope="module")
def clean_corridor_sources() -> tuple[RepositoryRelativePath, ...]:
    """Check the frozen checkout once; each mutant still gets a full fresh verdict."""
    clean = verify_direct_candidate_flow(repo_root=Path(__file__).parents[1])
    assert clean["ok"], clean["errors"]
    return tuple(clean["certified_corridor_sources"])


@pytest.fixture(scope="module")
def program_mutations() -> dict[str, dict[str, str]]:
    """Build registry controls plus explicit random and profiling defects."""
    root = Path(__file__).parents[1]
    mutations = direct_flow_mutation_specs(repo_root=root)
    mutations.update(
        direct_flow.supplemental_direct_flow_mutation_specs(repo_root=root)
    )
    for name, (relative, old, new) in _PROFILED_HELPER_MUTATIONS.items():
        source = (root / relative).read_text(encoding="utf-8")
        assert source.count(old) == 1, name
        mutations[name] = {"path": relative, "source": source.replace(old, new)}
    return mutations


@pytest.mark.parametrize(
    "source",
    ["src/_lcm/solution/continuation_arguments.py", "src/_lcm/solution/nbegm.py"],
)
def test_donation_argument_adapter_is_in_the_reviewed_source_inventory(
    *,
    source: RepositoryRelativePath,
    clean_corridor_sources: tuple[RepositoryRelativePath, ...],
) -> None:
    """The sole-marginal adapter and its installation are independently sealed."""
    assert source in clean_corridor_sources


@pytest.mark.parametrize(
    "source",
    [
        "src/_lcm/simulation/programs.py",
        "src/_lcm/simulation/program_types.py",
        "src/_lcm/simulation/runtime.py",
        "src/_lcm/execution/compiler_inputs.py",
        "src/_lcm/execution/footprint.py",
        "src/_lcm/simulation/membership.py",
        "src/_lcm/simulation/taste_stream.py",
        "src/_lcm/simulation/entry_allocations.py",
        "src/_lcm/pandas_utils.py",
        "src/_lcm/simulation/policy_programs.py",
        "src/_lcm/egm/published_policy.py",
    ],
)
def test_live_simulation_program_sources_are_certified(
    *,
    source: RepositoryRelativePath,
    clean_corridor_sources: tuple[RepositoryRelativePath, ...],
) -> None:
    """Declaration, argument binding, resolution, and dispatch are live obligations."""
    assert source in clean_corridor_sources


@pytest.mark.parametrize(
    "mutation",
    [
        "caller_simulate:live_taste_flag_rebinding",
        "caller_simulate:published_empty_mapping",
        "caller_simulate:attribute_simulation_phase",
        *_PROFILED_HELPER_MUTATIONS,
        *direct_flow._SUPPLEMENTAL_SOURCE_MUTATIONS,
    ],
)
def test_program_mutation_is_rejected_after_code_seals_are_refreshed(
    *,
    mutation: str,
    program_mutations: dict[str, dict[str, str]],
    clean_corridor_sources: tuple[RepositoryRelativePath, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each transport defect fails the check it is named for after the code reseal."""
    root = Path(__file__).parents[1]
    sources = clean_corridor_sources
    for relative in sources:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(root / relative, destination)
    spec = program_mutations[mutation]
    (tmp_path / spec["path"]).write_text(spec["source"], encoding="utf-8")
    monkeypatch.setattr(
        direct_flow,
        "_SOURCE_SEALS",
        {relative: sha256_code(tmp_path / relative) for relative in sources},
    )

    result = verify_direct_candidate_flow(repo_root=tmp_path)

    diagnostic = _PROFILED_HELPER_DIAGNOSTICS.get(mutation) or (
        direct_flow._mutation_diagnostic(mutation)
    )
    assert (
        result["offending_paths"],
        any(error.startswith(diagnostic) for error in result["errors"]),
    ) == ([spec["path"]], True), result["errors"]


type RepositoryRelativePath = str
