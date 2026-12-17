"""Keep Cartesian preflight admission controls independent of historic populations."""

import hashlib
from collections.abc import Mapping
from pathlib import Path
from shutil import copyfile

import pytest

from tests.candidate_certificate import direct_flow
from tests.candidate_certificate.generate_sources import sha256_file

type RepositoryRelativePath = str


@pytest.fixture(scope="module")
def clean_corridor_sources() -> tuple[RepositoryRelativePath, ...]:
    """Check the frozen checkout once, independently of all resealed mutants."""
    clean = direct_flow.verify_direct_candidate_flow(
        repo_root=Path(__file__).parents[1]
    )
    assert clean["ok"], clean["errors"]
    return tuple(clean["certified_corridor_sources"])


@pytest.fixture(scope="module")
def action_grid_mutations() -> Mapping[str, Mapping[str, str]]:
    """Generate the complete population once, read-only; do not sample names."""
    population = direct_flow.action_grid_mutation_specs(
        repo_root=Path(__file__).parents[1]
    )
    return frozendict({name: frozendict(spec) for name, spec in population.items()})


def test_action_grid_controls_preserve_historical_mutation_populations() -> None:
    """Preflight products have their own disjoint, complete admission controls."""
    root = Path(__file__).parents[1]
    registered = direct_flow.direct_flow_mutation_specs(repo_root=root)
    supplemental = direct_flow.supplemental_direct_flow_mutation_specs(repo_root=root)
    uniform = direct_flow.uniform_process_mutation_specs(repo_root=root)
    action = direct_flow.action_grid_mutation_specs(repo_root=root)
    historical = {
        name: spec
        for name, spec in registered.items()
        # `public_shell:` controls arrived when the public grid and process
        # classes moved to `lcm`; the earlier population stays pinned without them.
        if not name.startswith(
            ("simulation_adapter:initial_physical_", "public_shell:")
        )
    }
    # The dissolution-flag removal deleted streaming_collective:published_dissolution_
    # inverted and native_graph:collective_output_role_dropped with their targets;
    # the fold-machinery removal deleted ten streaming fold controls and two
    # supplemental s02_status:fold_weight_* controls with theirs; the dead-code
    # removal deleted the three streaming_ev1 semantic-key controls with
    # GridSearchEV1ActionReduction; the ValueDependentConstraint removal deleted
    # value_access:grid_same_period_shifted with the same-period value access;
    # admitting household EV1 deleted streaming_classifier:collective_ev1_admitted;
    # the one engine path deleted the singleton, streamed-EV1, streamed-logsumexp
    # and argmax_and_max controls with their reducers and moved the singleton
    # rank and gap filters onto the household routes.
    # Removing the single hard max's dead fold deleted its three
    # streaming_hard_max filter, merge and signed-zero controls.
    assert len(historical) == 345
    assert (
        _name_digest(historical)
        == "beec45a5615b3b5e9f48bfa84169d60aa238955c3f27021e6020e7fff336bdd3"
    )
    assert len(registered) == 362
    assert (
        _name_digest(registered)
        == "06e2d12297b5811c6808bdd7056ee03ab896f19a8b48ddbd0cdcfa043fdf882c"
    )
    assert len(supplemental) == 94
    assert (
        _name_digest(supplemental)
        == "7608b456ddbde38de63537034bbecdfdaa3f443b84ced77ed1e6ea1a558679ba"
    )
    # Making the process supports a value deleted binding_cleanup_omitted and
    # failure_lifetime_cycle (see tests/test_uniform_process_grid_certificate.py);
    # the frozen entry owner deleted grid_cleanup_omitted.
    assert len(uniform) == 34
    assert (
        _name_digest(uniform)
        == "4fbdcb296d5bf23c480f11f539555cad118f1a659b918b1155f2853ee3236336"
    )
    assert len(action) == 7
    assert (
        _name_digest(action)
        == "13e18cce459aaa54e89721e0cb680909c9cb2a37d2c88d9247602567751a0726"
    )
    assert not set(action) & (set(registered) | set(supplemental) | set(uniform))
    assert {
        spec["path"]
        for spec in (
            registered | supplemental | uniform | action | _nested_corridor_controls()
        ).values()
    } == set(direct_flow._CERTIFIED_CORRIDOR_SOURCES)


def _nested_corridor_controls() -> dict[str, dict[str, str]]:
    """Return the families that own the nested and scalar-query corridor sources."""
    root = Path(__file__).parents[1]
    return {
        name: spec
        for generator in (
            direct_flow.s03_scalar_mutation_specs,
            direct_flow.reviewed_prefix_mutation_specs,
            direct_flow.decoupled_bound_mutation_specs,
            direct_flow.associated_saving_mutation_specs,
            direct_flow.retained_prefix_mutation_specs,
            direct_flow.outer_helper_mutation_specs,
            direct_flow.final_nested_mutation_specs,
            direct_flow.child_native_mutation_specs,
            direct_flow.additional_helper_mutation_specs,
            direct_flow.current_iid_mutation_specs,
        )
        for name, spec in generator(repo_root=root).items()
    }


@pytest.mark.parametrize("mutation", tuple(direct_flow._ACTION_GRID_MUTATIONS))
def test_action_grid_mutation_is_rejected_after_independent_byte_reseal(
    *,
    mutation: str,
    clean_corridor_sources: tuple[RepositoryRelativePath, ...],
    action_grid_mutations: Mapping[str, Mapping[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Cartesian producer defect identifies its corridor after byte resealing."""
    root = Path(__file__).parents[1]
    sources = clean_corridor_sources
    for relative in sources:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(root / relative, destination)
    spec = action_grid_mutations[mutation]
    (tmp_path / spec["path"]).write_text(spec["source"], encoding="utf-8")
    monkeypatch.setattr(
        direct_flow,
        "_SOURCE_SEALS",
        {relative: sha256_file(tmp_path / relative) for relative in sources},
    )
    result = direct_flow.verify_direct_candidate_flow(repo_root=tmp_path)
    assert not result["ok"]
    assert result["offending_paths"] == [spec["path"]], result["errors"]
    assert any("action grid admission" in error for error in result["errors"])


def _name_digest(population: dict[str, dict[str, str]]) -> str:
    """Hash the exact sorted population independently of generator constants."""
    return hashlib.sha256(("\n".join(sorted(population)) + "\n").encode()).hexdigest()
