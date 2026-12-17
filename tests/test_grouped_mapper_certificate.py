"""Grouped mapper controls remain effective after source byte resealing."""

import ast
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
def grouped_mapper_mutations() -> Mapping[str, Mapping[str, str]]:
    """Generate the complete population once, read-only; do not sample names."""
    population = direct_flow.grouped_mapper_mutation_specs(
        repo_root=Path(__file__).parents[1]
    )
    return frozendict({name: frozendict(spec) for name, spec in population.items()})


def test_grouped_mapper_population_is_independent() -> None:
    """Candidate, producer, and grouped control populations have disjoint names."""
    root = Path(__file__).parents[1]
    populations = (
        direct_flow.direct_flow_mutation_specs(repo_root=root),
        direct_flow.supplemental_direct_flow_mutation_specs(repo_root=root),
        direct_flow.uniform_process_mutation_specs(repo_root=root),
        direct_flow.action_grid_mutation_specs(repo_root=root),
    )
    # The ValueDependentConstraint removal deleted
    # value_access:grid_same_period_shifted with the same-period value access;
    # admitting household EV1 deleted streaming_classifier:collective_ev1_admitted;
    # removing the single hard max's dead fold deleted its three
    # streaming_hard_max filter, merge and signed-zero controls.
    # Threading the action-grid owner as a value deleted the action_grid controls
    # exit_cleanup_omitted,
    # binding_release_omitted and publication_release_omitted: no statement is left
    # that could omit the release.
    # Making the process supports a value deleted
    # uniform_grid:binding_cleanup_omitted and uniform_grid:failure_lifetime_cycle;
    # making the entry owner a frozen value deleted uniform_grid:grid_cleanup_omitted;
    # removing the legacy `fold` refusal from `iid.py` deleted
    # public_shell:drop_iid_removed_keyword_guard; retiring the fault cases whose
    # injected call named nothing a module binds deleted 26 registered and 6
    # supplemental controls.
    assert tuple(map(len, populations)) == (335, 88, 34, 7)
    grouped = direct_flow.grouped_mapper_mutation_specs(repo_root=root)
    assert len(grouped) == 18
    digest = hashlib.sha256(("\n".join(sorted(grouped)) + "\n").encode()).hexdigest()
    assert digest == "7a71b3f1917dc1ac14cefc08e6b36c8d3a09522bc20d7ef775686a2878db8189"
    historical = set().union(*(set(population) for population in populations))
    assert not set(grouped) & historical
    assert {spec["path"] for spec in grouped.values()} == {
        direct_flow.DISPATCHERS_SOURCE
    }


@pytest.mark.parametrize("mutation", tuple(direct_flow._GROUPED_MAPPER_MUTATIONS))
def test_grouped_mapper_mutation_fails_after_byte_reseal(
    *,
    mutation: str,
    clean_corridor_sources: tuple[RepositoryRelativePath, ...],
    grouped_mapper_mutations: Mapping[str, Mapping[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Source seals cannot substitute for the reviewed semantic mapper contract."""
    root = Path(__file__).parents[1]
    sources = clean_corridor_sources
    for relative in sources:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(root / relative, destination)
    spec = grouped_mapper_mutations[mutation]
    (tmp_path / spec["path"]).write_text(spec["source"], encoding="utf-8")
    monkeypatch.setattr(
        direct_flow,
        "_SOURCE_SEALS",
        {relative: sha256_file(tmp_path / relative) for relative in sources},
    )
    result = direct_flow.verify_direct_candidate_flow(repo_root=tmp_path)
    assert not result["ok"]
    assert result["offending_paths"] == [spec["path"]], result["errors"]
    assert any("grouped mapper" in error for error in result["errors"])


@pytest.mark.parametrize(
    "replacement",
    [
        "jax.tree.map(lambda value: value * 0, self.func(**kwargs))",
        'self.func(**{**kwargs, "work": kwargs["work"][:1]})',
        "self.func(**{**kwargs, self.width_keyword: width})",
    ],
    ids=("changed-values", "dropped-candidates", "ignored-counted-width"),
)
def test_broadcast_width_body_fails_after_byte_reseal(
    *,
    replacement: str,
    clean_corridor_sources: tuple[RepositoryRelativePath, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The new mapper body cannot alter operands/results behind a class-only pin.

    Keep these new controls separate from the historical mutation populations.
    All three changes preserve the wrapper's schema and every older callable.
    """
    root = Path(__file__).parents[1]
    sources = clean_corridor_sources
    for relative in sources:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(root / relative, destination)

    path = tmp_path / direct_flow.DISPATCHERS_SOURCE
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wrapper = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "_CountBroadcastExtentInWidth"
    )
    method = next(
        node
        for node in wrapper.body
        if isinstance(node, ast.FunctionDef) and node.name == "__call__"
    )
    returns = [node for node in method.body if isinstance(node, ast.Return)]
    assert len(returns) == 1
    returns[0].value = ast.parse(replacement, mode="eval").body
    path.write_text(
        ast.unparse(ast.fix_missing_locations(tree)) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        direct_flow,
        "_SOURCE_SEALS",
        {relative: sha256_file(tmp_path / relative) for relative in sources},
    )
    result = direct_flow.verify_direct_candidate_flow(repo_root=tmp_path)
    assert not result["ok"]
    assert result["offending_paths"] == [direct_flow.DISPATCHERS_SOURCE], result[
        "errors"
    ]
    assert any(
        "grouped mapper" in error and "_CountBroadcastExtentInWidth.__call__" in error
        for error in result["errors"]
    )
