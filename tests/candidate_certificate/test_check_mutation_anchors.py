"""The anchor check names a mutation whose literal no longer resolves once."""

from pathlib import Path
from shutil import copyfile

import pytest

from tests.candidate_certificate import check_mutation_anchors


def _tree_with_anchored_sources(destination: Path) -> None:
    for relative, _old in check_mutation_anchors.collect_anchors().values():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(check_mutation_anchors.ROOT / relative, target)


def test_check_mutation_anchors_reports_a_duplicated_anchor(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Duplicating one anchored snippet is reported by the mutation's name."""
    _tree_with_anchored_sources(tmp_path)
    name = "solution_runtime:fixed_owner_inventory_omitted"
    relative, old = check_mutation_anchors.collect_anchors()[name]
    path = tmp_path / relative
    path.write_text(path.read_text(encoding="utf-8") + "\n" + old, encoding="utf-8")
    monkeypatch.setattr(check_mutation_anchors, "ROOT", tmp_path)
    monkeypatch.setattr(check_mutation_anchors, "direct_flow_builders", _no_builders)

    status = check_mutation_anchors.main()

    assert (
        status,
        f"{name}: {relative} holds the anchor 2 times" in capsys.readouterr().err,
    ) == (1, True)


def test_check_mutation_anchors_passes_on_the_live_tree() -> None:
    """Every registered anchor occurs exactly once in the checkout."""
    assert check_mutation_anchors.main() == 0


def _no_builders() -> dict[str, check_mutation_anchors.SpecBuilder]:
    return {}


def _lost_anchor(*, repo_root: Path) -> dict[str, dict[str, str]]:
    msg = f"normal_grid:case: expected 1 expression anchors, found 0 in {repo_root}"
    raise ValueError(msg)


def _lost_anchor_builders() -> dict[str, check_mutation_anchors.SpecBuilder]:
    return {"normal_process_mutation_specs": _lost_anchor}


def test_every_direct_flow_builder_is_built_and_named_when_it_fails(
    *, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A builder that loses an anchor by `ValueError` is reported by its name."""
    assert (
        "normal_process_mutation_specs" in check_mutation_anchors.direct_flow_builders()
    )
    monkeypatch.setattr(
        check_mutation_anchors, "direct_flow_builders", _lost_anchor_builders
    )

    status = check_mutation_anchors.main()

    assert status == 1
    assert (
        "direct-flow registry normal_process_mutation_specs" in capsys.readouterr().err
    )


def test_an_unread_campaign_registry_is_reported(
    *, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A new `_*_MUTATIONS` dict in the campaign cannot escape the anchor check."""
    monkeypatch.setattr(
        check_mutation_anchors.campaign, "_NEW_HELPER_MUTATIONS", {}, raising=False
    )
    monkeypatch.setattr(check_mutation_anchors, "direct_flow_builders", _no_builders)

    status = check_mutation_anchors.main()

    assert status == 1
    assert "_NEW_HELPER_MUTATIONS" in capsys.readouterr().err
