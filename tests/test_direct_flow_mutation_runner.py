"""The fault-injection runner can fail, and the code seal reads code only.

The self-test (`verify.py --self-test`) runs every population of
`direct_flow._MUTATION_POPULATIONS`. These controls run the same runner on a
population of one case, so each shows one verdict of the runner in seconds.
"""

import shutil
from pathlib import Path

import pytest

from tests.candidate_certificate import direct_flow

_ROOT = Path(__file__).parents[1]
# A function no statement or declaration check reads.
_UNREAD_SOURCE = "src/_lcm/constraints/processed.py"
_UNREAD_LINE = "        raise TypeError(msg)\n    return declaration\n"


def _one_case(
    *, name: str, path: direct_flow.SourcePath, source: direct_flow.SourceText
) -> direct_flow.MutationBuilder:
    def build(*, repo_root: Path) -> dict[str, dict[str, str]]:  # noqa: ARG001 (every builder takes the root)
        return {name: {"path": path, "source": source}}

    return build


def _unread_edit() -> str:
    text = (_ROOT / _UNREAD_SOURCE).read_text(encoding="utf-8")
    assert text.count(_UNREAD_LINE) == 1
    return text.replace(_UNREAD_LINE, _UNREAD_LINE.replace("TypeError", "ValueError"))


def test_a_case_a_declaration_check_rejects_keeps_the_runner_green(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "child_native:overload:missing_stub"
    spec = direct_flow.child_native_mutation_specs(repo_root=_ROOT)[name]
    monkeypatch.setattr(
        direct_flow,
        "_MUTATION_POPULATIONS",
        {"probe": _one_case(name=name, path=spec["path"], source=spec["source"])},
    )

    report = direct_flow.run_direct_flow_mutation_controls(repo_root=_ROOT)

    assert (report["mutations"][name]["rejected"], report["all_rejected"]) == (
        True,
        True,
    ), report["mutations"][name]["errors"]


def test_a_case_no_check_reads_turns_the_runner_red(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "probe:unread_function_changed"
    monkeypatch.setattr(
        direct_flow,
        "_MUTATION_POPULATIONS",
        {"probe": _one_case(name=name, path=_UNREAD_SOURCE, source=_unread_edit())},
    )
    monkeypatch.setattr(
        direct_flow,
        "_CASE_DIAGNOSTICS",
        {**direct_flow._CASE_DIAGNOSTICS, name: f"{_UNREAD_SOURCE}:"},
    )

    report = direct_flow.run_direct_flow_mutation_controls(repo_root=_ROOT)

    assert (report["admitted_mutations"], report["all_rejected"]) == ([name], False)


def test_a_case_caught_only_by_another_check_turns_the_runner_red(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A case passes only if the check it is named for fires, not any other one."""
    specs = direct_flow.direct_flow_mutation_specs(repo_root=_ROOT)
    name = "solve:builder_default_changed"
    unrelated = specs["shared_logsum:wrong_euler_gamma"]
    monkeypatch.setattr(
        direct_flow,
        "_MUTATION_POPULATIONS",
        {
            "probe": _one_case(
                name=name, path=unrelated["path"], source=unrelated["source"]
            )
        },
    )

    report = direct_flow.run_direct_flow_mutation_controls(repo_root=_ROOT)

    assert (report["admitted_mutations"], report["all_rejected"]) == ([name], False), (
        report["mutations"][name]["errors"]
    )


def test_every_listed_error_belongs_to_a_kept_case() -> None:
    """The declared errors name only cases that exist, and every case has one."""
    names = {
        name
        for build in direct_flow._MUTATION_POPULATIONS.values()
        for name in build(repo_root=_ROOT)
    }
    assert (
        set(direct_flow._CASE_DIAGNOSTICS) - names,
        {name for name in names if not direct_flow._mutation_diagnostic(name)},
    ) == (set(), set())


def test_no_declared_error_is_the_start_of_another() -> None:
    """A declared error that starts another one also matches that other check."""
    declared = {
        direct_flow._mutation_diagnostic(name)
        for build in direct_flow._MUTATION_POPULATIONS.values()
        for name in build(repo_root=_ROOT)
    }
    assert {
        (short, long)
        for short in declared
        for long in declared
        if short != long and long.startswith(short)
    } == set()


@pytest.fixture
def certified_tree(tmp_path: Path) -> Path:
    for relative in direct_flow._CERTIFIED_CORRIDOR_SOURCES:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(_ROOT / relative, target)
    return tmp_path


def test_a_comment_edit_in_a_certified_source_verifies(certified_tree: Path) -> None:
    path = certified_tree / _UNREAD_SOURCE
    path.write_text(
        path.read_text(encoding="utf-8") + "\n# A comment is not code.\n",
        encoding="utf-8",
    )

    assert direct_flow.verify_direct_candidate_flow(repo_root=certified_tree)["ok"]


def test_a_code_edit_in_a_certified_source_fails_its_seal(
    certified_tree: Path,
) -> None:
    (certified_tree / _UNREAD_SOURCE).write_text(_unread_edit(), encoding="utf-8")

    report = direct_flow.verify_direct_candidate_flow(repo_root=certified_tree)

    assert [error.split(":")[:2] for error in report["errors"]] == [
        [_UNREAD_SOURCE, " source seal mismatch"]
    ]


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_simulation_slice_ignores_matching_comments(count: int) -> None:
    marker = "name: Q_arr[..., index] for index, name in enumerate(self.members)"
    prefix = f"# {marker}\n" * count
    text = prefix + (_ROOT / direct_flow.MAX_Q_SOURCE).read_text(encoding="utf-8")
    mutant = direct_flow.direct_flow_mutations(text)[
        "collective_simulate:action_axis_slice"
    ]
    assert mutant.startswith(prefix)
    owner = text.index("class _HardMaxArgmaxQOverA:")
    expected = text[:owner] + text[owner:].replace(
        "Q_arr[..., index]", "Q_arr[1:, ..., index]", 1
    )
    assert mutant == expected


def test_a_different_statement_in_the_same_method_gets_no_credit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split = "collective_simulate:action_axis_slice"
    callee = "collective_simulate:attribute_collective_argmax"
    path = direct_flow.MAX_Q_SOURCE
    mutations = direct_flow.direct_flow_mutations(
        (_ROOT / path).read_text(encoding="utf-8")
    )

    def swapped(*, repo_root: Path) -> dict[str, dict[str, str]]:
        assert repo_root == _ROOT
        return {
            split: {"path": path, "source": mutations[callee]},
            callee: {"path": path, "source": mutations[split]},
        }

    monkeypatch.setattr(direct_flow, "_MUTATION_POPULATIONS", {"probe": swapped})
    report = direct_flow.run_direct_flow_mutation_controls(repo_root=_ROOT)
    assert report["clean"]["ok"]
    assert report["admitted_mutations"] == [split, callee]
    for case in report["mutations"].values():
        assert case["offending_paths"] == [path]
        assert case["errors"]
        assert not any("source seal mismatch" in error for error in case["errors"])
