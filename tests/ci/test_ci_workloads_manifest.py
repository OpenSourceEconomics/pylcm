"""Contract tests binding `ci-workloads.json` to `cpu.yml` and the repository.

These are inventory-freeze checks (implementation plan batch 1): they do not
change any selection, they only make sure the source-bound manifest still
matches what `cpu.yml` actually runs and what `tests/` actually contains.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from tests.ci import ci_workloads
from tests.ci._workflow_types import Workflow
from tests.ci.cpu_suite_invocations import cpu_suite_invocation_argvs
from tests.ci.shard_test_files import (
    general_shard_files,
    ignore_out_of_shard_collection,
)

_REPO_ROOT = Path(__file__).parents[2]
_WORKFLOW_PATH = _REPO_ROOT / ".github/workflows/cpu.yml"


def _workflow_text() -> str:
    return _WORKFLOW_PATH.read_text(encoding="utf-8")


def test_manifest_file_exists_and_parses() -> None:
    manifest = ci_workloads.load_manifest()
    assert manifest["schema_version"] == 2
    assert manifest["invocations"]


def test_manifest_has_canonical_bytes() -> None:
    text = ci_workloads.MANIFEST_PATH.read_bytes().decode("utf-8")
    assert text == ci_workloads.dump_manifest(json.loads(text))


def test_pre_commit_ci_leaves_pixi_hooks_to_actions() -> None:
    """Run Pixi-dependent checks on runners that provide their environment."""
    config = yaml.safe_load((_REPO_ROOT / ".pre-commit-config.yaml").read_text())
    pixi_hooks = {
        hook["id"]
        for repo in config["repos"]
        for hook in repo["hooks"]
        if hook.get("entry", "").startswith("pixi ")
    }
    assert pixi_hooks <= set(config["ci"]["skip"])


# Hooks pre-commit.ci skips that no GitHub Actions job runs, each for its reason.
_SKIPPED_HOOKS_WITHOUT_AN_ACTIONS_RUN = frozenset(
    {
        # Asks whether this clone installed its pre-push hooks; a runner has none.
        "pre-push-hooks-installed",
        # Fills missing shard weights from CI measurements into the manifest and
        # stages it. Its CI side is cpu.yml's `workload-weights` job, which runs
        # `python -m tests.ci.workload_weights check`.
        "ci-workload-weights",
    }
)
_COMMAND_SEPARATORS = frozenset({"&&", "||", ";", "|"})


def _prek_hook_stages(*, workflow: str) -> frozenset[tuple[str, str]]:
    """Return `(hook id, stage)` for every hook a `prek run` in `workflow` names."""
    jobs = yaml.safe_load(
        (_REPO_ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8")
    )["jobs"]
    selected: set[tuple[str, str]] = set()
    for job in jobs.values():
        for step in job.get("steps", ()):
            words = shlex.split(step.get("run", ""))
            for start in range(len(words) - 1):
                if words[start : start + 2] != ["prek", "run"]:
                    continue
                arguments: list[str] = []
                for word in words[start + 2 :]:
                    if word in _COMMAND_SEPARATORS:
                        break
                    arguments.append(word)
                stage = "pre-commit"
                hook_ids: list[str] = []
                for position, word in enumerate(arguments):
                    if word in ("--stage", "--hook-stage"):
                        stage = arguments[position + 1]
                    elif not word.startswith("-") and (
                        position == 0
                        or arguments[position - 1] not in ("--stage", "--hook-stage")
                    ):
                        hook_ids.append(word)
                selected.update((hook_id, stage) for hook_id in hook_ids)
    return frozenset(selected)


def test_every_hook_pre_commit_ci_skips_runs_in_github_actions() -> None:
    """A gate that only a contributor's clone runs is advice, not a gate.

    Every hook in `ci: skip:` runs under `prek run` in a ty.yml job, at a stage
    the hook declares: prek passes over a hook named at another stage without a
    word. The exceptions are listed, with their reasons, above.
    """
    config = yaml.safe_load((_REPO_ROOT / ".pre-commit-config.yaml").read_text())
    hooks = {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}
    selected = _prek_hook_stages(workflow="ty.yml")
    run = {hook_id for hook_id, _stage in selected}
    skipped = set(config["ci"]["skip"])
    not_run_at_their_stage = sorted(
        (hook_id, stage)
        for hook_id, stage in selected
        if stage
        not in hooks[hook_id].get("stages", config.get("default_stages", [stage]))
    )
    assert {
        "not run in CI": sorted(skipped - run - _SKIPPED_HOOKS_WITHOUT_AN_ACTIONS_RUN),
        "stale exception": sorted(
            _SKIPPED_HOOKS_WITHOUT_AN_ACTIONS_RUN - (skipped - run)
        ),
        "named at a stage it does not declare": not_run_at_their_stage,
    } == {
        "not run in CI": [],
        "stale exception": [],
        "named at a stage it does not declare": [],
    }


def test_dump_manifest_sorts_nested_keys_and_preserves_array_order() -> None:
    assert ci_workloads.dump_manifest({"z": [2, 1], "a": {"z": "é", "a": 1}}) == (
        '{\n "a": {\n  "a": 1,\n  "z": "é"\n },\n "z": [\n  2,\n  1\n ]\n}\n'
    )


@pytest.mark.parametrize(
    "original",
    [b'{"z": [2, 1], "a": 1}', b'{\r\n "a": 1,\r\n "z": [2, 1]\r\n}\r\n'],
)
def test_canonicalize_fixes_then_passes_without_changing_values(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, original: bytes
) -> None:
    path = tmp_path / "ci-workloads.json"
    path.write_bytes(original)
    monkeypatch.setattr(ci_workloads, "MANIFEST_PATH", path)
    assert ci_workloads.main(["canonicalize"]) == 1
    expected = b'{\n "a": 1,\n "z": [\n  2,\n  1\n ]\n}\n'
    assert path.read_bytes() == expected
    assert json.loads(path.read_bytes()) == json.loads(original)
    assert ci_workloads.main(["canonicalize"]) == 0
    assert path.read_bytes() == expected


def test_canonicalize_refuses_invalid_json_without_rewriting_it(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ci-workloads.json"
    original = b'{"unfinished":'
    path.write_bytes(original)
    monkeypatch.setattr(ci_workloads, "MANIFEST_PATH", path)
    with pytest.raises(json.JSONDecodeError):
        ci_workloads.main(["canonicalize"])
    assert path.read_bytes() == original


def test_canonicalize_rejects_unknown_commands() -> None:
    assert ci_workloads.main(["refresh"]) == 2


def test_every_invocation_has_a_nonempty_selection() -> None:
    for inv in ci_workloads.invocations():
        assert inv["files"], f"{inv['id']} selects no files"


def test_every_invocation_id_is_unique() -> None:
    ids = [inv["id"] for inv in ci_workloads.invocations()]
    assert len(ids) == len(set(ids))


def test_every_test_file_is_in_the_manifest_or_explicitly_excluded() -> None:
    all_files = {
        p.relative_to(_REPO_ROOT).as_posix()
        for p in (_REPO_ROOT / "tests").rglob("test_*.py")
    }
    manifest_files = ci_workloads.all_manifest_files()
    excluded = ci_workloads.excluded_files()
    unaccounted = all_files - manifest_files - set(excluded)
    assert not unaccounted, (
        "test files neither selected by any invocation nor in the exclusion "
        f"list with a reason: {sorted(unaccounted)}"
    )
    # An exclusion must name a real reason, not stand in for a missing weight.
    for file_, reason in excluded.items():
        assert file_ in all_files
        assert reason
        assert len(reason) > 10


def test_no_manifest_file_is_a_phantom() -> None:
    """Every file the manifest names as selected must actually exist under tests/."""
    all_files = {
        p.relative_to(_REPO_ROOT).as_posix()
        for p in (_REPO_ROOT / "tests").rglob("test_*.py")
    }
    phantom = ci_workloads.all_manifest_files() - all_files
    assert not phantom, f"manifest names files that do not exist: {sorted(phantom)}"


def test_unweighted_files_are_listed_not_zeroed() -> None:
    manifest = ci_workloads.load_manifest()
    weighted = set(manifest["file_weights"])
    unweighted = set(manifest["unweighted_files"])
    assert weighted.isdisjoint(unweighted)
    referenced = ci_workloads.all_manifest_files()
    # Every file selected by some invocation is accounted for as weighted or
    # unweighted -- nothing silently falls through with an implicit zero.
    assert referenced <= weighted | unweighted


def test_four_device_invocations_run_at_worker_zero_in_a_fresh_process() -> None:
    for inv in ci_workloads.invocations():
        if inv["environment"]["isolation"] == "fresh-process-4-device-pin":
            assert inv["environment"]["workers"] == 0
            assert len(inv["files"]) == 1


def test_eight_device_invocations_reject_all_skips() -> None:
    for inv in ci_workloads.invocations():
        if inv["environment"]["isolation"] == "fresh-process-8-device-env":
            assert inv.get("no_skips_required") is True
            assert inv["environment"]["workers"] == 0


def test_solution_shard_files_partition_the_solution_directory_exactly() -> None:
    solution_files = {
        p.relative_to(_REPO_ROOT).as_posix()
        for p in (_REPO_ROOT / "tests/solution").rglob("test_*.py")
    }
    layout = ci_workloads.shard_layout()["solution"]
    for precision in (64, 32):
        count = layout[f"fp{precision}-solution"]["shards"]
        shard_ids = [
            f"solution-shard-{s}-fp{precision}-linux" for s in range(1, count + 1)
        ]
        union: set[str] = set()
        for sid in shard_ids:
            files = set(ci_workloads.files_for(invocation_id=sid))
            assert files, f"empty shard {sid}"
            assert union.isdisjoint(files), f"file assigned to two shards ({sid})"
            union |= files
        assert union == solution_files


def test_general_shard_files_partition_the_general_universe_exactly() -> None:
    """Every general leg's shards are a partition of one shared file universe.

    Disjoint and jointly complete, per leg: a file dropped from every shard
    would silently stop running on that platform while the lane stayed green,
    and a file in two shards would run twice and be attributed to whichever
    report was read last.
    """
    universe = set(ci_workloads.general_shard_universe())
    assert universe
    for leg, cfg in ci_workloads.shard_layout()["general"].items():
        union: set[str] = set()
        for index in range(1, cfg["shards"] + 1):
            files = set(
                ci_workloads.files_for(invocation_id=f"general-shard-{index}-{leg}")
            )
            assert files, f"empty shard {index} of {leg}"
            assert union.isdisjoint(files), f"file in two shards of {leg}"
            union |= files
        assert union == set(ci_workloads.general_leg_universe(leg=leg)), (
            f"{leg} shards do not cover the leg's general universe"
        )


def test_linux_only_files_are_general_universe_files() -> None:
    """A Linux-only entry narrows the general universe; it never adds to it."""
    linux_only = set(ci_workloads.linux_only_files())
    assert linux_only <= set(ci_workloads.general_shard_universe())


def test_linux_only_files_run_on_every_linux_general_leg() -> None:
    """Restricting a file to Linux keeps it running, on each Linux leg."""
    linux_only = set(ci_workloads.linux_only_files())
    for leg, cfg in ci_workloads.shard_layout()["general"].items():
        if not leg.endswith("-linux"):
            continue
        selected = {
            file_
            for index in range(1, cfg["shards"] + 1)
            for file_ in ci_workloads.files_for(
                invocation_id=f"general-shard-{index}-{leg}"
            )
        }
        assert linux_only <= selected, f"{leg} drops {sorted(linux_only - selected)}"


def test_no_macos_or_windows_general_shard_selects_a_linux_only_file() -> None:
    """No macOS or Windows general shard runs a file restricted to Linux.

    Lanes that select explicit node ids -- the per-OS timing witnesses -- choose
    their tests by hand for what they measure on that OS and are not narrowed.
    """
    linux_only = set(ci_workloads.linux_only_files())
    offenders = {
        inv["id"]: sorted(linux_only & set(inv["files"]))
        for inv in ci_workloads.invocations()
        if inv["id"].startswith("general-shard-")
        and inv["environment"]["runner_os"] != "Linux"
        and linux_only & set(inv["files"])
    }
    assert not offenders, offenders


@pytest.mark.parametrize(
    ("leg", "expected"),
    [
        ("fp64-linux", ("tests/test_a.py", "tests/test_b.py")),
        ("fp64-windows", ("tests/test_a.py",)),
        ("fp64-macos", ("tests/test_a.py",)),
    ],
)
def test_general_leg_universe_drops_linux_only_files_off_linux(
    *, leg: str, expected: tuple[str, ...], tmp_path: Path
) -> None:
    manifest = tmp_path / "ci-workloads.json"
    manifest.write_text(
        '{"general_shard_universe": ["tests/test_a.py", "tests/test_b.py"],'
        ' "linux_only_files": ["tests/test_b.py"]}',
        encoding="utf-8",
    )
    assert ci_workloads.general_leg_universe(leg=leg, path=manifest) == expected


def test_general_leg_universe_refuses_a_leg_without_an_os(*, tmp_path: Path) -> None:
    manifest = tmp_path / "ci-workloads.json"
    manifest.write_text(
        '{"general_shard_universe": [], "linux_only_files": []}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="fp64-solaris"):
        ci_workloads.general_leg_universe(leg="fp64-solaris", path=manifest)


def test_the_shard_assignment_is_reproduced_by_the_sharder() -> None:
    """The recorded assignment is exactly what `shard_test_files` recomputes.

    The manifest records the layout so contract tests and the predicted-minutes
    table can read it without a collection run, but CI computes the split at
    run time. This is the test that keeps the two from drifting apart.
    """
    for leg, cfg in ci_workloads.shard_layout()["general"].items():
        for index in range(1, cfg["shards"] + 1):
            recorded = ci_workloads.files_for(
                invocation_id=f"general-shard-{index}-{leg}"
            )
            computed = general_shard_files(leg=leg, n_shards=cfg["shards"], shard=index)
            assert tuple(sorted(recorded)) == tuple(sorted(computed)), (
                f"{leg} shard {index} drifted from the sharder"
            )


def test_source_only_modules_run_only_on_the_source_contract_lane() -> None:
    """Source campaigns run once while portability remains on every general lane."""
    source_only = set(
        ci_workloads.files_for(invocation_id="source-contract-fp64-linux")
    )
    assert source_only == {
        "tests/test_simulation_candidate_program_certificate.py",
        "tests/test_direct_flow_mutation_runner.py",
    }
    universe = set(ci_workloads.general_shard_universe())
    assert not (source_only & universe), (
        "a source-only campaign is still selected by the general lanes"
    )
    assert "tests/test_source_certificate_portability.py" in universe

    for inv in ci_workloads.invocations():
        if inv["id"] == "source-contract-fp64-linux":
            continue
        assert not (source_only & set(inv["files"])), (
            f"{inv['id']} also runs a source-only campaign"
        )


def test_leg_weights_are_recorded_per_leg_not_as_a_cross_leg_sum() -> None:
    """A per-job budget must never be computed from the cross-leg CSV totals.

    `file_weights` sums the four general legs, so a file's cross-leg entry is
    its per-leg costs added together. Sharding against that number would
    over-provision the cheap platform and under-provision the expensive one, so
    the layout reads `leg_weights` instead. This test pins the distinction.

    The exemplar has to be a file all four general legs still run: a module
    that has moved to a single-leg lane, or into `linux_only_files`, keeps a
    cross-leg entry but stops accruing seconds on the legs that no longer run
    it, so it would report this contract as broken when only its lane changed.
    """
    manifest = ci_workloads.load_manifest()
    legs = set(ci_workloads.leg_names())
    assert {"fp64-linux", "fp64-macos", "fp64-windows", "fp32-linux"} <= legs
    exemplar = "tests/test_persistence.py"
    assert exemplar in set(ci_workloads.general_shard_universe())
    legs_checked = ("fp64-linux", "fp64-macos", "fp64-windows", "fp32-linux")
    per_leg: dict[str, float] = {}
    for leg in legs_checked:
        seconds = ci_workloads.leg_weights(leg=leg).get(exemplar)
        assert seconds is not None, f"{exemplar} has no recorded weight on {leg}"
        per_leg[leg] = seconds
    assert len(set(per_leg.values())) > 1, "per-leg weights collapsed to one value"
    cross_leg = float(manifest["file_weights"][exemplar]["seconds"])
    assert cross_leg > max(per_leg.values())


def test_receipt_env_var_is_exported_in_every_pytest_step() -> None:
    """`cpu.yml` sets `PYLCM_CI_RECEIPT` around every CPU-suite pytest invocation.

    Additive only: this does not check or constrain selection, only that the
    receipt writer (opt-in via the same env var, see `tests/ci/receipt_plugin.py`)
    is wired up so receipts get produced for every invocation.
    """
    workflow = yaml.safe_load(_workflow_text())
    for job_name, job in workflow["jobs"].items():
        for step in job.get("steps", ()):
            run = step.get("run")
            if not isinstance(run, str):
                continue
            if not cpu_suite_invocation_argvs(run):
                continue
            step_env = step.get("env", {}) or {}
            job_env = job.get("env", {}) or {}
            assert "PYLCM_CI_RECEIPT" in step_env or "PYLCM_CI_RECEIPT" in job_env, (
                f"{job_name}/{step.get('name')} runs pytest without exporting "
                "PYLCM_CI_RECEIPT"
            )


@pytest.mark.parametrize(
    "job_name",
    sorted({inv["job"] for inv in ci_workloads.invocations()}),
)
def test_receipt_upload_step_exists_for_every_job(job_name: str) -> None:
    workflow = yaml.safe_load(_workflow_text())
    job = workflow["jobs"][job_name]
    upload_paths = " ".join(
        (step.get("with", {}) or {}).get("path", "")
        for step in job.get("steps", ())
        if step.get("uses", "").startswith("actions/upload-artifact")
    )
    assert "ci-receipts" in upload_paths


def test_a_test_named_directory_is_never_ignored_by_the_shard_filter() -> None:
    """Sharding must not ignore `tests/test_models/`, a directory named `test_*`.

    Regression control. The first version of the filter judged any collection
    candidate whose name started with `test_`, which matched that DIRECTORY and
    so removed all 30 of its cases from every shard at once. Each shard still
    passed, and each shard's own file list still looked right, so nothing but a
    union-against-baseline collection check could see it.
    """
    directory = _REPO_ROOT / "tests/test_models"
    assert directory.is_dir()
    assert not ignore_out_of_shard_collection(
        collection_path=directory, root=_REPO_ROOT, shard_files=frozenset()
    )

    module = directory / "test_ds_app2_housing_builds.py"
    assert module.is_file()
    assert ignore_out_of_shard_collection(
        collection_path=module, root=_REPO_ROOT, shard_files=frozenset()
    )
    assert not ignore_out_of_shard_collection(
        collection_path=module,
        root=_REPO_ROOT,
        shard_files=frozenset({"tests/test_models/test_ds_app2_housing_builds.py"}),
    )


def test_every_general_shard_universe_file_exists_and_is_collectable() -> None:
    """The sharded universe names only real files under `tests/`."""
    for name in ci_workloads.general_shard_universe():
        assert name.startswith("tests/"), name
        assert (_REPO_ROOT / name).is_file(), name


@pytest.mark.parametrize(
    "listed", [ci_workloads.os_persistence_tests, ci_workloads.egm_acceptance_tests]
)
def test_every_listed_test_names_a_test_function_in_its_file(
    *, listed: Callable[[], tuple[str, ...]]
) -> None:
    """Each entry is `<file>::<test function>` and that function exists."""
    import ast  # noqa: PLC0415

    entries = listed()
    assert entries
    missing = []
    for entry in entries:
        file_, name = entry.split("::")
        tree = ast.parse((_REPO_ROOT / file_).read_text(encoding="utf-8"))
        names = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        }
        if name not in names:
            missing.append(entry)
    assert not missing, missing


@pytest.mark.parametrize("runner_os", ["macOS", "Windows"])
def test_every_os_persistence_test_runs_on_each_platform_leg(*, runner_os: str) -> None:
    """A persistence test is selected by an `os_persistence` lane on that OS."""
    files = {
        file_
        for inv in ci_workloads.invocations()
        if inv["environment"]["runner_os"] == runner_os
        and "os_persistence" in inv["selection"]
        for file_ in inv["files"]
    }
    entries = ci_workloads.os_persistence_tests()
    assert {entry.split("::")[0] for entry in entries} <= files


def test_conftest_marks_exactly_the_listed_persistence_tests() -> None:
    """Collection carries `os_persistence` on the listed tests and on no other."""
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    target = "tests/solution/test_ephemeral_identity.py"
    listed = {
        entry
        for entry in ci_workloads.os_persistence_tests()
        if entry.startswith(target)
    }
    assert listed
    completed = subprocess.run(  # noqa: S603 - fixed pytest argv on a repository file
        [
            sys.executable,
            "-m",
            "pytest",
            target,
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "-m",
            "os_persistence",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    collected = {
        line.split("[")[0]
        for line in completed.stdout.splitlines()
        if line.startswith(target + "::")
    }
    assert collected == listed, completed.stdout + completed.stderr


def _write_junit(*, path: Path, cases: list[tuple[str, str, float]]) -> Path:
    body = "".join(
        f'<testcase classname="{classname}" name="{name}" time="{seconds}"/>'
        for classname, name, seconds in cases
    )
    path.write_text(
        '<?xml version="1.0"?><testsuites>'
        f'<testsuite name="pytest" tests="{len(cases)}">{body}</testsuite>'
        "</testsuites>",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def junit_tree(tmp_path: Path) -> tuple[Path, tuple[Path, ...]]:
    """A repository with two test files and one JUnit report per shard."""
    (tmp_path / "tests/sub").mkdir(parents=True)
    (tmp_path / "tests/test_a.py").write_text("", encoding="utf-8")
    (tmp_path / "tests/sub/test_b.py").write_text("", encoding="utf-8")
    first = _write_junit(
        path=tmp_path / "junit-1.xml",
        cases=[("tests.test_a", "test_x", 1.5), ("tests.test_a", "test_y[1]", 0.25)],
    )
    second = _write_junit(
        path=tmp_path / "junit-2.xml",
        cases=[("tests.sub.test_b.TestCase", "test_z", 2.0)],
    )
    return tmp_path, (first, second)


@pytest.mark.parametrize(
    ("file_", "seconds", "count"),
    [("tests/test_a.py", 1.75, 2), ("tests/sub/test_b.py", 2.0, 1)],
)
def test_leg_weights_from_junit_sums_testcase_seconds_per_file(
    *, junit_tree: tuple[Path, tuple[Path, ...]], file_: str, seconds: float, count: int
) -> None:
    from tests.ci.generate_ci_workloads import leg_weights_from_junit  # noqa: PLC0415

    root, reports = junit_tree
    measured = leg_weights_from_junit(repo_root=root, junit_paths=reports)
    assert (measured.seconds[file_], measured.counts[file_]) == (seconds, count)


def test_leg_weights_from_junit_refuses_a_testcase_with_no_file(
    *, junit_tree: tuple[Path, tuple[Path, ...]]
) -> None:
    from tests.ci.generate_ci_workloads import leg_weights_from_junit  # noqa: PLC0415

    root, reports = junit_tree
    stray = _write_junit(
        path=root / "junit-3.xml", cases=[("tests.test_gone", "test_q", 1.0)]
    )
    with pytest.raises(ValueError, match=r"tests\.test_gone"):
        leg_weights_from_junit(repo_root=root, junit_paths=(*reports, stray))


def test_refresh_leg_replaces_only_that_legs_weights_and_provenance(
    *, junit_tree: tuple[Path, tuple[Path, ...]]
) -> None:
    from tests.ci.generate_ci_workloads import (  # noqa: PLC0415
        leg_weights_from_junit,
        refresh_leg,
    )

    root, reports = junit_tree
    manifest: ci_workloads.WorkloadManifest = {  # ty: ignore[missing-typed-dict-key]
        "frozen_head": "abc",
        "file_weights": {"tests/test_a.py": {"seconds": 9.0, "count": 1}},
        "leg_weights": {
            "fp64-linux": {
                "junit_source": "old",
                "measurement": "junit testcase seconds",
                "seconds": {"tests/test_old.py": 5.0},
                "counts": {"tests/test_old.py": 1},
            },
            "fp64-windows": {
                "junit_source": "win",
                "measurement": "junit testcase seconds",
                "seconds": {"tests/test_a.py": 3.0},
                "counts": {"tests/test_a.py": 2},
            },
        },
    }
    updated = refresh_leg(
        manifest=manifest,
        leg="fp64-linux",
        measured=leg_weights_from_junit(repo_root=root, junit_paths=reports),
        junit_source="run 1 attempt 1",
    )
    assert (
        updated["leg_weights"]["fp64-linux"],
        updated["leg_weights"]["fp64-windows"],
        updated["file_weights"],
        updated["frozen_head"],
    ) == (
        {
            "junit_source": "run 1 attempt 1",
            "measurement": "junit testcase seconds",
            "seconds": {"tests/sub/test_b.py": 2.0, "tests/test_a.py": 1.75},
            "counts": {"tests/sub/test_b.py": 1, "tests/test_a.py": 2},
        },
        manifest["leg_weights"]["fp64-windows"],
        manifest["file_weights"],
        "abc",
    )


@pytest.mark.parametrize("precision", [64, 32])
def test_heavy_certificate_modules_run_on_linux_at_each_general_precision(
    *, precision: int
) -> None:
    """Modules moved out of the general universe keep a Linux lane per precision."""
    heavy = {
        file_
        for inv in ci_workloads.invocations_for_job(job="tests-certificate-heavy")
        for file_ in inv["files"]
    }
    selected = {
        file_
        for inv in ci_workloads.invocations()
        if inv["environment"]["runner_os"] == "Linux"
        and inv["environment"]["precision"] == precision
        and inv["job"] == "tests-certificate-heavy"
        for file_ in inv["files"]
    }
    assert heavy
    assert heavy <= selected
    assert heavy.isdisjoint(ci_workloads.general_shard_universe())


@pytest.mark.parametrize(
    ("general_shards", "solution_shards"), [(2, 3), (5, 9), (7, 10)]
)
def test_regeneration_derives_coverage_from_sharded_linux_legs(
    *, general_shards: int, solution_shards: int
) -> None:
    """Coverage follows changed shard counts while fixed contributors keep order."""
    from copy import deepcopy  # noqa: PLC0415

    from tests.ci.generate_ci_workloads import regenerate  # noqa: PLC0415

    manifest = deepcopy(ci_workloads.load_manifest())
    for group, leg, prefix, count in (
        ("general", "fp64-linux", "general-shard", general_shards),
        ("solution", "fp64-solution", "solution-shard", solution_shards),
    ):
        manifest["shard_layout"][group][leg]["shards"] = count
        suffix = "fp64-linux"
        template = next(
            inv
            for inv in manifest["invocations"]
            if inv["id"] == f"{prefix}-1-{suffix}"
        )
        manifest["invocations"] = [
            inv
            for inv in manifest["invocations"]
            if not (inv["id"].startswith(f"{prefix}-") and inv["id"].endswith(suffix))
        ]
        for index in range(1, count + 1):
            invocation = deepcopy(template)
            invocation["id"] = f"{prefix}-{index}-{suffix}"
            manifest["invocations"].append(invocation)
    updated = regenerate(repo_root=_REPO_ROOT, manifest=manifest, additions=())
    fixed = [
        name
        for name in manifest["coverage_contributors"]
        if not name.startswith(("coverage-general-", "coverage-solution-"))
    ]
    assert updated["coverage_contributors"] == [
        *(f"coverage-general-{index}" for index in range(1, general_shards + 1)),
        *fixed[:-1],
        *(f"coverage-solution-{index}" for index in range(1, solution_shards + 1)),
        fixed[-1],
    ]


@pytest.mark.parametrize(
    ("defect", "expected_exit"),
    [("none", 0), ("missing", 1), ("empty", 1), ("unexpected", 1)],
)
def test_coverage_manifest_requires_the_exact_nonempty_population(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str, expected_exit: int
) -> None:
    """Missing, empty and additional artifacts each block coverage publication."""
    from tests.ci import check_coverage_manifest  # noqa: PLC0415

    expected = ("coverage-general-1", "coverage-general-5")
    for name in expected:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "coverage.xml").write_text("<coverage/>\n")
    if defect == "missing":
        (tmp_path / expected[-1]).rename(tmp_path.parent / "missing-contributor")
    elif defect == "empty":
        (tmp_path / expected[-1] / "coverage.xml").write_text("")
    elif defect == "unexpected":
        directory = tmp_path / "coverage-unrecorded"
        directory.mkdir()
        (directory / "coverage.xml").write_text("<coverage/>\n")
    monkeypatch.setattr(ci_workloads, "coverage_contributors", lambda: expected)
    assert check_coverage_manifest.main([str(tmp_path)]) == expected_exit


@pytest.mark.parametrize(
    ("invocation_id", "stray"),
    [
        (None, None),
        (
            "eight-device-agent-parallel-model-fp64-linux",
            "tests/simulation/test_agent_batching.py",
        ),
        ("rest-slow-fp64-linux", "tests/simulation/test_shock_paths_mesh.py"),
    ],
    ids=["committed", "not-named", "eight-device-file-below-a-named-directory"],
)
def test_check_refuses_a_file_its_step_does_not_pass_to_pytest(
    *,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    invocation_id: str | None,
    stray: str | None,
) -> None:
    """A file assigned to a step whose command does not select it fails `--check`.

    `tests/conftest.py` drops an eight-device file from collection unless the
    command names it, so a directory above it does not select it. The case
    without a stray file is the committed manifest against the committed
    workflow, so it also fails while the repository holds such an assignment.
    """
    from tests.ci.generate_ci_workloads import main  # noqa: PLC0415

    for path in (_REPO_ROOT / "tests").rglob("test_*.py"):
        copy = tmp_path / path.relative_to(_REPO_ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.touch()
    workflow = tmp_path / _WORKFLOW_PATH.relative_to(_REPO_ROOT)
    workflow.parent.mkdir(parents=True)
    workflow.write_text(_workflow_text(), encoding="utf-8")
    manifest = json.loads(ci_workloads.MANIFEST_PATH.read_text(encoding="utf-8"))
    if stray is not None:
        invocation = next(
            inv for inv in manifest["invocations"] if inv["id"] == invocation_id
        )
        invocation["files"].append(stray)
    (tmp_path / "tests/ci/ci-workloads.json").write_text(
        ci_workloads.dump_manifest(manifest), encoding="utf-8"
    )

    exit_code = main(["--check", "--repo-root", str(tmp_path)])

    output = capsys.readouterr().out
    if stray is None:
        assert exit_code == 0, output
    else:
        assert exit_code == 1, output
        assert f"{invocation_id}: {stray}" in output


@pytest.mark.parametrize(
    ("arguments", "passed"),
    [
        ("tests/test_a.py", True),
        ("tests/test_a.py::test_one", True),
        ("tests/test_b.py  # not tests/test_a.py", False),
        ("tests --ignore tests/test_a.py", False),
        ("tests/test_b.py --deselect tests/test_a.py::test_one", False),
    ],
)
def test_only_a_collection_target_passes_a_file_to_pytest(
    *, arguments: str, passed: bool
) -> None:
    """A file named in a comment or as an option's value is not passed."""
    from tests.ci.generate_ci_workloads import (  # noqa: PLC0415
        files_not_passed_to_pytest,
    )

    manifest: ci_workloads.WorkloadManifest = {
        **ci_workloads.load_manifest(),
        "invocations": [
            {"id": "one", "job": "job", "step": "step", "files": ["tests/test_a.py"]}
        ],
    }
    run = f"pixi run -e tests-cpu pytest {arguments}"
    workflow: Workflow = {"jobs": {"job": {"steps": [{"name": "step", "run": run}]}}}

    missing = files_not_passed_to_pytest(manifest=manifest, workflow=workflow)

    assert missing == (() if passed else (("one", "tests/test_a.py"),))
