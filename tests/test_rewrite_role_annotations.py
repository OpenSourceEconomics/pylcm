"""The rewrite tool finds the user's function and never fails quietly."""

import functools
import importlib.util
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

_TOOL = Path(__file__).parents[1] / "tools" / "rewrite_role_annotations.py"
_SPEC = importlib.util.spec_from_file_location("rewrite_role_annotations", _TOOL)
assert _SPEC is not None
assert _SPEC.loader is not None
tool = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tool)


def _user_function(wealth: float) -> float:
    return wealth


def _decorated(func: Callable[[float], float]) -> Callable[[float], float]:
    """A decorator that returns a function of its own, as a beartype claw does."""

    @functools.wraps(func)
    def wrapper(wealth: float) -> float:
        return func(wealth)

    return wrapper


def test_a_decorated_function_is_traced_to_the_function_the_user_wrote() -> None:
    assert tool._innermost(_decorated(_user_function)) is _user_function


def test_records_that_cannot_be_rewritten_are_counted_by_reason(
    tmp_path: Path,
) -> None:
    inside = tmp_path / "pkg" / "mod.py"
    inside.parent.mkdir()
    inside.write_text("")
    notebook = tmp_path / "pkg" / "notes.ipynb"
    notebook.write_text("")
    outside = Path(__file__)
    records = [
        (str(inside), 3, "wealth", "ContinuousState"),
        ("<@beartype(pkg.mod.utility) at 0x7f>", 1, "wealth", "ContinuousState"),
        (str(notebook), 1, "wealth", "ContinuousState"),
        (str(outside), 1, "wealth", "ContinuousState"),
    ]

    kept, dropped = tool.kept_records(records=records, root=tmp_path)

    assert kept == records[:1]
    assert dropped == {
        "no source file": 1,
        "not a .py file": 1,
        "source file outside the root": 1,
    }


def test_harmonize_leaves_a_name_the_models_read_under_different_aliases() -> None:
    text = (
        "def utility(consumption: ContinuousAction) -> FloatND:\n"
        "    return consumption\n\n\n"
        "def helper(consumption: FloatND) -> FloatND:\n"
        "    return consumption\n"
    )

    unchanged, n = tool.harmonize(text=text, skip=frozenset({"consumption"}))

    assert (unchanged, n) == (text, 0)


def test_a_run_that_records_violations_and_rewrites_nothing_fails(
    tmp_path: Path,
) -> None:
    records = tmp_path / "records"
    records.mkdir()
    (records / "1.jsonl").write_text(
        json.dumps(
            {
                "file": "<@beartype(pkg.mod.utility) at 0x7f>",
                "line": 1,
                "argument": "wealth",
                "expected": "ContinuousState",
            }
        )
        + "\n"
    )

    run = subprocess.run(  # noqa: S603 - the repository's own tool
        [
            sys.executable,
            str(_TOOL),
            "--root",
            str(tmp_path),
            "--records",
            str(records),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert run.returncode == 1
    assert "1  records dropped: no source file" in run.stdout
    assert "nothing was rewritten" in run.stdout
