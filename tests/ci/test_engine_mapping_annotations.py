import json
from pathlib import Path

import pytest

from tests.ci.engine_mapping_annotations import (
    BASELINE,
    ENGINE,
    check,
    count_source,
)
from tests.ci.precise_annotations import SourceText

IMPORT = "from collections.abc import Mapping\n"

COUNTED = (
    pytest.param(
        IMPORT + "def f(m: Mapping[str, int]) -> None: ...\n",
        (2,),
        id="parameter",
    ),
    pytest.param(
        IMPORT + "def f() -> Mapping[str, int]: ...\n",
        (2,),
        id="return",
    ),
    pytest.param(
        "from typing import MutableMapping\nx: MutableMapping[str, int] = {}\n",
        (2,),
        id="variable-typing-mutable",
    ),
    pytest.param(
        IMPORT + "class C:\n    x: Mapping[str, int]\n",
        (3,),
        id="attribute",
    ),
    pytest.param(
        IMPORT + "type T = Mapping[str, Mapping[str, int]]\n",
        (2, 2),
        id="nested-in-type-alias",
    ),
    pytest.param(
        "import collections.abc\nx: collections.abc.Mapping[str, int]\n",
        (2,),
        id="collections-abc-attribute",
    ),
    pytest.param(
        "import typing\nx: typing.MutableMapping[str, int]\n", (2,), id="typing"
    ),
    pytest.param(
        "import typing as t\nx: t.Mapping[str, int]\n", (2,), id="typing-alias"
    ),
    pytest.param(
        "from collections import abc\nx: abc.Mapping[str, int]\n",
        (2,),
        id="abc-module",
    ),
    pytest.param(
        "from collections.abc import Mapping as M\nx: M[str, int]\n",
        (2,),
        id="renamed-import",
    ),
    pytest.param(
        IMPORT + "x: 'Mapping[str, int] | None'\n",
        (2,),
        id="string-annotation",
    ),
    pytest.param(
        IMPORT + "def f(\n    *a: int,\n    **k: Mapping[str, int],\n) -> None: ...\n",
        (4,),
        id="kwargs",
    ),
)

NOT_COUNTED = (
    pytest.param(
        IMPORT + "x = cast('Mapping[str, int]', y)\n",
        id="cast-target",
    ),
    pytest.param(
        IMPORT + "ok = isinstance(x, Mapping)\n",
        id="isinstance",
    ),
    pytest.param("x: frozendict[str, int]\n", id="frozendict"),
    pytest.param("class Mapping: ...\nx: Mapping\n", id="local-class"),
    pytest.param(
        "from typing import Literal\nx: Literal['Mapping']\n", id="literal-string"
    ),
)


@pytest.mark.parametrize(("source", "lines"), COUNTED)
def test_counts_each_mapping_annotation(
    *, source: SourceText, lines: tuple[int, ...]
) -> None:
    assert count_source(source=source).lines == lines


@pytest.mark.parametrize("source", NOT_COUNTED)
def test_ignores_what_is_not_a_mapping_annotation(source: SourceText) -> None:
    assert count_source(source=source).lines == ()


@pytest.mark.parametrize(
    "comment",
    [
        "# noqa: EMA001 - a protocol argument",
        "# noqa: E501, EMA001 -- beside another linter",
        "# noqa: EMA001 — boundary",
    ],
)
def test_noqa_with_reason_exempts_the_use(comment: str) -> None:
    source = f"{IMPORT}x: Mapping[str, int]  {comment}\n"
    assert count_source(source=source) == count_source(source="")


def test_noqa_without_reason_counts_and_is_a_finding() -> None:
    count = count_source(source=IMPORT + "x: Mapping[str, int]  # noqa: EMA001\n")
    assert count.lines == (2,)
    assert count.findings == (
        "2: EMA001 `# noqa: EMA001` needs a reason: `# noqa: EMA001 - <why>`",
    )


def test_stale_noqa_is_a_finding() -> None:
    count = count_source(source="x: int  # noqa: EMA001 - nothing here\n")
    assert count.lines == ()
    assert count.findings == (
        (
            "1: EMA002 `# noqa: EMA001` matches no `Mapping` annotation on this "
            "line; remove it"
        ),
    )


def _tree(*, tmp_path: Path, uses: dict[str, int], baseline: dict[str, int]) -> Path:
    """Write engine files with `uses[name]` annotations each, and a baseline."""
    for name, n in uses.items():
        path = tmp_path / ENGINE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "from collections.abc import Mapping\n"
            + "".join(f"x{i}: Mapping[str, int]\n" for i in range(n))
        )
    (tmp_path / BASELINE).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / BASELINE).write_text(json.dumps(baseline))
    return tmp_path


def _baseline(root: Path) -> dict[str, int]:
    return json.loads((root / BASELINE).read_text())


def test_counts_at_the_baseline_pass(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _tree(
        tmp_path=tmp_path, uses={"a.py": 2, "b.py": 0}, baseline={"src/_lcm/a.py": 2}
    )
    assert check(root=root, update=False) == 0
    assert capsys.readouterr().out == ""


def test_over_the_baseline_fails_with_every_line(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _tree(tmp_path=tmp_path, uses={"a.py": 3}, baseline={"src/_lcm/a.py": 2})
    assert check(root=root, update=False) == 1
    out = capsys.readouterr().out
    assert "src/_lcm/a.py: EMA001 3 `Mapping` annotations, baseline 2" in out
    assert "uses on lines 2, 3, 4" in out


def test_a_file_absent_from_the_baseline_has_baseline_zero(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _tree(tmp_path=tmp_path, uses={"sub/new.py": 1}, baseline={})
    assert check(root=root, update=False) == 1
    assert "src/_lcm/sub/new.py: EMA001 1 `Mapping` annotations, baseline 0" in (
        capsys.readouterr().out
    )


def test_under_the_baseline_fails_until_it_is_updated(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _tree(
        tmp_path=tmp_path,
        uses={"a.py": 1},
        baseline={"src/_lcm/a.py": 2, "src/_lcm/gone.py": 4},
    )
    assert check(root=root, update=False) == 1
    out = capsys.readouterr().out
    assert "src/_lcm/a.py: 1 `Mapping` annotations, baseline 2" in out
    assert "src/_lcm/gone.py: 0 `Mapping` annotations, baseline 4" in out
    assert check(root=root, update=True) == 0
    assert _baseline(root) == {"src/_lcm/a.py": 1}
    assert check(root=root, update=False) == 0


def test_update_refuses_to_raise_a_count(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = {"src/_lcm/a.py": 1, "src/_lcm/b.py": 3}
    root = _tree(tmp_path=tmp_path, uses={"a.py": 2, "b.py": 1}, baseline=baseline)
    assert check(root=root, update=True) == 1
    assert "src/_lcm/a.py: EMA001 2 `Mapping` annotations, baseline 1" in (
        capsys.readouterr().out
    )
    assert _baseline(root) == baseline
