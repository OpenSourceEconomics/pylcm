from pathlib import Path

import pytest

from tests.ci.immutable_boundaries import (
    BoundaryViolation,
    find_boundary_violations,
    main,
)

REFUSED = (
    pytest.param(
        "def f(*, x: dict[str, int]) -> None: ...", [(1, "IMM001")], id="param"
    ),
    pytest.param("def f() -> list[int]: ...", [(1, "IMM001")], id="return"),
    pytest.param("class C:\n    x: set[int]\n", [(2, "IMM001")], id="class-attribute"),
    pytest.param(
        "from dataclasses import dataclass\n@dataclass(frozen=True)\n"
        "class C:\n    x: 'bytearray'\n",
        [(4, "IMM001")],
        id="dataclass-string-attribute",
    ),
    pytest.param(
        "class C:\n    def __init__(self) -> None:\n        self.x: list[int] = []\n",
        [(3, "IMM001")],
        id="self-attribute",
    ),
    pytest.param("X: dict[str, int] | None = None\n", [(1, "IMM001")], id="module"),
    pytest.param(
        "from collections import defaultdict, deque, OrderedDict, Counter\n"
        "def f(*, a: defaultdict[str, int], b: deque[int], c: OrderedDict[str, int],"
        " d: Counter[str]) -> None: ...",
        [(2, "IMM001")] * 4,
        id="collections",
    ),
    pytest.param(
        "from collections.abc import MutableMapping, MutableSequence, MutableSet\n"
        "def f(\n    *,\n    a: MutableMapping[str, int],\n"
        "    b: MutableSequence[int],\n"
        "    c: MutableSet[int],\n) -> None: ...",
        [(4, "IMM001"), (5, "IMM001"), (6, "IMM001")],
        id="mutable-abcs",
    ),
    pytest.param(
        "from collections.abc import Mapping, Sequence, Collection\n"
        "from collections.abc import Set as AbstractSet\n"
        "def f(*, a: Mapping[str, int], b: Sequence[int], c: Collection[int],"
        " d: AbstractSet[int]) -> None: ...",
        [(3, "IMM001")] * 4,
        id="abstract-abcs-renamed",
    ),
    pytest.param(
        "import collections.abc as cabc\nimport typing as t\n"
        "def f(*, a: cabc.Mapping[str, int], b: t.List[int]) -> None: ...",
        [(3, "IMM001")] * 2,
        id="module-attributes",
    ),
    pytest.param(
        "from collections.abc import Iterable\n"
        "def f(*, xs: Iterable[int]) -> None: ...",
        [(2, "IMM001")],
        id="iterable-param",
    ),
    pytest.param(
        "from collections.abc import Iterable\n"
        "def f() -> tuple[Iterable[int], ...]: ...",
        [(2, "IMM001")],
        id="iterable-nested-in-return",
    ),
    pytest.param(
        "from collections.abc import Iterator\n"
        "def f() -> Iterator[dict[str, int]]: ...",
        [(2, "IMM001")],
        id="iterator-yielding-dicts",
    ),
    pytest.param(
        "from collections.abc import Callable\n"
        "def f(*, g: Callable[..., dict[str, int]]) -> None: ...",
        [(2, "IMM001")],
        id="callable-result",
    ),
    pytest.param(
        "from collections.abc import Callable\n"
        "def f(*, g: Callable[[list[int]], int]) -> None: ...",
        [(2, "IMM001")],
        id="callable-argument",
    ),
    pytest.param(
        "def f(*, x: tuple[frozenset[int], 'list[str]']) -> None: ...",
        [(1, "IMM001")],
        id="nested-string",
    ),
    pytest.param(
        "from typing import Annotated\n"
        "def f(*, x: Annotated[dict[str, int], 'meta']) -> None: ...",
        [(2, "IMM001")],
        id="annotated",
    ),
    pytest.param(
        "def f[T](*, xs: list[T]) -> T: ...", [(1, "IMM001")], id="pep695-function"
    ),
    pytest.param(
        "def f[T: dict[str, int]](*, x: T) -> T: ...",
        [(1, "IMM001")],
        id="pep695-bound",
    ),
    pytest.param("type Rows = list[int]\n", [(1, "IMM002")], id="alias-statement"),
    pytest.param(
        "type Table[K] = frozendict[K, set[int]]\n",
        [(1, "IMM002")],
        id="alias-generic-nested",
    ),
    pytest.param(
        "from typing import TypeAlias\nRows: TypeAlias = 'dict[str, int]'\n",
        [(2, "IMM002")],
        id="alias-typealias",
    ),
    pytest.param("Rows = dict[str, int]\n", [(1, "IMM002")], id="alias-assignment"),
    pytest.param(
        "type Rows = list[int]\ndef f(*, rows: Rows) -> Rows: ...\n",
        [(1, "IMM002")],
        id="alias-uses-not-reported",
    ),
    pytest.param(
        "from dataclasses import dataclass, field\n@dataclass\nclass C:\n"
        "    x: frozendict[str, int] = field(default_factory=dict)\n",
        [(4, "IMM003")],
        id="default-factory",
    ),
    pytest.param(
        "from dataclasses import field\nfrom collections import defaultdict\n"
        "class C:\n    x: tuple[int, ...] = field(default_factory=lambda: [1])\n"
        "    y: tuple[int, ...] = field(default_factory=defaultdict)\n",
        [(4, "IMM003"), (5, "IMM003")],
        id="default-factory-lambda-and-collections",
    ),
    pytest.param(
        "class C:\n    x: tuple[int, ...] = []\n    y = {}\n",
        [(2, "IMM003"), (3, "IMM003")],
        id="mutable-literal-default",
    ),
    pytest.param(
        "_CACHE = {}\n_NAMES = []\n_SEEN = set()\n_ROWS = dict(a=1)\n",
        [(1, "IMM004"), (2, "IMM004"), (3, "IMM004"), (4, "IMM004")],
        id="module-state",
    ),
    pytest.param(
        "import weakref\nfrom collections import defaultdict\n"
        "_A = weakref.WeakValueDictionary()\n_B = defaultdict(list)\n"
        "_C = {k: 1 for k in 'ab'}\n",
        [(3, "IMM004"), (4, "IMM004"), (5, "IMM004")],
        id="module-state-constructors",
    ),
    pytest.param(
        "try:\n    _A = {}\nexcept ImportError:\n    _A = []\n",
        [(2, "IMM004"), (4, "IMM004")],
        id="module-state-in-block",
    ),
    pytest.param(
        "_CACHE: dict[str, int] = {}\n",
        [(1, "IMM004"), (1, "IMM001")],
        id="annotated-module-state",
    ),
    pytest.param(
        "from typing import TypedDict\nclass Row(TypedDict):\n"
        "    names: list[str]\n    table: dict[str, int]\n",
        [(2, "IMM005")],
        id="typed-dict",
    ),
    pytest.param(
        "import typing\nRow = typing.TypedDict('Row', {'a': int})\n",
        [(2, "IMM005")],
        id="typed-dict-functional",
    ),
)

ALLOWED = (
    pytest.param(
        "def f(*, x: tuple[int, ...], y: frozenset[str], z: frozendict[str, int])"
        " -> tuple[frozendict[str, int], ...]: ...",
        id="immutable-control",
    ),
    pytest.param(
        "def f(*args: list[int], **kwargs: dict[str, int]) -> None: ...", id="varargs"
    ),
    pytest.param(
        "def f() -> None:\n    x: dict[str, int] = {}\n    y = []\n    del x, y\n",
        id="locals",
    ),
    pytest.param(
        "import numpy as np\ndef f(*, a: np.ndarray) -> np.ndarray: ...", id="ndarray"
    ),
    pytest.param("def f(*, kind: type[dict]) -> None: ...", id="type-of-dict"),
    pytest.param(
        "from typing import Literal\ndef f(*, kind: Literal['dict']) -> None: ...",
        id="literal",
    ),
    pytest.param(
        "from collections.abc import Iterable\ndef f() -> Iterable[int]: ...",
        id="iterable-return",
    ),
    pytest.param(
        "from collections.abc import Iterator, Generator\n"
        "def f(*, it: Iterator[int]) -> Generator[int, None, None]: ...",
        id="iterator-generator",
    ),
    pytest.param("__all__ = ['f', 'g']\n", id="dunder-all"),
    pytest.param(
        "_NAMES = ('a',)\n_SET = frozenset({'a'})\n_MAP = frozendict({'a': 1})\n",
        id="immutable-module-state",
    ),
    pytest.param(
        "from dataclasses import dataclass, field\n@dataclass\nclass C:\n"
        "    x: frozendict[str, int] = field(default_factory=lambda: frozendict({}))\n"
        "    y: tuple[int, ...] = field(default_factory=tuple)\n",
        id="immutable-default-factory",
    ),
    pytest.param(
        "type Rows = tuple[int, ...]\nNames = frozenset[str]\n", id="immutable-alias"
    ),
    pytest.param(
        "from typing import NamedTuple\nclass P(NamedTuple):\n    x: tuple[int, ...]\n",
        id="named-tuple",
    ),
)


@pytest.mark.parametrize(("text", "expected"), REFUSED)
def test_refused_construct_is_reported(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """Each refused construct is reported once per offending annotation or value."""
    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == expected


@pytest.mark.parametrize("text", ALLOWED)
def test_allowed_construct_passes(*, tmp_path: Path, text: str) -> None:
    """Immutable annotations, locals and the exempt positions report nothing."""
    assert _violations(tmp_path=tmp_path, text=text) == ()


CAST = "from typing import cast\n"

CASTS = (
    pytest.param(
        CAST + "def f() -> None:\n    x = cast(frozendict[str, int], {})\n",
        [(3, "IMM007")],
        id="display-in-function",
    ),
    pytest.param(
        CAST + "x = cast('tuple[int, ...]', [1, 2])\n",
        [(2, "IMM007")],
        id="string-target-list",
    ),
    pytest.param(
        CAST + "x = cast(frozenset[int], {i for i in range(3)})\n",
        [(2, "IMM007")],
        id="set-comprehension",
    ),
    pytest.param(
        CAST + "x = cast(tuple[int, ...], [i for i in range(3)])\n",
        [(2, "IMM007")],
        id="list-comprehension",
    ),
    pytest.param(
        CAST + "x = cast(frozendict[str, int], {k: 1 for k in 'ab'})\n",
        [(2, "IMM007")],
        id="dict-comprehension",
    ),
    pytest.param(
        "from collections import defaultdict\n" + CAST + "x = cast(\n"
        "    frozendict[str, list[int]],\n    defaultdict(list),\n)\n",
        [(3, "IMM007")],
        id="multi-line-constructor",
    ),
    pytest.param(
        CAST + "x = cast(tuple[int, ...] | None, list(range(3)))\n",
        [(2, "IMM007")],
        id="union-target-constructor",
    ),
    pytest.param(
        "from typing import cast as c\nx = c(frozendict[str, int], dict(a=1))\n",
        [(2, "IMM007")],
        id="aliased-import",
    ),
    pytest.param(
        "import typing\nx = typing.cast(frozenset[int], set())\n",
        [(2, "IMM007")],
        id="module-attribute",
    ),
    pytest.param(
        CAST + "def f(*, y: int) -> None:\n    x = cast(frozendict[str, int], y)\n",
        [(3, "IMM008")],
        id="opaque-value",
    ),
    pytest.param(
        CAST + "x = cast('Callable[..., frozendict[str, X]]', g)\n",
        [(2, "IMM008")],
        id="nested-string-target",
    ),
    pytest.param(
        CAST + "x = cast(\n    tuple[int, ...],\n    g(),\n)\n",
        [(2, "IMM008")],
        id="multi-line-opaque",
    ),
    pytest.param(
        "import typing as t\nx = t.cast(typ='tuple[int]', val=g())\n",
        [(2, "IMM008")],
        id="keyword-arguments",
    ),
)

UNREPORTED_CASTS = (
    pytest.param(CAST + "x = cast(int, {})\n", id="target-without-immutable"),
    pytest.param(
        "def cast(t: int, v: int) -> int:\n    return v\n"
        "x = cast(frozendict[str, int], {})\n",
        id="local-cast",
    ),
    pytest.param(
        "from mylib import cast\nx = cast(frozendict[str, int], {})\n",
        id="foreign-cast",
    ),
)


@pytest.mark.parametrize(("text", "expected"), CASTS)
def test_cast_to_immutable_type_is_reported(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """A cast to a frozendict, tuple or frozenset is reported where it starts."""
    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == expected


@pytest.mark.parametrize("text", UNREPORTED_CASTS)
def test_other_cast_is_not_reported(*, tmp_path: Path, text: str) -> None:
    """A cast to another type, or a `cast` that is not typing's, reports nothing."""
    assert _violations(tmp_path=tmp_path, text=text) == ()


REASONED_CAST_NOQA = (
    CAST + "x = cast(tuple[int, ...], g())  # noqa: IMM008 - g returns a tuple\n",
    CAST + "x = cast(tuple[int, ...], [1])  # noqa: IMM007 - deliberate\n",
)


@pytest.mark.parametrize("text", REASONED_CAST_NOQA)
def test_cast_noqa_with_reason_silences(*, tmp_path: Path, text: str) -> None:
    """A reasoned noqa on the line where the cast starts silences it."""
    assert _violations(tmp_path=tmp_path, text=text) == ()


def test_cast_noqa_without_reason_keeps_the_finding(tmp_path: Path) -> None:
    """A cast noqa without a reason suppresses nothing."""
    text = CAST + "x = cast(tuple[int, ...], g())  # noqa: IMM008\n"

    (violation,) = _violations(tmp_path=tmp_path, text=text)

    assert (violation.code, violation.message.endswith("needs a reason")) == (
        "IMM008",
        True,
    )


def test_unused_cast_noqa_is_reported(tmp_path: Path) -> None:
    """A noqa naming a cast code on a line without that finding is an error."""
    text = CAST + "x = cast(int, g())  # noqa: IMM008 - stale\n"

    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == [(2, "IMM006")]


def test_noqa_with_reason_silences_the_finding(tmp_path: Path) -> None:
    """`# noqa: IMMxxx - <reason>` on the reported line silences that code."""
    text = "_CACHE = {}  # noqa: IMM004 - filled under a lock by `register`\n"

    assert _violations(tmp_path=tmp_path, text=text) == ()


def test_noqa_without_reason_keeps_the_finding_and_asks_for_one(
    tmp_path: Path,
) -> None:
    """A `# noqa: IMMxxx` without a reason suppresses nothing."""
    (violation,) = _violations(tmp_path=tmp_path, text="_CACHE = {}  # noqa: IMM004\n")

    assert (violation.code, violation.message.endswith("needs a reason")) == (
        "IMM004",
        True,
    )


def test_noqa_on_another_line_does_not_silence(tmp_path: Path) -> None:
    """Only the reported line carries the suppression."""
    text = (
        "def f(\n    *, x: dict[str, int]\n) -> None:  # noqa: IMM001 - wrong line\n"
        "    ...\n"
    )

    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == [
        (2, "IMM001"),
        (3, "IMM006"),
    ]


def test_unused_noqa_is_reported(tmp_path: Path) -> None:
    """A `# noqa` naming an IMM code that its line does not report is an error."""
    text = "_NAMES = ('a',)  # noqa: IMM004 - stale\n"

    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == [(1, "IMM006")]


def test_main_prints_path_line_column_code_and_message(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each finding is one `path:line:col CODE message` line and the run fails."""
    source = _write(tmp_path=tmp_path, text="def f(*, x: list[int]) -> None: ...\n")

    exit_code = main(paths=[source], summary=False)

    assert (exit_code, capsys.readouterr().out) == (
        1,
        (
            f"{source}:1:13 IMM001 param `x` names a mutable or abstract container: "
            "`list`\n"
        ),
    )


def test_main_passes_silently_without_findings(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A clean file exits 0 and prints nothing."""
    source = _write(tmp_path=tmp_path, text="X: tuple[int, ...] = ()\n")

    assert (main(paths=[source], summary=False), capsys.readouterr().out) == (0, "")


def test_main_summary_counts_per_code_and_per_file(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--summary` prints the counts per code and per file instead of the findings."""
    source = _write(tmp_path=tmp_path, text="_A = {}\n_B = []\ntype R = list[int]\n")

    exit_code = main(paths=[source], summary=True)

    assert (exit_code, capsys.readouterr().out) == (
        1,
        f"IMM002 1\nIMM004 2\n{source} 3\n3 findings in 1 files\n",
    )


def _write(*, tmp_path: Path, text: str) -> Path:
    source = tmp_path / "module.py"
    source.write_text(text)
    return source


def _violations(*, tmp_path: Path, text: str) -> tuple[BoundaryViolation, ...]:
    return find_boundary_violations(paths=[_write(tmp_path=tmp_path, text=text)])


def _summarize(violations: tuple[BoundaryViolation, ...]) -> list[tuple[int, str]]:
    return [(violation.line, violation.code) for violation in violations]
