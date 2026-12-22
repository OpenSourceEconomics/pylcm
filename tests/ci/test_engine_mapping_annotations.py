from pathlib import Path

import pytest

from tests.ci import lcm_annotations
from tests.ci.engine_mapping_annotations import (
    ENGINE,
    check,
    count_source,
)
from tests.ci.lcm_annotations import (
    CHECKED_FROZENDICT_ALIAS,
    CHECKED_FROZENDICT_MODULE,
    SourceText,
)

IMPORT = "from collections.abc import Mapping\n"

COUNTED = (
    pytest.param(
        IMPORT + "object.__setattr__(f, '__annotations__', "
        "{**dict(a=int), 'x': Mapping[str, int]})\n",
        (2,),
        id="object-setattr-unpacked-dict-call",
    ),
    pytest.param(
        IMPORT + "setattr(f, '__annotations__', dict(x=Mapping[str, int]))\n",
        (2,),
        id="setattr-dict-call",
    ),
    pytest.param(
        IMPORT + "f.__annotations__.update(x=Mapping[str, int])\n",
        (2,),
        id="annotations-update",
    ),
    pytest.param(
        IMPORT + "f.__annotations__ = {**{'y': int}, 'return': Mapping[str, int]}\n",
        (2,),
        id="annotations-unpacked-dict",
    ),
    pytest.param(
        "from collections.abc import Mapping as Operand\n"
        "def use(*, x: Operand[str, int]) -> int: ...\n"
        "def helper() -> None:\n    from builtins import int as Operand\n",
        (2,),
        id="nested-import-keeps-the-module-binding",
    ),
    pytest.param(
        "from typing import ParamSpec as Parameters, Mapping as Table\n"
        "P = Parameters('P', default=[Table[str, int]])",
        (2,),
        id="legacy-paramspec-default",
    ),
    pytest.param(
        "import typing as tp\n"
        "Ts = tp.TypeVarTuple('Ts', default=tp.Unpack[tuple[tp.Mapping[str, int]]])",
        (2,),
        id="legacy-typevartuple-default",
    ),
    pytest.param(
        IMPORT + "def f(): ...\nf.__annotations__: dict[str, str] = "
        "{'return': 'Mapping[str, int]'}",
        (3,),
        id="generated-annotated-dictionary",
    ),
    pytest.param(
        IMPORT + "def f(): ...\nf.__annotations__['return']: str = 'Mapping[str, int]'",
        (3,),
        id="generated-annotated-entry",
    ),
    pytest.param(
        "from typing import cast as narrow, Mapping as Table\n"
        "value = narrow(typ='Table[str, int]', val={})",
        (2,),
        id="renamed-keyword-cast",
    ),
    pytest.param(IMPORT + "class C[T = Mapping[str, int]]: ...", (2,), id="class"),
    pytest.param(IMPORT + "type C[T = Mapping[str, int]] = tuple[T]", (2,), id="alias"),
    pytest.param(
        "from typing import Mapping, TypeVar as Parameter\n"
        "T = Parameter('T', Mapping, str)\n"
        "U = Parameter('U', bound=Mapping[str, int], default='Mapping[str, int]')",
        (2, 3, 3),
        id="legacy-type-parameters",
    ),
    pytest.param(
        IMPORT + "def f(): ...\nf.__annotations__ = {'return': Mapping[str, int]}",
        (3,),
        id="generated-dictionary",
    ),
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
        "import collections.abc as abc\nx: abc.Mapping[str, int]\n",
        (2,),
        id="collections-abc-alias",
    ),
    pytest.param(
        "import collections as c\nx: c.abc.Mapping[str, int]\n"
        "y: 'c.abc.MutableMapping[str, int]'",
        (2, 3),
        id="collections-root-alias",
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
    pytest.param(IMPORT + "x = cast('Mapping[str, int]', y)\n", (2,), id="cast-target"),
    pytest.param(
        "from typing import cast as narrow, Mapping as M\nx = narrow(M[str, int], y)",
        (2,),
        id="cast-alias",
    ),
    pytest.param(
        "import typing as t\nx = t.cast(t.Mapping[str, int], y)",
        (2,),
        id="qualified-cast",
    ),
    pytest.param(IMPORT + "T = Mapping[str, int]", (2,), id="implicit-alias"),
    pytest.param(IMPORT + "def f[T: Mapping](): ...", (2,), id="bound"),
    pytest.param(
        IMPORT + "f(return_annotation='Mapping[str, int]')", (2,), id="generated"
    ),
)

NOT_COUNTED = (
    pytest.param(
        "import unrelated as c\nx: c.abc.Mapping[str, int]",
        id="unrelated-abc-attribute",
    ),
    pytest.param(
        "import collections as c\nok = isinstance(value, c.abc.Mapping)",
        id="collections-alias-runtime-check",
    ),
    pytest.param(
        IMPORT + "from typing import ParamSpec, Annotated as Marked, Literal as Tag\n"
        "P = ParamSpec('P', default=[Tag['Mapping'], "
        "Marked[int, 'Mapping[str, int]']])",
        id="legacy-paramspec-default-metadata",
    ),
    pytest.param(
        IMPORT + "from typing import TypeVarTuple, Unpack, Literal as Tag\n"
        "Ts = TypeVarTuple('Ts', default=Unpack[tuple[Tag['Mapping']]])",
        id="legacy-typevartuple-default-metadata",
    ),
    pytest.param(IMPORT + "class Table(Mapping[str, int]): ...", id="base-class"),
    pytest.param(
        IMPORT + "from typing import Literal as Tag\nx: Tag['Mapping']",
        id="aliased-literal",
    ),
    pytest.param(
        IMPORT + "from typing import Annotated\nx: Annotated[int, 'Mapping[str, int]']",
        id="annotated-metadata",
    ),
    pytest.param(
        IMPORT + "from typing import Literal\nx: Literal['Mapping']",
        id="imported-literal",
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
def test_noqa_with_reason_still_counts(comment: str) -> None:
    source = f"{IMPORT}x: Mapping[str, int]  {comment}\n"
    assert count_source(source=source).lines == (2,)


@pytest.mark.parametrize("annotation", ["int", "Mapping[str, int]"])
def test_any_exemption_is_a_finding(annotation: str) -> None:
    result = count_source(source=IMPORT + f"x: {annotation}  # noqa: EMA001\n")
    assert result.findings == (
        "2: EMA002 engine mapping annotations cannot be exempted",
    )


def test_checks_every_engine_file(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = tmp_path / ENGINE
    (engine / "sub").mkdir(parents=True)
    (engine / "a.py").write_text("x: frozendict[str, int]", encoding="utf-8")
    (tmp_path / "outside.py").write_text(IMPORT + "x: Mapping", encoding="utf-8")
    assert check(root=tmp_path) == 0
    (engine / "sub/new.py").write_text(
        IMPORT + "x: Mapping  # noqa: EMA001 - attempted exemption", encoding="utf-8"
    )
    assert check(root=tmp_path) == 1
    out = capsys.readouterr().out
    assert "src/_lcm/sub/new.py:2: EMA001" in out
    assert "src/_lcm/sub/new.py:2: EMA002" in out


@pytest.mark.parametrize(
    ("imports", "spelling"),
    [
        (IMPORT, "Mapping"),
        ("from typing import Mapping as Table\n", "Table"),
        ("import typing as tp\n", "tp.Mapping"),
        ("import collections.abc as abc\n", "abc.Mapping"),
        ("import collections as c\n", "c.abc.Mapping"),
        ("import collections as c\n", "c.abc.MutableMapping"),
        ("from collections import abc as a\n", "a.MutableMapping"),
    ],
)
@pytest.mark.parametrize(
    "form",
    [
        "def identity[T = {name}[str, int]](value: T) -> T: return value",
        "value = cast(typ={name}[str, int], val={{}})",
    ],
)
def test_mapping_aliases_in_type_operands(
    *, imports: str, spelling: str, form: str
) -> None:
    source = imports + "from typing import cast\n" + form.format(name=spelling)
    result = count_source(source=source)
    assert (result.lines, result.findings) == ((3,), ())


def test_keyword_cast_rejects_exemptions() -> None:
    source = (
        "from typing import cast, Mapping\n"
        "x = cast(typ=Mapping[str, int], val={})  # noqa: EMA001 - attempted exemption"
    )
    result = count_source(source=source)
    assert (result.lines, result.findings) == (
        (2,),
        ("2: EMA002 engine mapping annotations cannot be exempted",),
    )


_CHECKED_FROZENDICT_MODULE_TEXT = (
    "from collections.abc import Mapping\n"
    "from typing import TYPE_CHECKING, Annotated, TypeVar\n"
    "\n"
    "from beartype.vale import IsInstance\n"
    "\n"
    "if TYPE_CHECKING:\n"
    "    type CheckedFrozenDict[K, V] = frozendict[K, V]\n"
    "else:\n"
    "    _K = TypeVar('_K')\n"
    "    _V = TypeVar('_V')\n"
    f"    {CHECKED_FROZENDICT_ALIAS}\n"
)
_CHECKED_FROZENDICT_LINE = 11


@pytest.mark.parametrize(
    "definition",
    [
        pytest.param(CHECKED_FROZENDICT_ALIAS, id="the-checked-frozendict-alias"),
        pytest.param(
            "LooseDict = Annotated[Mapping[_K, _V], IsInstance[frozendict]]",
            id="another-name",
        ),
    ],
)
def test_an_alias_outside_the_engine_typing_module_is_counted(definition: str) -> None:
    source = (
        "from collections.abc import Mapping\nfrom typing import Annotated\n"
        f"from beartype.vale import IsInstance\n{definition}\n"
    )
    assert count_source(source=source).lines == (4,)


def test_the_sanctioned_definition_is_not_counted_only_where_it_belongs(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "typing.py"
    monkeypatch.setattr(lcm_annotations, "CHECKED_FROZENDICT_MODULE", path.resolve())
    renamed = _CHECKED_FROZENDICT_MODULE_TEXT.replace(
        "import Mapping\n", "import MutableMapping as Mapping\n"
    )

    assert count_source(source=_CHECKED_FROZENDICT_MODULE_TEXT, path=path).lines == ()
    assert count_source(source=_CHECKED_FROZENDICT_MODULE_TEXT).lines == (
        _CHECKED_FROZENDICT_LINE,
    )
    assert count_source(source=renamed, path=path).lines == (_CHECKED_FROZENDICT_LINE,)


def test_the_engine_typing_module_passes_only_through_the_sanction(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = CHECKED_FROZENDICT_MODULE.read_text()
    (line,) = (
        number
        for number, text in enumerate(source.splitlines(), start=1)
        if text.startswith(f"    {CHECKED_FROZENDICT_ALIAS}")
    )
    assert count_source(source=source, path=CHECKED_FROZENDICT_MODULE).lines == ()

    monkeypatch.setattr(
        lcm_annotations, "CHECKED_FROZENDICT_MODULE", tmp_path / "typing.py"
    )

    assert count_source(source=source, path=CHECKED_FROZENDICT_MODULE).lines == (line,)
