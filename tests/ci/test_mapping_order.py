import re
from array import array
from pathlib import Path

import pytest

from tests.ci.mapping_order import (
    MappingOrderViolation,
    find_mapping_order_violations,
    main,
)

FINDINGS = (
    *(
        pytest.param(
            "def f(m: dict[str, float]):\n    view = m.values()\n"
            f"    return {expression}\n",
            [(3, "MOR003", "array")],
            id=f"array-{kind}",
        )
        for kind, expression in (
            ("values", "array('d', view)"),
            ("constructor", "asarray(view)"),
            ("keyword", "array(object=view)"),
            ("starred", "array('d', [*view])"),
            ("tuple", "stack((view,))"),
        )
    ),
    pytest.param(
        "def f(m: dict[int, float]):\n    return array('d', m)\n",
        [(2, "MOR003", "array")],
        id="array-mapping-keys",
    ),
    pytest.param(
        "def f(m: dict[str, int]):\n    view: ValuesView[int] = m.values()\n"
        "    return asarray(view)\n",
        [(3, "MOR003", "array")],
        id="array-annotated-view",
    ),
    pytest.param(
        "def f(m: dict[str, int]):\n    return array('d', m.values())\n",
        [(2, "MOR003", "array")],
        id="array-inline-view-once",
    ),
    pytest.param(
        "def f(m: dict[str, int]):\n"
        "    if isinstance(m, dict):\n        return tuple(m)\n    return ()\n",
        [(3, "MOR002", "tuple")],
        id="positive-mapping-branch",
    ),
    pytest.param(
        "def f(m: dict[str, int]):\n    assert isinstance(m, dict)\n"
        "    return tuple(m)",
        [(3, "MOR002", "tuple")],
        id="asserted-mapping",
    ),
    *(
        pytest.param(
            "def f(scores: dict[str, int]):\n"
            f"    return {consumer}({operand}, key=scores.__getitem__)",
            [(2, "MOR002", consumer)],
            id=f"tied-{consumer}-{kind}",
        )
        for consumer in ("min", "max", "sorted")
        for kind, operand in (
            ("list", "[name for name in scores]"),
            ("generator", "(name for name in scores)"),
            ("mapping", "scores"),
        )
    ),
    pytest.param(
        "def f(m: dict[str, int]):\n    first, second = m\n    return first, second",
        [(2, "MOR002", "unpack")],
        id="unpack-keys",
    ),
    pytest.param(
        "def f(names: dict[str, int], values: dict[str, int]):\n"
        "    return dict(zip(names, values.values(), strict=True))",
        [(2, "MOR002", "zip"), (2, "MOR002", "zip")],
        id="independent-mappings",
    ),
    pytest.param(
        "def f(m: dict[str, int]):\n    view = m.values()\n    return tuple(view)",
        [(3, "MOR002", "tuple")],
        id="aliased-view",
    ),
    pytest.param("f(*m.values())\n", [(1, "MOR001", "splat")], id="splat-values"),
    pytest.param("f(x, *m.keys())\n", [(1, "MOR001", "splat")], id="splat-keys"),
    pytest.param("t = tuple(m.values())\n", [(1, "MOR002", "tuple")], id="tuple"),
    pytest.param("t = list(m.items())\n", [(1, "MOR002", "list")], id="list"),
    pytest.param(
        "t = jnp.stack([v for v in m.values()])\n",
        [(1, "MOR003", "array")],
        id="array-comprehension",
    ),
    pytest.param(
        "t = np.meshgrid(*grids.values(), indexing='ij')\n",
        [(1, "MOR001", "splat")],
        id="splat-into-array",
    ),
    pytest.param(
        "t = asarray(\n    [f(v) for v in m.values()]\n)\n",
        [(2, "MOR003", "array")],
        id="multi-line",
    ),
    pytest.param(
        "for i, v in enumerate(m.values()):\n    pass\n",
        [(1, "MOR004", "enumerate")],
        id="enumerate",
    ),
    pytest.param(
        "t = tuple((n, f(v)) for n, v in arguments.items())\n",
        [(1, "MOR002", "tuple")],
        id="generator-over-items",
    ),
    pytest.param(
        "t = list(\n    k for k in m.keys() if k\n)\n",
        [(2, "MOR002", "list")],
        id="generator-over-keys",
    ),
    pytest.param(
        "t = [f(v) for v in m.values()]\n",
        [(1, "MOR002", "list")],
        id="list-comprehension-over-values",
    ),
    pytest.param(
        "for s, law in laws.items():\n    pass\nnames = tuple(laws)\n",
        [(3, "MOR002", "tuple")],
        id="bare-mapping-with-a-view-in-scope",
    ),
    pytest.param(
        "def f(*, m: Mapping[str, int]) -> list[str]:\n    return list(m)\n",
        [(2, "MOR002", "list")],
        id="bare-mapping-annotated",
    ),
    pytest.param(
        "def f(*, m: frozendict[str, int]) -> tuple[str, ...]:\n"
        "    return tuple(g(k) for k in m)\n",
        [(2, "MOR002", "tuple")],
        id="generator-over-bare-mapping",
    ),
    pytest.param(
        "m = {'a': 1}\nt = [k for k in m]\n",
        [(2, "MOR002", "list")],
        id="list-comprehension-over-assigned-dict",
    ),
    pytest.param(
        "class A:\n    grids: Mapping[str, int]\n\n"
        "    def f(self) -> tuple[str, ...]:\n        return tuple(self.grids)\n",
        [(5, "MOR002", "tuple")],
        id="bare-mapping-field",
    ),
    pytest.param(
        "def f(*, m: dict[str, int]) -> None:\n    for i, k in enumerate(m):\n"
        "        pass\n",
        [(2, "MOR004", "enumerate")],
        id="enumerate-bare-mapping",
    ),
    pytest.param(
        "def f(*, m: dict[str, int]) -> None:\n    g(*m)\n",
        [(2, "MOR001", "splat")],
        id="splat-bare-mapping",
    ),
)

ORDER_FREE = (
    *(
        pytest.param(
            "def f(m: dict[str, float], names: tuple[str, ...]):\n"
            "    view = m.values()\n"
            f"    return array('d', {operand})\n",
            id=f"array-{kind}",
        )
        for kind, operand in (
            ("named-comprehension", "[m[name] for name in names]"),
            ("named-tuple", "(m['b'], m['a'])"),
            ("named-get", "(m.get('a'),)"),
            ("length", "(len(view),)"),
            ("sorted", "sorted(view)"),
            ("declared", "names"),
        )
    ),
    pytest.param("(only,) = m.values()", id="singleton-view"),
    pytest.param("m = {}\nt = sorted(m.keys(), key=None)", id="natural-key-order"),
    pytest.param(
        "def f(scores: dict[str, int], names: tuple[str, ...]):\n"
        "    return min(names, key=scores.__getitem__)",
        id="explicit-tie-order",
    ),
    pytest.param("m = {}\nfound = name in m", id="membership"),
    pytest.param("s = sum(m.values())\n", id="reduction"),
    pytest.param("s = frozenset(m.items())\n", id="frozenset"),
    pytest.param("d = dict(m.items())\n", id="mapping-again"),
    pytest.param("t = tuple(m.values(default))\n", id="view-with-arguments"),
    pytest.param("t = tuple(m[name] for name in names)\n", id="explicit-names"),
    pytest.param("t = tuple(m)\n", id="bare-mapping-is-undecidable"),
    pytest.param("for v in m.values():\n    pass\n", id="loop"),
    pytest.param("t = jnp.sum(x)\n", id="array-without-view"),
    pytest.param("t = f(*names)\n", id="splat-of-a-sequence"),
    pytest.param("s = frozenset(v for v in m.values())\n", id="frozenset-generator"),
    pytest.param("s = {v for v in m.values()}\n", id="set-comprehension"),
    pytest.param("d = {k: f(v) for k, v in m.items()}\n", id="dict-comprehension"),
    pytest.param(
        "d = frozendict({k: f(v) for k, v in m.items()})\n",
        id="frozendict-comprehension",
    ),
    pytest.param("t = tuple(sorted(m.items()))\n", id="sorted-view"),
    pytest.param("m = {}\nt = tuple(sorted(m))\n", id="sorted-bare-mapping"),
    pytest.param("ok = any(f(v) for v in m.values())\n", id="any"),
    pytest.param("ok = all([f(v) for v in m.values()])\n", id="all-of-a-list"),
    pytest.param("s = sum(f(k) for k in m.keys())\n", id="sum"),
    pytest.param(
        "def f(*, m: Mapping[str, int]) -> dict[str, int]:\n    out = {}\n"
        "    for k in m:\n        out[k] = g(m[k])\n    return out\n",
        id="loop-filling-a-mapping",
    ),
    pytest.param(
        "def f(*, m: Mapping[str, int]) -> Array:\n"
        "    return jnp.stack([m[n] for n in names])\n",
        id="mapping-read-by-names-inside-an-array",
    ),
    pytest.param(
        "def f(m):\n    return m.items()\n\n\ndef g(m):\n    return tuple(m)\n",
        id="evidence-stays-in-its-function",
    ),
    pytest.param(
        "def f(*, m: Sequence[str]) -> tuple[str, ...]:\n    return tuple(m)\n",
        id="annotated-sequence",
    ),
    pytest.param(
        "def f(value):\n    if isinstance(value, Mapping):\n"
        "        return {k: f(v) for k, v in value.items()}\n"
        "    return tuple(f(v) for v in value)\n",
        id="spelling-narrowed-by-isinstance",
    ),
    pytest.param(
        "def f(*, m: dict[str, int]) -> None:\n    for k in tuple(m):\n"
        "        del m[k]\n",
        id="loop-over-a-snapshot",
    ),
)

NOQA_SUPPRESSIONS = (
    pytest.param(
        "def f(m: dict[str, int]):\n    view = m.values()\n"
        "    return array('d', view)  # noqa: MOR003 - declared boundary\n",
        id="suppress-at-array-consumer",
    ),
    pytest.param("t = tuple(m.keys())  # noqa: MOR002 - declaration order\n", id="one"),
    pytest.param(
        "t = tuple(m.keys())  # noqa: E501, MOR002 -- beside another linter\n",
        id="beside-another-code",
    ),
    pytest.param("t = tuple(m.keys())  # noqa: MOR002 — boundary\n", id="em-dash"),
)

NOQA_NON_SUPPRESSIONS = (
    pytest.param(
        "t = tuple(m.keys())  # noqa: MOR002\n",
        [(1, "MOR002", "tuple")],
        id="without-reason",
    ),
    pytest.param(
        "t = tuple(m.keys())  # noqa: MOR001 - another code\n",
        [(1, "MOR002", "tuple"), (1, "MOR005", "noqa")],
        id="another-code",
    ),
    pytest.param(
        "# noqa: MOR002 - on the line above\nt = tuple(m.keys())\n",
        [(1, "MOR005", "noqa"), (2, "MOR002", "tuple")],
        id="line-above",
    ),
    pytest.param(
        "t = sum(m.values())  # noqa: MOR002 - nothing to suppress\n",
        [(1, "MOR005", "noqa")],
        id="stale",
    ),
)


def test_array_positions_change_when_equal_mappings_are_reversed() -> None:
    """The same keyed contents can produce different numeric sequences."""

    def positions(mapping: dict[str, float]) -> list[float]:
        view = mapping.values()
        return array("d", view).tolist()  # noqa: MOR003 - intentional reversal witness

    forward = {"a": 1.0, "b": 2.0}
    reverse = {"b": 2.0, "a": 1.0}
    assert forward == reverse
    assert positions(forward) == [1.0, 2.0]
    assert positions(reverse) == [2.0, 1.0]


@pytest.mark.parametrize(("text", "expected"), FINDINGS)
def test_find_mapping_order_violations_reports_positions_taken_from_a_view(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str, str]]
) -> None:
    """A mapping view feeding a positional consumer is one finding at the view."""
    source = _write(tmp_path=tmp_path, text=text)

    assert _summarize(find_mapping_order_violations(paths=[source])) == expected


@pytest.mark.parametrize("text", ORDER_FREE)
def test_find_mapping_order_violations_ignores_order_free_uses(
    *, tmp_path: Path, text: str
) -> None:
    """Reductions, mappings, explicit names and bare iteration are not reported."""
    source = _write(tmp_path=tmp_path, text=text)

    assert find_mapping_order_violations(paths=[source]) == ()


@pytest.mark.parametrize("text", NOQA_SUPPRESSIONS)
def test_find_mapping_order_violations_honours_noqa_with_a_reason(
    *, tmp_path: Path, text: str
) -> None:
    """`# noqa: MORxxx - <reason>` on the finding's line suppresses that code."""
    source = _write(tmp_path=tmp_path, text=text)

    assert find_mapping_order_violations(paths=[source]) == ()


@pytest.mark.parametrize(("text", "expected"), NOQA_NON_SUPPRESSIONS)
def test_find_mapping_order_violations_keeps_findings_without_a_matching_noqa(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str, str]]
) -> None:
    """A noqa elsewhere, for another code, or without a reason suppresses nothing."""
    source = _write(tmp_path=tmp_path, text=text)

    assert _summarize(find_mapping_order_violations(paths=[source])) == expected


def test_find_mapping_order_violations_asks_for_the_reason_of_a_bare_noqa(
    tmp_path: Path,
) -> None:
    """A `# noqa: MORxxx` without a reason keeps the finding and asks for one."""
    source = _write(tmp_path=tmp_path, text="t = list(m.values())  # noqa: MOR002\n")

    (violation,) = find_mapping_order_violations(paths=[source])

    assert violation.detail.endswith(
        "; `# noqa: MOR002` needs a reason: `# noqa: MOR002 - <why>`"
    )


def test_find_mapping_order_violations_checks_iteration_only_where_opted_in(
    tmp_path: Path,
) -> None:
    """A file `iteration_files` does not match gets the view rules alone."""
    source = _write(
        tmp_path=tmp_path,
        text="a = tuple(m.values())\nb = tuple(f(v) for v in m.values())\n"
        "c = tuple(m)\nd = jnp.stack([v for v in m.values()])\n",
    )

    opted_out = find_mapping_order_violations(
        paths=[source], iteration_files=re.compile("elsewhere")
    )
    opted_in = find_mapping_order_violations(
        paths=[source], iteration_files=re.compile("module")
    )

    assert (_summarize(opted_out), _summarize(opted_in)) == (
        [(1, "MOR002", "tuple"), (4, "MOR003", "array")],
        [
            (1, "MOR002", "tuple"),
            (2, "MOR002", "tuple"),
            (3, "MOR002", "tuple"),
            (4, "MOR003", "array"),
        ],
    )


def test_main_passes_silently_without_findings(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A clean file exits 0 and prints nothing."""
    source = _write(tmp_path=tmp_path, text="s = sum(m.values())\n")

    exit_code = main(paths=[source])

    assert (exit_code, capsys.readouterr().out) == (0, "")


def test_main_prints_every_finding_and_a_summary(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each finding is printed, then a count per rule, and the run fails."""
    source = _write(tmp_path=tmp_path, text="f(*m.values())\nt = list(m.keys())\n")

    exit_code = main(paths=[source])

    assert (exit_code, capsys.readouterr().out) == (
        1,
        (
            f"{source}:1: MOR001 splat: `m.values()` splatted into a call; "
            "take the values by an explicit tuple of names\n"
            f"{source}:2: MOR002 list: `m.keys()` passed to `list`; "
            "take the values by an explicit tuple of names\n"
            "2 findings in 1 files: MOR001 1, MOR002 1\n"
        ),
    )


def _write(*, tmp_path: Path, text: str) -> Path:
    source = tmp_path / "module.py"
    source.write_text(text)
    return source


def _summarize(
    violations: tuple[MappingOrderViolation, ...],
) -> list[tuple[int, str, str]]:
    return [
        (violation.line, violation.code, violation.construct)
        for violation in violations
    ]


def test_main_walks_a_directory_for_its_sources(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A directory argument checks every source below it, never passes unread."""
    package = tmp_path / "package" / "nested"
    package.mkdir(parents=True)
    (package / "module.py").write_text("t = list(m.keys())\n")

    exit_code = main(paths=[tmp_path / "package"])

    assert exit_code == 1
    assert "MOR002" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["empty", "missing"])
def test_main_refuses_an_argument_that_names_no_source(
    *, tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty directory or a missing path is a usage error, not a clean run."""
    (tmp_path / "empty").mkdir()

    exit_code = main(paths=[tmp_path / name])

    assert exit_code == 2
    assert name in capsys.readouterr().err
