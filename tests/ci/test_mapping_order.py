import re
from array import array
from pathlib import Path

import pytest

from tests.ci.mapping_order import (
    MappingOrderViolation,
    find_mapping_order_violations,
    main,
)


@pytest.mark.parametrize(
    "binding",
    [
        "box.inner.rows = data.values()",
        "box.inner.rows = other = data.items()",
        "box.inner.rows: Iterable[str] = data.keys()",
        "box.inner.rows: Iterable[str] = {'x': 1}",
        "box.inner.rows = dict(entries)",
        "box.inner.rows = ChainMap(left, right)",
    ],
)
@pytest.mark.parametrize(
    ("expression", "codes"),
    [
        ("send(*box.inner.rows)", ("MOR001",)),
        ("tuple(box.inner.rows)", ("MOR002",)),
        ("asarray(box.inner.rows)", ("MOR003",)),
        ("enumerate(iterable=box.inner.rows)", ("MOR004",)),
        ("len(box.inner.rows)", ()),
        ("tuple(data[name] for name in declared)", ()),
    ],
)
def test_stored_mapping_order_reaches_its_consumer(
    *, tmp_path: Path, binding: str, expression: str, codes: tuple[str, ...]
) -> None:
    """Storing a mapping or view on an attribute preserves its order evidence."""
    source = _write(tmp_path=tmp_path, text=f"{binding}\nresult = {expression}\n")

    assert [
        (finding.line, finding.code)
        for finding in find_mapping_order_violations(paths=[source])
    ] == [(2, code) for code in codes]


@pytest.mark.parametrize(
    ("reader", "codes"),
    [("send", ("MOR006",)), ("frozenset", ()), ("sorted", ())],
)
def test_set_display_passed_to_a_call(
    *, tmp_path: Path, reader: str, codes: tuple[str, ...]
) -> None:
    """A starred set in a list gives a positional argument unless order is discarded."""
    source = _write(tmp_path=tmp_path, text=f"result = {reader}([*{{1, 2}}])\n")

    assert (
        tuple(finding.code for finding in find_mapping_order_violations(paths=[source]))
        == codes
    )


@pytest.mark.parametrize(
    ("body", "collides"),
    [
        ("out[n] = {v for v in n}", False),
        ("out[n] = {v: x for v in n if (x := lookup(v))}", False),
        ("out[n] = previous\nprevious = n", True),
        ("for char in n:\n    out[char] = n", True),
        ("out.update(dict(slot=n))", True),
        ("out.setdefault(n, {})['slot'] = n", False),
        ("out[n] = out[n].strip()", False),
        ("old = out.get(n, 0)\nout[n] = old + 1", False),
        ("out[n] = out.get('other', 0)", True),
        ("out[n] = out.get(n, len(out))", True),
        ("old = out.get(n, 0)\nout[0] = old", True),
        ("out[0] = out.get(0, 0) + len(n)", True),
        ("out[n] = out.get(n, 0)\nout[0] = 1", True),
        ("out[n] = out.get(n, 0)\nout[n] = n", False),
        ("key = n[:1]\nout[key] = n", True),
        ("v = n\nn = n[:1]\nout[n] = v", True),
        ("out[n] = len(out)", True),
        ("size = len(out)\nout.setdefault(n, size)", True),
        ("out[n] = out.get('last')\nout['last'] = n", True),
        ("out[n] = n\nout['slot'] = 1", True),
        ("out.update(slot=n)", True),
        ("out.update({'slot': n})", True),
        ("out.update({n: transform(n)})", False),
        ("out[n] = transform(n)\nout[n] = n", False),
        ("out[n] = transform(n)\nout['prefix' + n] = n", True),
        ("out[n] = transform(n)\nout[n] = other[n]", False),
        ("v = n\nout[0] = v", True),
        ("x: str = n\ny = x\nout.setdefault(0, y)", True),
        ("x = y = n\nout[len(n)] = x", True),
        ("v = n\nout.setdefault(0, {}).update(slot=v)", True),
        ("out.setdefault(len(n), dict()).update({'slot': n})", True),
        ("out.setdefault(0, {}).update({n: transform(n)})", False),
        ("out.setdefault(0, set()).update((n,))", False),
        ("out.setdefault(0, {}).update(slot=7)", False),
        ("x: str = n\ny = x\nout[y] = transform(n)", False),
        ("x = n\ny = x\nout.setdefault(('slot', n), {}).update(slot=y)", False),
        ("x = 5\ny = x\nout[0] = y", False),
    ],
)
def test_set_fill_preserves_the_same_winner_in_every_order(
    *, tmp_path: Path, body: str, collides: bool
) -> None:
    """A first or last writer matters when the value depends on the set element."""
    statements = body.replace("\n", "\n        ")
    source = _write(
        tmp_path=tmp_path,
        text="def f(s: frozenset[str]):\n    out = {}\n    for n in s:\n"
        f"        {statements}\n    return out\n",
    )

    assert _summarize(find_mapping_order_violations(paths=[source])) == (
        [(3, "MOR006", "loop")] if collides else []
    )


@pytest.mark.parametrize(("item", "collides"), [("n", True), ("7", False)])
def test_set_fill_tracks_later_comprehension_targets(
    *, tmp_path: Path, item: str, collides: bool
) -> None:
    """A later generator can carry the set element to the written value."""
    source = _write(
        tmp_path=tmp_path, text=f"out = {{0: v for n in {{1, 2}} for v in ({item},)}}\n"
    )

    assert _summarize(find_mapping_order_violations(paths=[source])) == (
        [(1, "MOR006", "fill")] if collides else []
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
        "def f(m: dict[str, int]):\n    return list(enumerate(iterable=m.values()))\n",
        [(2, "MOR004", "enumerate")],
        id="enumerate-keyword",
    ),
    pytest.param(
        "def f(m: dict[str, int]):\n    return min([*m.keys()], key=len)\n",
        [(2, "MOR002", "min")],
        id="keyed-tie-over-a-display",
    ),
    pytest.param(
        "def f(m: dict[str, int]):\n    return sorted((*m,), key=len)\n",
        [(2, "MOR002", "sorted")],
        id="keyed-sort-over-a-display",
    ),
    pytest.param(
        "def f(m: dict[str, int]):\n    a = b = m.keys()\n    return tuple(b)\n",
        [(3, "MOR002", "tuple")],
        id="chained-view-target",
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


SET_FINDINGS = (
    *(
        pytest.param(
            f"def f(s: {annotation}):\n    return tuple(s)\n",
            [(2, "MOR006", "tuple")],
            id=f"annotated-{kind}",
        )
        for kind, annotation in (
            ("set", "set[str]"),
            ("frozenset", "frozenset[str]"),
            ("abstract-set", "AbstractSet[str]"),
            ("optional", "frozenset[str] | None"),
            ("qualified", "abc.Set[str]"),
        )
    ),
    *(
        pytest.param(
            f"t = tuple({expression})\n", [(1, "MOR006", "tuple")], id=f"value-{kind}"
        )
        for kind, expression in (
            ("set-call", "set(names)"),
            ("frozenset-call", "frozenset(names)"),
            ("display", "{a, b}"),
            ("comprehension", "{f(n) for n in names}"),
            ("union-method", "frozenset(a).union(b)"),
            ("key-views", "m.keys() - n.keys()"),
        )
    ),
    *(
        pytest.param(
            f"def f(a: frozenset[str], b):\n    return list(a {operator} b)\n",
            [(2, "MOR006", "list")],
            id=f"operator-{kind}",
        )
        for kind, operator in (
            ("union", "|"),
            ("intersection", "&"),
            ("difference", "-"),
            ("symmetric-difference", "^"),
        )
    ),
    pytest.param(
        "def f(a: frozenset[str], b):\n    return list(b - a)\n",
        [(2, "MOR006", "list")],
        id="operator-right-operand",
    ),
    pytest.param(
        "def f(names):\n    found = set()\n    found.add(names[0])\n"
        "    return tuple(found)\n",
        [(4, "MOR006", "tuple")],
        id="assigned-name",
    ),
    pytest.param(
        "def f(a: frozenset[str], b):\n    both = a | b\n    return tuple(both)\n",
        [(3, "MOR006", "tuple")],
        id="name-assigned-from-a-set-name",
    ),
    pytest.param(
        "class A:\n    names: frozenset[str]\n\n"
        "    def f(self) -> tuple[str, ...]:\n        return tuple(self.names)\n",
        [(5, "MOR006", "tuple")],
        id="field",
    ),
    pytest.param(
        "class A:\n    names: frozenset[str]\n\n\n"
        "def f(a) -> tuple[str, ...]:\n    return tuple(a.names)\n",
        [(6, "MOR006", "tuple")],
        id="field-of-another-object",
    ),
    pytest.param(
        "class A:\n    @property\n    def names(self) -> frozenset[str]:\n"
        "        return frozenset()\n\n\n"
        "def f(a) -> tuple[str, ...]:\n    return tuple(a.names)\n",
        [(8, "MOR006", "tuple")],
        id="property-of-another-object",
    ),
    pytest.param(
        "def names() -> frozenset[str]:\n    return frozenset()\n\n\n"
        "def f() -> tuple[str, ...]:\n    return tuple(names())\n",
        [(6, "MOR006", "tuple")],
        id="function-returning-a-set",
    ),
    pytest.param(
        "def names() -> frozenset[str]:\n    return frozenset()\n\n\n"
        "def f() -> tuple[str, ...]:\n    found = names()\n    return tuple(found)\n",
        [(7, "MOR006", "tuple")],
        id="name-assigned-from-a-set-function",
    ),
    *(
        pytest.param(
            f"def f(s: frozenset[str]):\n    return {expression}\n",
            [(2, "MOR006", construct)],
            id=f"consumer-{construct}-{kind}",
        )
        for construct, kind, expression in (
            ("tuple", "generator", "tuple(g(n) for n in s)"),
            ("list", "generator", "list(g(n) for n in s)"),
            ("list", "comprehension", "[g(n) for n in s]"),
            ("splat", "call", "g(*s)"),
            ("tuple", "display", "(*s,)"),
            ("list", "display", "[first, *s]"),
            ("tuple", "display-iterated", "tuple(g(n) for n in (*s, *names))"),
            ("enumerate", "call", "dict(enumerate(s))"),
            ("zip", "call", "dict(zip(s, values, strict=True))"),
            ("sorted", "keyed", "sorted(s, key=len)"),
            ("min", "keyed", "min(s, key=len)"),
            ("array", "direct", "jnp.asarray(s)"),
            ("array", "comprehension", "jnp.stack([g(n) for n in s])"),
            ("join", "direct", "', '.join(s)"),
            ("join", "generator", "', '.join(repr(n) for n in s)"),
            ("join", "comprehension", "', '.join([repr(n) for n in s])"),
            ("first", "next", "next(iter(s))"),
            ("format", "f-string", "f'unknown names {s}'"),
            ("format", "f-string-repr", "f'unknown names {s!r}'"),
        )
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    first, second = s\n    return first, second\n",
        [(2, "MOR006", "unpack")],
        id="consumer-unpack",
    ),
    *(
        pytest.param(
            f"def f(s: frozenset[str]):\n    out = g()\n    for n in s:\n{body}",
            [(3, "MOR006", "loop")],
            id=f"loop-{kind}",
        )
        for kind, body in (
            ("append", "        out.append(n)\n"),
            ("extend", "        out.extend(g(n))\n"),
            ("nested-append", "        if n:\n            out.append(n)\n"),
            (
                "fill-mapping-and-append",
                "        out[n] = g(n)\n        names.append(n)\n",
            ),
            ("setdefault-then-append", "        out.setdefault(n, []).append(g(n))\n"),
            (
                "fill-mapping-and-raise",
                "        out[n] = g(n)\n        raise ValueError(n)\n",
            ),
            ("augmented", "        out += g(n)\n"),
            ("yield", "        yield n\n"),
            ("yield-from", "        yield from g(n)\n"),
            ("raise", "        if g(n):\n            raise ValueError(n)\n"),
            ("return", "        if g(n):\n            return n\n"),
        )
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    out = []\n    for n in tuple(s):\n"
        "        out.append(n)\n",
        [(3, "MOR006", "loop")],
        id="loop-over-a-snapshot",
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    out = []\n    for i, n in enumerate(s):\n"
        "        out.append(n)\n",
        [(3, "MOR006", "enumerate")],
        id="loop-over-enumerate-once",
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    return list(enumerate(iterable=s))\n",
        [(2, "MOR006", "enumerate")],
        id="enumerate-keyword",
    ),
    *(
        pytest.param(
            f"def f(s: frozenset[str]):\n    return {text}\n",
            [(2, "MOR006", "fill")],
            id=f"colliding-{kind}",
        )
        for kind, text in (
            ("dict-comprehension", "{g(n): n for n in s}"),
            ("dict-generator", "dict((g(n), n) for n in s)"),
            ("constant-key", "{0: n for n in s}[0]"),
            ("frozendict-of-non-pairs", "frozendict(pair(n) for n in s)"),
        )
    ),
    *(
        pytest.param(
            f"def f(s: frozenset[str]):\n    out = {{}}\n    for n in s:\n{body}",
            [(3, "MOR006", "loop")],
            id=f"colliding-loop-{kind}",
        )
        for kind, body in (
            ("subscript", "        out[g(n)] = n\n"),
            ("setdefault", "        out.setdefault(g(n), n)\n"),
            (
                "local-bound-twice",
                "        k = f'{n}'\n        k = g(k)\n        out[k] = n\n",
            ),
        )
    ),
)

SET_ORDER_FREE = (
    *(
        pytest.param(
            f"def f(s: frozenset[str], names: tuple[str, ...]):\n    return {text}\n",
            id=f"set-{kind}",
        )
        for kind, text in (
            ("sorted", "tuple(sorted(s))"),
            ("sorted-join", "', '.join(sorted(s))"),
            ("sorted-format", "f'unknown names {sorted(s)}'"),
            ("sorted-generator", "', '.join(sorted(repr(n) for n in s))"),
            ("natural-key", "sorted(s, key=None)"),
            ("membership", "tuple(n for n in names if n in s)"),
            ("frozenset", "frozenset(g(n) for n in s)"),
            ("set-comprehension", "{g(n) for n in s}"),
            ("any", "any(g(n) for n in s)"),
            ("all-of-a-list", "all([g(n) for n in s])"),
            ("length", "len(s)"),
            ("union", "s | frozenset(names)"),
            ("singleton", "next(iter(names))"),
            ("sorted-then-dict", "{n: g(n) for n in sorted(s)}"),
            ("splat-into-a-reduction", "min(0, *s)"),
            ("splat-into-a-set-display", "{*s, *names}"),
            ("display-iterated-into-a-set", "{g(n) for n in (*s, *names)}"),
            ("splat-into-a-union", "frozenset().union(*s)"),
            ("keyword-splat", "g(**{n: names[n] for n in s})"),
            ("dict-comprehension", "{n: g(n) for n in s}"),
            ("dict-generator", "dict((n, g(n)) for n in s)"),
            ("frozendict-generator", "frozendict((n, g(n)) for n in s)"),
            ("dict-over-a-display", "{n: g(n) for n in (*names, *s)}"),
            ("dict-constant-value", "{g(n): True for n in s}"),
            ("dict-formatted-key", "{f'{n}_x': g(n) for n in s}"),
            ("dict-tuple-key", "{(n, 0): g(n) for n in s}"),
        )
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    (only,) = s\n    return only\n",
        id="set-singleton-unpack",
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    found = set()\n    for n in s:\n"
        "        found.add(g(n))\n    return found\n",
        id="loop-filling-a-set",
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    for n in s:\n        check(n)\n",
        id="loop-without-output",
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    out = {}\n    for n in s:\n"
        "        out[n] = g(n)\n    return out\n",
        id="loop-filling-a-mapping-by-subscript",
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    out = {}\n    for n in s:\n"
        "        out.setdefault(n, g(n))\n        out[n] = n\n    return out\n",
        id="loop-filling-a-mapping-by-setdefault",
    ),
    *(
        pytest.param(
            f"def f(s: frozenset[str]):\n    out = {{}}\n    for n in s:\n{body}"
            "    return out\n",
            id=f"loop-fill-without-collision-{kind}",
        )
        for kind, body in (
            ("tuple-key", "        out[(n, 0)] = g(n)\n"),
            ("formatted-key", "        out[f'next_{n}'] = g(n)\n"),
            ("concatenated-key", "        out['next_' + n] = g(n)\n"),
            (
                "key-through-a-local",
                (
                    "        key = f'next_{n}'\n        if key in g():\n"
                    "            out[key] = g(n)\n"
                ),
            ),
            ("constant-value", "        out[g(n)] = True\n"),
            ("setdefault-union", "        out.setdefault(g(n), set()).add(n)\n"),
            ("setdefault-update", "        out.setdefault(g(n), set()).update(h(n))\n"),
        )
    ),
    pytest.param(
        "def f(s: frozenset[tuple[str, str]]):\n    out = {}\n    for a, b in s:\n"
        "        out[(b, a)] = g(a)\n    return out\n",
        id="loop-fill-keyed-by-every-name-of-a-pair",
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    for n in s:\n        if g(n):\n"
        "            return True\n    return False\n",
        id="loop-returning-a-constant",
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    out = []\n    for n in sorted(s):\n"
        "        out.append(n)\n    return out\n",
        id="loop-over-sorted",
    ),
    pytest.param(
        "def f(s: frozenset[str]):\n    s = tuple(sorted(s))\n    return list(s)\n",
        id="name-rebound-to-a-sequence",
    ),
    pytest.param(
        "def f(names):\n    found = set(names)\n    found = sorted(found)\n"
        "    return tuple(found)\n",
        id="assigned-name-rebound",
    ),
    pytest.param(
        "class A:\n    names: frozenset[str]\n\n\nclass B:\n"
        "    names: tuple[str, ...]\n\n\n"
        "def f(a) -> tuple[str, ...]:\n    return tuple(a.names)\n",
        id="field-name-declared-both-ways",
    ),
    pytest.param(
        "def f(a) -> tuple[str, ...]:\n    return tuple(a.names)\n",
        id="undeclared-attribute",
    ),
    pytest.param(
        "def f(a: int, b: int) -> tuple[int, ...]:\n    return tuple(range(a - b))\n",
        id="arithmetic",
    ),
)

MAPPING_LOOP_FINDINGS = (
    *(
        pytest.param(
            "def f(m: dict[str, int]):\n    out = []\n"
            f"    for {target} in {iterable}:\n{body}",
            [(3, "MOR002", "loop")],
            id=f"mapping-loop-{kind}",
        )
        for kind, target, iterable, body in (
            ("append-keys", "k", "m", "        out.append(k)\n"),
            ("append-items", "k, v", "m.items()", "        out.append((k, v))\n"),
            ("extend-values", "v", "m.values()", "        out.extend(v)\n"),
            ("yield", "k", "m", "        yield k\n"),
            (
                "append-and-raise",
                "k, v",
                "m.items()",
                "        out.append(k)\n        raise ValueError(k)\n",
            ),
        )
    ),
    *(
        pytest.param(
            f"def f(m: dict[str, int]):\n    for k, v in m.items():\n{body}",
            [(2, "MOR002", "pick")],
            id=f"mapping-loop-{kind}",
        )
        for kind, body in (
            ("first-error", "        if v < 0:\n            raise ValueError(k)\n"),
            ("first-hit", "        if v < 0:\n            return k\n"),
        )
    ),
    pytest.param(
        "def f(entries: ItemsView[str, int]):\n    out = []\n"
        "    for k, v in entries:\n        out.append(k)\n",
        [(3, "MOR002", "loop")],
        id="mapping-loop-view-parameter",
    ),
    *(
        pytest.param(
            "def f(m: dict[str, int], known: tuple[str, ...]):\n"
            f"    return {display}\n",
            [(2, "MOR002", "display")],
            id=f"display-{kind}",
        )
        for kind, display in (
            ("mapping", "(*known, *m)"),
            ("view", "[*m.values(), 0]"),
            ("generator", "(*known, *(k for k in m if k not in known))"),
            ("list-comprehension", "(*known, *[k for k in m if k not in known])"),
        )
    ),
    pytest.param(
        "def f(m: dict[str, int], n: dict[str, int]):\n"
        "    for v in (*m.values(), *n.values()):\n"
        "        if v < 0:\n            raise ValueError(v)\n",
        [(2, "MOR002", "display"), (2, "MOR002", "display")],
        id="display-walked-to-the-first-error",
    ),
)

MAPPING_LOOP_ORDER_FREE = (
    pytest.param(
        "def f(m: dict[str, int], n: dict[str, int]):\n"
        "    return frozenset((*m, *n.values()))\n",
        id="display-into-a-set",
    ),
    pytest.param(
        "def f(m: dict[str, int], n: dict[str, int]):\n"
        "    return any(v < 0 for v in (*m.values(), *n.values()))\n",
        id="display-reduced-by-any",
    ),
    pytest.param(
        "def f(m: dict[str, int], n: dict[str, int]):\n    total = 0\n"
        "    for v in (*m.values(), *n.values()):\n        total = max(total, v)\n"
        "    return total\n",
        id="display-walked-without-output",
    ),
    pytest.param(
        "def f(m: dict[str, int]):\n    for k, v in sorted(m.items()):\n"
        "        if v < 0:\n            raise ValueError(k)\n",
        id="sorted-loop-raise",
    ),
    pytest.param(
        "def f(m: dict[str, int]):\n    for k in m:\n"
        "        if k == 'x':\n            return True\n    return False\n",
        id="loop-returning-a-constant",
    ),
)


@pytest.mark.parametrize(("text", "expected"), SET_FINDINGS)
def test_find_mapping_order_violations_reports_positions_taken_from_a_set(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str, str]]
) -> None:
    """A set feeding a positional consumer is one `MOR006` finding at the set."""
    source = _write(tmp_path=tmp_path, text=text)

    assert _summarize(find_mapping_order_violations(paths=[source])) == expected


@pytest.mark.parametrize("text", SET_ORDER_FREE)
def test_find_mapping_order_violations_ignores_order_free_uses_of_a_set(
    *, tmp_path: Path, text: str
) -> None:
    """Sorting, reductions, membership and sets built from sets are not reported."""
    source = _write(tmp_path=tmp_path, text=text)

    assert find_mapping_order_violations(paths=[source]) == ()


@pytest.mark.parametrize(("text", "expected"), MAPPING_LOOP_FINDINGS)
def test_find_mapping_order_violations_reports_a_loop_that_fills_a_sequence(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str, str]]
) -> None:
    """A walk of a mapping whose order shows in its result is reported.

    A `for` loop that appends, yields, raises or returns an element, and a
    mapping unpacked into a tuple or list display.
    """
    source = _write(tmp_path=tmp_path, text=text)

    assert _summarize(find_mapping_order_violations(paths=[source])) == expected


@pytest.mark.parametrize("text", MAPPING_LOOP_ORDER_FREE)
def test_find_mapping_order_violations_ignores_order_free_walks_of_a_mapping(
    *, tmp_path: Path, text: str
) -> None:
    """A walk that is sorted, reduced order-free or without output is not reported."""
    source = _write(tmp_path=tmp_path, text=text)

    assert find_mapping_order_violations(paths=[source]) == ()


def test_find_mapping_order_violations_checks_displays_only_where_loops_are(
    tmp_path: Path,
) -> None:
    """A mapping unpacked into a display is reported where `loop_files` matches."""
    source = _write(
        tmp_path=tmp_path, text="def f(m: dict[str, int]):\n    return (*m, 'x')\n"
    )

    opted_out = find_mapping_order_violations(
        paths=[source], loop_files=re.compile("elsewhere")
    )
    opted_in = find_mapping_order_violations(
        paths=[source], loop_files=re.compile("module")
    )

    assert (_summarize(opted_out), _summarize(opted_in)) == (
        [],
        [(2, "MOR002", "display")],
    )


def test_find_mapping_order_violations_checks_picks_only_where_opted_in(
    tmp_path: Path,
) -> None:
    """A loop that raises or returns an element is reported where `pick_files` is."""
    source = _write(
        tmp_path=tmp_path,
        text="def f(m: dict[str, int]):\n    for k, v in m.items():\n"
        "        if v < 0:\n            raise ValueError(k)\n",
    )

    opted_out = find_mapping_order_violations(
        paths=[source], pick_files=re.compile("elsewhere")
    )
    opted_in = find_mapping_order_violations(
        paths=[source], pick_files=re.compile("module")
    )

    assert (_summarize(opted_out), _summarize(opted_in)) == (
        [],
        [(2, "MOR002", "pick")],
    )


def test_find_mapping_order_violations_checks_loops_only_where_opted_in(
    tmp_path: Path,
) -> None:
    """A file `loop_files` does not match keeps every rule but the loop rule."""
    source = _write(
        tmp_path=tmp_path,
        text="def f(m: dict[str, int]):\n    out = []\n    for k in m:\n"
        "        out.append(k)\n    return tuple(m)\n",
    )

    opted_out = find_mapping_order_violations(
        paths=[source], loop_files=re.compile("elsewhere")
    )
    opted_in = find_mapping_order_violations(
        paths=[source], loop_files=re.compile("module")
    )

    assert (_summarize(opted_out), _summarize(opted_in)) == (
        [(5, "MOR002", "tuple")],
        [(3, "MOR002", "loop"), (5, "MOR002", "tuple")],
    )


def test_find_mapping_order_violations_honours_noqa_on_a_set_finding(
    tmp_path: Path,
) -> None:
    """`# noqa: MOR006 - <reason>` suppresses a set finding; a stale one is reported."""
    source = _write(
        tmp_path=tmp_path,
        text="a = tuple({x, y})  # noqa: MOR006 - order is discarded downstream\n"
        "b = tuple(sorted({x, y}))  # noqa: MOR006 - nothing to suppress\n",
    )

    assert _summarize(find_mapping_order_violations(paths=[source])) == [
        (2, "MOR005", "noqa")
    ]


def test_find_mapping_order_violations_checks_sets_only_where_opted_in(
    tmp_path: Path,
) -> None:
    """A file `set_files` does not match gets no `MOR006` and no unused-noqa for it."""
    source = _write(
        tmp_path=tmp_path,
        text="a = tuple({x, y})\nb = tuple({x, y})  # noqa: MOR006 - known\n",
    )

    opted_out = find_mapping_order_violations(
        paths=[source], set_files=re.compile("elsewhere")
    )
    opted_in = find_mapping_order_violations(
        paths=[source], set_files=re.compile("module")
    )

    assert (_summarize(opted_out), _summarize(opted_in)) == (
        [],
        [(1, "MOR006", "tuple")],
    )


def test_find_mapping_order_violations_reads_set_declarations_from_other_files(
    tmp_path: Path,
) -> None:
    """A field another file declares as a set is a set where it is read."""
    declaring = tmp_path / "declaring.py"
    declaring.write_text("class A:\n    piece_sets: frozenset[frozenset[str]]\n")
    source = _write(
        tmp_path=tmp_path,
        text="def f(a):\n    return tuple(g(p) for p in a.piece_sets)\n",
    )

    alone = find_mapping_order_violations(paths=[source])
    declared = find_mapping_order_violations(
        paths=[source], set_declarations=[declaring]
    )

    assert (_summarize(alone), _summarize(declared)) == (
        [],
        [(2, "MOR006", "tuple")],
    )


def test_main_names_the_set_and_the_remedy(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A set finding names the expression, its consumer and where order comes from."""
    source = _write(tmp_path=tmp_path, text="t = tuple({x, y})\n")

    exit_code = main(paths=[source])

    assert (exit_code, capsys.readouterr().out) == (
        1,
        (
            f"{source}:1: MOR006 tuple: `{{x, y}}` passed to `tuple`; a set has no "
            "order: take it from a declared tuple of names, or sort at an I/O "
            "boundary\n"
            "1 findings in 1 files: MOR006 1\n"
        ),
    )
