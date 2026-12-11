from pathlib import Path

import pytest

from tests.ci.mapping_order import (
    MappingOrderViolation,
    find_mapping_order_violations,
    main,
)

FINDINGS = (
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
)

ORDER_FREE = (
    pytest.param("s = sum(m.values())\n", id="reduction"),
    pytest.param("s = frozenset(m.items())\n", id="frozenset"),
    pytest.param("d = dict(m.items())\n", id="mapping-again"),
    pytest.param("t = tuple(m.values(default))\n", id="view-with-arguments"),
    pytest.param("t = tuple(m[name] for name in names)\n", id="explicit-names"),
    pytest.param("t = tuple(m)\n", id="bare-mapping-is-undecidable"),
    pytest.param("for v in m.values():\n    pass\n", id="loop"),
    pytest.param("t = jnp.sum(x)\n", id="array-without-view"),
    pytest.param("t = f(*names)\n", id="splat-of-a-sequence"),
)

NOQA_SUPPRESSIONS = (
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
