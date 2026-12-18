import json
from pathlib import Path

import pytest

from tests.ci.keyword_only_convention import (
    find_keyword_only_violations,
    main,
)


def test_reports_free_functions_with_two_positional_parameters(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text(
        "def one_parameter(value):\n"
        "    return value\n"
        "\n"
        "def noncompliant(left, right):\n"
        "    return left + right\n"
        "\n"
        "def compliant(*, left, right):\n"
        "    return left + right\n"
    )

    violations = find_keyword_only_violations(paths=[source])

    assert [
        (
            violation.path,
            violation.line,
            violation.qualified_name,
            violation.code,
            violation.positional_parameters,
        )
        for violation in violations
    ] == [(source, 4, "noncompliant", "KWO001", ("left", "right"))]


def test_ignores_implicit_method_receivers(tmp_path: Path) -> None:
    source = tmp_path / "methods.py"
    source.write_text(
        "class Calculator:\n"
        "    def one_parameter(self, value):\n"
        "        return value\n"
        "\n"
        "    def add(self, left, right):\n"
        "        return left + right\n"
        "\n"
        "    @classmethod\n"
        "    def from_pair(cls, left, right):\n"
        "        return cls(left + right)\n"
        "\n"
        "    def compliant(self, *, left, right):\n"
        "        return left + right\n"
    )

    violations = find_keyword_only_violations(paths=[source])

    assert [
        (violation.qualified_name, violation.positional_parameters)
        for violation in violations
    ] == [
        ("Calculator.add", ("left", "right")),
        ("Calculator.from_pair", ("left", "right")),
    ]


def test_covers_mixed_async_and_nested_definitions(tmp_path: Path) -> None:
    source = tmp_path / "nested.py"
    source.write_text(
        "async def outer(value, /, *, option):\n"
        "    def nested(item, *, setting):\n"
        "        return item, setting\n"
        "    return nested(value, setting=option)\n"
    )

    violations = find_keyword_only_violations(paths=[source])

    assert [
        (violation.qualified_name, violation.positional_parameters)
        for violation in violations
    ] == [
        ("outer", ("value",)),
        ("outer.nested", ("item",)),
    ]


def test_audits_library_callback_exemptions(tmp_path: Path) -> None:
    source = tmp_path / "callbacks.py"
    source.write_text(
        "# keyword-only-exempt: library-callback=jax.lax.scan\n"
        "def scan_body(carry, item):\n"
        "    return carry, item\n"
        "\n"
        "# keyword-only-exempt: library-callback=\n"
        "def unexplained(left, right):\n"
        "    return left + right\n"
        "\n"
        "# keyword-only-exempt: library-callback=jax.custom_jvp\n"
        "def stale(*, primals, tangents):\n"
        "    return primals, tangents\n"
    )

    violations = find_keyword_only_violations(paths=[source])

    assert [
        (violation.line, violation.qualified_name, violation.code)
        for violation in violations
    ] == [
        (5, "unexplained", "KWO002"),
        (9, "stale", "KWO003"),
    ]


def test_audits_primary_argument_exemptions(tmp_path: Path) -> None:
    source = tmp_path / "src" / "lcm" / "persistence.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "# keyword-only-exempt: primary-argument=path\n"
        "def load_snapshot(path, *, exclude=()):\n"
        "    return path, exclude\n"
        "\n"
        "# keyword-only-exempt: primary-argument=source\n"
        "def mismatched(path, *, exclude=()):\n"
        "    return path, exclude\n"
        "\n"
        "# keyword-only-exempt: primary-argument=path\n"
        "def stale(path):\n"
        "    return path\n"
    )

    violations = find_keyword_only_violations(paths=[source], repository_root=tmp_path)

    assert [
        (violation.line, violation.qualified_name, violation.code)
        for violation in violations
    ] == [
        (5, "mismatched", "KWO002"),
        (9, "stale", "KWO003"),
    ]


@pytest.mark.parametrize(
    ("parts", "text"),
    [
        pytest.param(
            ("src", "_lcm", "simulation", "output_types.py"),
            "def tuple_of(value, *, kind):\n    return value\n",
            id="internal-validator",
        ),
        pytest.param(
            ("src", "lcm", "persistence.py"),
            "def load_other(path, *, exclude=()):\n    return path\n",
            id="unreviewed-function-in-the-loader-module",
        ),
        pytest.param(
            ("src", "lcm", "graphs.py"),
            "def load_snapshot(path, *, exclude=()):\n    return path\n",
            id="loader-name-in-another-module",
        ),
        pytest.param(
            ("tests", "test_loader.py"),
            "def fake(path, *, exclude=()):\n    return path\n",
            id="test-double",
        ),
        pytest.param(
            ("src", "lcm", "persistence.py"),
            "class Store:\n"
            "    # keyword-only-exempt: primary-argument=path\n"
            "    def load_snapshot(self, path, *, exclude=()):\n"
            "        return path\n",
            id="method-of-the-loader-name",
        ),
    ],
)
def test_primary_argument_exemption_is_for_reviewed_public_loaders_only(
    *, tmp_path: Path, parts: tuple[str, ...], text: str
) -> None:
    """The reviewer's witness and its relatives: a marker elsewhere is `KWO005`."""
    source = tmp_path.joinpath(*parts)
    source.parent.mkdir(parents=True)
    marker = "# keyword-only-exempt: primary-argument=path\n"
    body = text if text.startswith("class") else marker + text
    source.write_text(body.replace("(value,", "(path,"))

    assert [
        violation.code
        for violation in find_keyword_only_violations(
            paths=[source], repository_root=tmp_path
        )
    ] == ["KWO005"]


def test_the_reviewed_loader_is_the_marked_public_loader() -> None:
    """The one reviewed loader exists and is exempt; its marker stays valid."""
    source = Path(__file__).parents[2] / "src" / "lcm" / "persistence.py"

    assert find_keyword_only_violations(paths=[source]) == ()
    assert "# keyword-only-exempt: primary-argument=path\ndef load_snapshot(" in (
        source.read_text()
    )


def test_limits_arithmetic_exemption_to_declared_operators(tmp_path: Path) -> None:
    source = tmp_path / "src" / "_lcm" / "egm" / "upper_envelope" / "double_double.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "'''Keyword-only exemption: arithmetic-only module.'''\n"
        "def two_sum(left, right):\n"
        "    return left + right\n"
    )

    assert find_keyword_only_violations(paths=[source], repository_root=tmp_path) == ()

    source.write_text(
        source.read_text()
        + "\ndef unrelated_helper(left, right):\n"
        + "    return left + right\n"
    )

    violations = find_keyword_only_violations(paths=[source], repository_root=tmp_path)

    assert [(violation.qualified_name, violation.code) for violation in violations] == [
        ("unrelated_helper", "KWO004")
    ]

    source.write_text(
        "'''Keyword-only exemption: arithmetic-only module.'''\n"
        "def two_sum(*, left, right):\n"
        "    return left + right\n"
    )

    violations = find_keyword_only_violations(paths=[source], repository_root=tmp_path)

    assert [(violation.qualified_name, violation.code) for violation in violations] == [
        ("<module>", "KWO003")
    ]


def test_accepts_repository_arithmetic_module() -> None:
    repository_root = Path(__file__).parents[2]
    source = (
        repository_root / "src" / "_lcm" / "egm" / "upper_envelope" / "double_double.py"
    )

    assert find_keyword_only_violations(paths=[source]) == ()


def test_rejects_orphaned_callback_exemption(tmp_path: Path) -> None:
    source = tmp_path / "orphan.py"
    source.write_text(
        "# keyword-only-exempt: library-callback=jax.lax.scan\nCONSTANT = 1\n"
    )

    violations = find_keyword_only_violations(paths=[source])

    assert [
        (violation.line, violation.qualified_name, violation.code)
        for violation in violations
    ] == [(1, "<module>", "KWO003")]


def test_ignores_exemption_syntax_in_module_docstring(tmp_path: Path) -> None:
    source = tmp_path / "documentation.py"
    source.write_text(
        '"""Documentation can show the exemption syntax.\n'
        "\n"
        "# keyword-only-exempt: library-callback=jax.lax.scan\n"
        '"""\n'
        "\n"
        "def compliant(*, left: int, right: int) -> int:\n"
        "    return left + right\n"
    )

    assert find_keyword_only_violations(paths=[source]) == ()


def test_reports_markdown_fence_lines_in_document_coordinates(tmp_path: Path) -> None:
    source = tmp_path / "page.md"
    source.write_text(
        "A compliant example:\n"
        "```python\n"
        "def compliant(*, left, right):\n"
        "    return left + right\n"
        "```\n"
        "An invalid example:\n"
        "   ```py\n"
        "   def noncompliant(left, right):\n"
        "       return left + right\n"
        "   ```\n"
    )

    violations = find_keyword_only_violations(paths=[source])

    assert [
        (violation.path, violation.line, violation.qualified_name, violation.code)
        for violation in violations
    ] == [(source, 8, "noncompliant", "KWO001")]


def test_reports_notebook_lines_with_one_based_cell_numbers(tmp_path: Path) -> None:
    source = tmp_path / "page.ipynb"
    source.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "markdown", "source": ["Introduction"]},
                    {
                        "cell_type": "code",
                        "source": [
                            "constant = 1\n",
                            "def noncompliant(left, right):\n",
                            "    return left + right\n",
                        ],
                    },
                ]
            }
        )
    )

    violations = find_keyword_only_violations(paths=[source])

    assert [
        (violation.path, violation.cell, violation.line, violation.qualified_name)
        for violation in violations
    ] == [(source, 2, 2, "noncompliant")]


def test_variadic_forwarders_do_not_trigger_the_named_argument_rule(
    tmp_path: Path,
) -> None:
    source = tmp_path / "variadic.py"
    source.write_text(
        "def forward(value, *args, **kwargs):\n"
        "    return value, args, kwargs\n"
        "\n"
        "def still_noncompliant(left, right, *rest):\n"
        "    return left, right, rest\n"
    )

    violations = find_keyword_only_violations(paths=[source])

    assert [
        (violation.qualified_name, violation.positional_parameters)
        for violation in violations
    ] == [("still_noncompliant", ("left", "right"))]


def test_cli_reports_violations_for_pre_commit(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "cli.py"
    source.write_text("def noncompliant(left, right):\n    return left + right\n")

    exit_code = main(paths=[source])

    assert exit_code == 1
    assert capsys.readouterr().out == (
        f"{source}:1: KWO001 noncompliant: "
        "make positional parameters keyword-only: left, right\n"
    )


def test_main_walks_a_directory_for_its_sources(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A directory argument checks every source below it, never passes unread."""
    package = tmp_path / "package" / "nested"
    package.mkdir(parents=True)
    (package / "module.py").write_text(
        "def noncompliant(left, right):\n    return left + right\n"
    )

    exit_code = main(paths=[tmp_path / "package"])

    assert exit_code == 1
    assert "KWO001" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["empty", "missing"])
def test_main_refuses_an_argument_that_names_no_source(
    *, tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty directory or a missing path is a usage error, not a clean run."""
    (tmp_path / "empty").mkdir()

    exit_code = main(paths=[tmp_path / name])

    assert exit_code == 2
    assert name in capsys.readouterr().err


@pytest.mark.parametrize(
    ("module", "contents", "expected"),
    [
        (
            "tests/copy/src/lcm/persistence.py",
            (
                "# keyword-only-exempt: primary-argument=path\n"
                "def load_snapshot(path, *, exclude=()): return path\n"
            ),
            [(1, "KWO005")],
        ),
        (
            "tests/copy/src/_lcm/egm/upper_envelope/double_double.py",
            (
                '"Keyword-only exemption: arithmetic-only module."\n'
                "def two_sum(left, right): return left + right\n"
            ),
            [(2, "KWO001")],
        ),
        (
            "utility.py",
            (
                "# keyword-only-exempt: library-callback=dags.concatenate_functions\n"
                "def utility(left, right): return left + right\n"
            ),
            [(1, "KWO002")],
        ),
    ],
)
def test_only_the_reviewed_caller_can_claim_an_exemption(
    *, tmp_path: Path, module: str, contents: str, expected: list[tuple[int, str]]
) -> None:
    path = tmp_path / module
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")
    findings = find_keyword_only_violations(paths=[path], repository_root=tmp_path)
    assert [(item.line, item.code) for item in findings] == expected


def test_arithmetic_operators_cannot_hide_markers_or_methods(tmp_path: Path) -> None:
    path = tmp_path / "src/_lcm/egm/upper_envelope/double_double.py"
    path.parent.mkdir(parents=True)
    path.write_text(
        '"Keyword-only exemption: arithmetic-only module."\n'
        "# keyword-only-exempt: primary-argument=left\n"
        "def two_sum(left, *, right): return left + right\n"
        "# keyword-only-exempt: library-callback=jax.vmap\n"
        "def two_prod(left, right): return left * right\n"
        "# keyword-only-exempt: invalid\n"
        "def dd_add(left, right): return left + right\n"
        "class Extra:\n"
        "    def two_sum(self, left, right): return left + right\n",
        encoding="utf-8",
    )
    findings = find_keyword_only_violations(paths=[path], repository_root=tmp_path)
    assert [(item.line, item.code) for item in findings] == [
        (2, "KWO005"),
        (4, "KWO003"),
        (6, "KWO002"),
        (9, "KWO004"),
    ]
