"""Ratchet the `Mapping` annotations in the engine down to concrete `frozendict`.

Inside the engine (`src/_lcm`) an annotation names the concrete `frozendict[K,
V]`; `collections.abc.Mapping` and `MutableMapping` stay for the public package
`src/lcm`. The engine still carries many, so the check is a ratchet against the
per-file counts in `engine-mapping-baseline.json`:

- a file with more uses than its baseline fails, listing the lines of all its
  uses; a file absent from the baseline has baseline 0;
- a file with fewer uses than its baseline fails until the baseline is lowered
  with `--update`, which refuses to raise any count.

A use is a `Mapping` or `MutableMapping` (bare, or through `typing`,
`collections.abc` or an alias of either) in a parameter, return, variable or
attribute annotation or in the value of a `type` alias, string annotations
included. A deliberate use takes `# noqa: EMA001 - <reason>` on its line and is
not counted; a code without a reason suppresses nothing, and a `# noqa: EMA001`
on a line without a use is itself a finding (`EMA002`).
"""

import argparse
import ast
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from tests.ci.precise_annotations import (
    SourceText,
    _comments,
    _imported_names,
    _Names,
    _noqa_reason,
    _parse_type_string,
)

ENGINE = Path("src/_lcm")
BASELINE = Path("tests/ci/engine-mapping-baseline.json")

_MAPPINGS = frozenset({"Mapping", "MutableMapping"})
_MODULES = frozenset({"typing", "typing_extensions", "collections.abc"})
_UPDATE = (
    "pixi run -e type-checking python -m tests.ci.engine_mapping_annotations --update"
)


@dataclass(frozen=True, kw_only=True)
class FileCount:
    """The counted uses in one file and the suppression findings it carries."""

    lines: tuple[int, ...]
    """The line of every counted use, one entry per use."""

    findings: tuple[str, ...]
    """`<line>: <code> <detail>` for every malformed or stale suppression."""


def count_source(*, source: SourceText) -> FileCount:
    """Count the `Mapping` annotation uses in `source` that no noqa exempts."""
    comments = _comments(source=source)
    tree = ast.parse(source)
    names = _imported_names(tree=tree)
    uses = sorted(
        line
        for annotation in _annotations(tree=tree)
        for line in _mapping_lines(node=annotation, names=names, line=None)
    )
    lines: list[int] = []
    findings: list[str] = []
    for line in uses:
        reason = _noqa_reason(comment=comments.get(line, ("", False))[0]).get("EMA001")
        if reason:
            continue
        lines.append(line)
        if reason is not None:
            findings.append(
                f"{line}: EMA001 `# noqa: EMA001` needs a reason: "
                "`# noqa: EMA001 - <why>`"
            )
    findings.extend(
        f"{line}: EMA002 `# noqa: EMA001` matches no `Mapping` annotation on this "
        "line; remove it"
        for line, (comment, _) in sorted(comments.items())
        if "EMA001" in _noqa_reason(comment=comment) and line not in uses
    )
    return FileCount(lines=tuple(lines), findings=tuple(findings))


def check(*, root: Path, update: bool) -> int:
    """Compare the engine under `root` with its baseline; return the exit status.

    With `update`, write the current counts as the new baseline unless one of
    them exceeds its baseline.
    """
    baseline_path = root / BASELINE
    baseline: dict[str, int] = json.loads(baseline_path.read_text())
    counts = {
        path.relative_to(root).as_posix(): count_source(source=path.read_text())
        for path in sorted((root / ENGINE).rglob("*.py"))
    }
    messages = [
        f"{path}:{finding}"
        for path, count in counts.items()
        for finding in count.findings
    ]
    over = [
        f"{path}: EMA001 {len(count.lines)} `Mapping` annotations, baseline "
        f"{baseline.get(path, 0)}; annotate `frozendict[K, V]` or exempt with "
        f"`# noqa: EMA001 - <reason>`; uses on lines "
        f"{', '.join(map(str, count.lines))}"
        for path, count in counts.items()
        if len(count.lines) > baseline.get(path, 0)
    ]
    messages.extend(over)
    current = {path: len(count.lines) for path, count in counts.items() if count.lines}
    if update and not over:
        baseline_path.write_text(json.dumps(current, indent=1, sort_keys=True) + "\n")
    elif not update:
        messages.extend(
            f"{path}: {current.get(path, 0)} `Mapping` annotations, baseline "
            f"{count}; lower the baseline with `{_UPDATE}`"
            for path, count in sorted(baseline.items())
            if current.get(path, 0) < count
        )
    for message in messages:
        sys.stdout.write(f"{message}\n")
    return 1 if messages else 0


def _annotations(*, tree: ast.Module) -> Iterator[ast.expr]:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            arguments = node.args
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                arguments.vararg,
                arguments.kwarg,
            ):
                if argument is not None and argument.annotation is not None:
                    yield argument.annotation
            if node.returns is not None:
                yield node.returns
        elif isinstance(node, ast.AnnAssign):
            yield node.annotation
        elif isinstance(node, ast.TypeAlias):
            yield node.value


def _mapping_lines(*, node: ast.AST, names: _Names, line: int | None) -> Iterator[int]:
    """Yield the line of every `Mapping` in a type expression.

    `line` fixes the line of everything inside a string annotation to the
    string's own line.
    """
    at = line if line is not None else getattr(node, "lineno", 0)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        parsed = _parse_type_string(node.value)
        if parsed is not None:
            yield from _mapping_lines(node=parsed, names=names, line=at)
    elif isinstance(node, ast.Name):
        if names.imported.get(node.id) in _MAPPINGS:
            yield at
    elif isinstance(node, ast.Attribute):
        if node.attr in _MAPPINGS and _module(node=node.value, names=names) in _MODULES:
            yield at
    elif isinstance(node, ast.Subscript):
        yield from _mapping_lines(node=node.value, names=names, line=line)
        if not (isinstance(node.value, ast.Name) and node.value.id == "Literal"):
            yield from _mapping_lines(node=node.slice, names=names, line=line)
    else:
        for child in ast.iter_child_nodes(node):
            yield from _mapping_lines(node=child, names=names, line=line)


def _module(*, node: ast.expr, names: _Names) -> str | None:
    if isinstance(node, ast.Name):
        if names.imported.get(node.id) == "abc":
            return "collections.abc"
        return names.module(node.id)
    if isinstance(node, ast.Attribute):
        return ast.unparse(node)
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ratchet the `Mapping` annotations in `src/_lcm` down."
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="lower the baseline to the current counts; refuses to raise one",
    )
    raise SystemExit(check(root=Path.cwd(), update=parser.parse_args().update))
