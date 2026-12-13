"""Require concrete mapping annotations throughout the engine.

The public API may accept Mapping. Engine code can use the ABC for runtime
checks or as a base class, but cannot annotate a value with it or suppress
this check. Include casts, aliases and generated signature annotations.
"""

import ast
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


_MAPPINGS = frozenset({"Mapping", "MutableMapping"})
_MODULES = frozenset({"typing", "typing_extensions", "collections.abc"})


@dataclass(frozen=True, kw_only=True)
class FileCount:
    """The counted uses in one file and the suppression findings it carries."""

    lines: tuple[int, ...]
    """The line of every counted use, one entry per use."""

    findings: tuple[str, ...]
    """`<line>: <code> <detail>` for every malformed or stale suppression."""


def count_source(*, source: SourceText) -> FileCount:
    """Count the `Mapping` annotation uses in `source`."""
    comments = _comments(source=source)
    tree = ast.parse(source)
    names = _imported_names(tree=tree)
    uses = sorted(
        line
        for annotation in _annotations(tree=tree, names=names)
        for line in _mapping_lines(node=annotation, names=names, line=None)
    )
    findings = tuple(
        f"{line}: EMA002 engine mapping annotations cannot be exempted"
        for line, (comment, _) in sorted(comments.items())
        if "EMA001" in _noqa_reason(comment=comment)
    )
    return FileCount(lines=tuple(uses), findings=findings)


def check(*, root: Path) -> int:
    """Fail on any abstract mapping annotation or suppression in the engine."""
    messages = []
    for path in sorted((root / ENGINE).rglob("*.py")):
        result = count_source(source=path.read_text(encoding="utf-8"))
        relative = path.relative_to(root)
        messages.extend(
            f"{relative}:{line}: EMA001 use the concrete mapping type"
            for line in result.lines
        )
        messages.extend(f"{relative}:{finding}" for finding in result.findings)
    for message in messages:
        sys.stdout.write(f"{message}\n")
    return int(bool(messages))


def _annotations(*, tree: ast.Module, names: _Names) -> Iterator[ast.expr]:
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.annotation is not None:
            yield node.annotation
        elif (
            isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            and node.returns is not None
        ):
            yield node.returns
        elif isinstance(node, ast.AnnAssign):
            yield node.annotation
        elif isinstance(node, ast.TypeAlias):
            yield node.value
        elif isinstance(node, ast.TypeVar) and node.bound is not None:
            yield node.bound
        elif isinstance(node, ast.Assign) and isinstance(
            node.value, ast.Name | ast.Attribute | ast.Subscript | ast.BinOp
        ):
            yield node.value
        elif isinstance(node, ast.Call):
            yield from _call_annotations(node=node, names=names)


def _call_annotations(*, node: ast.Call, names: _Names) -> Iterator[ast.expr]:
    func = node.func
    if node.args and (
        (isinstance(func, ast.Name) and names.resolve(func.id) == "cast")
        or (
            isinstance(func, ast.Attribute)
            and func.attr == "cast"
            and _module(node=func.value, names=names) in _MODULES
        )
    ):
        yield node.args[0]
    for keyword in node.keywords:
        if keyword.arg in {"annotation", "return_annotation"}:
            yield keyword.value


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
    raise SystemExit(check(root=Path.cwd()))
