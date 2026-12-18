"""Require concrete mapping annotations throughout the engine.

The public API may accept Mapping. Engine code can use the ABC for runtime
checks or as a base class, but cannot annotate a value with it or suppress
this check. Include casts, aliases and generated signature annotations (written
into `__annotations__` by assignment, `.update`, `setattr` or `__setattr__`).
Names resolve through the module-level imports, as in `precise_annotations`. The
one exception is `CheckedFrozenDict`'s runtime definition in `_lcm.typing`,
through which beartype checks a frozendict's entries, recognised by where it
stands as `precise_annotations` describes; a copy elsewhere is counted.
"""

import ast
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from tests.ci.precise_annotations import (
    _TYPE_PARAMETER_FACTORIES,
    SourceText,
    _cast_target,
    _comments,
    _head_name,
    _imported_names,
    _Names,
    _noqa_reason,
    _type_children,
    _type_parameter_operands,
    generated_annotations,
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


def count_source(*, source: SourceText, path: Path | None = None) -> FileCount:
    """Count the `Mapping` annotation uses in `source`, read from `path`."""
    comments = _comments(source=source)
    tree = ast.parse(source)
    names = _imported_names(tree=tree, path=path)
    # A field named `annotation` can also be a signature keyword. Count its
    # expression once, preserving distinct annotations on the same line.
    uses = sorted(
        line
        for annotation in set(_annotations(tree=tree, names=names))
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
        result = count_source(source=path.read_text(encoding="utf-8"), path=path)
        relative = path.relative_to(root).as_posix()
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
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            yield from _assignment_annotations(node=node, names=names)
        elif isinstance(node, ast.TypeAlias):
            yield node.value
        elif isinstance(node, ast.TypeVar | ast.ParamSpec | ast.TypeVarTuple):
            if isinstance(node, ast.TypeVar) and node.bound is not None:
                yield node.bound
            if node.default_value is not None:
                yield node.default_value
        elif isinstance(node, ast.Call):
            yield from _call_annotations(node=node, names=names)


def _assignment_annotations(
    *, node: ast.Assign | ast.AnnAssign, names: _Names
) -> Iterator[ast.expr]:
    if node is names.sanctioned:
        return
    if isinstance(node, ast.AnnAssign):
        yield node.annotation
        if (
            _head_name(node=node.annotation, names=names) == "TypeAlias"
            and node.value is not None
        ):
            yield node.value
        yield from (value for _, value in generated_annotations(node=node, names=names))
    elif generated := tuple(generated_annotations(node=node, names=names)):
        yield from (value for _, value in generated)
    elif isinstance(node.value, ast.Name | ast.Attribute | ast.Subscript | ast.BinOp):
        yield node.value


def _call_annotations(*, node: ast.Call, names: _Names) -> Iterator[ast.expr]:
    yield from (value for _, value in generated_annotations(node=node, names=names))
    func = node.func
    if isinstance(func, ast.Name) or (
        isinstance(func, ast.Attribute)
        and _module(node=func.value, names=names) in _MODULES
    ):
        callee = _head_name(node=func, names=names)
        if callee == "cast" and (operand := _cast_target(node)) is not None:
            yield operand
        elif callee in _TYPE_PARAMETER_FACTORIES:
            yield from _type_parameter_operands(node)
        elif callee in {"NewType", "TypeAliasType"} and len(node.args) >= 2:
            yield node.args[1]
    for keyword in node.keywords:
        if keyword.arg in {"annotation", "return_annotation"}:
            yield keyword.value


def _mapping_lines(*, node: ast.expr, names: _Names, line: int | None) -> Iterator[int]:
    """Count mapping heads and type operands, excluding literal values and metadata."""
    at = line if line is not None else node.lineno
    if isinstance(node, ast.Name):
        if names.imported.get(node.id) in _MAPPINGS:
            yield at
    elif isinstance(node, ast.Attribute):
        if node.attr in _MAPPINGS and _module(node=node.value, names=names) in _MODULES:
            yield at
    elif isinstance(node, ast.Subscript):
        yield from _mapping_lines(node=node.value, names=names, line=line)
    for child, _ in _type_children(node=node, names=names, line_offset=0):
        yield from _mapping_lines(
            node=child, names=names, line=at if isinstance(node, ast.Constant) else line
        )


def _module(*, node: ast.expr, names: _Names) -> str | None:
    if isinstance(node, ast.Name):
        if names.imported.get(node.id) == "abc":
            return "collections.abc"
        return names.module(node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{names.module(node.value.id)}.{node.attr}"
    return None


if __name__ == "__main__":
    raise SystemExit(check(root=Path.cwd()))
