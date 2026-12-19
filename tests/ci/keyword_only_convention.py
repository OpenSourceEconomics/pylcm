"""Check the repository's keyword-only function convention.

A function takes its arguments keyword-only as soon as it has two
(`agent-guide/development.md`, "Keyword-Only Arguments"). The guide names
exactly three exemptions, and each is checked here:

1. A callback whose caller is a library that passes positionally, marked
   `# keyword-only-exempt: library-callback=<dotted caller>` directly above the
   definition (above its decorators). The gate checks marker syntax and excludes
   `dags`, which accepts keyword arguments. Review the named caller separately.
2. A module that implements an arithmetic and nothing else: only
   `src/_lcm/egm/upper_envelope/double_double.py`, whose docstring declares
   `Keyword-only exemption: arithmetic-only module.`, and only its operators
   (`_ARITHMETIC_OPERATORS`).
3. A public loader with one natural primary resource argument, marked
   `# keyword-only-exempt: primary-argument=<name>`. A public loader is a
   module-level function of a public module of `src/lcm` (no path part below
   `src/lcm` starts with an underscore) that reads a resource named by its one
   positional argument and returns what it holds. Which functions are loaders is
   a reviewed list, `PRIMARY_ARGUMENT_LOADERS` (`src/lcm/persistence.py`
   `load_snapshot`); a primary-argument marker on any other definition, an
   internal validator, a test double or a public function that loads nothing,
   is `KWO005`.

The codes:

- `KWO001`: two or more arguments, some positional, and no exemption;
- `KWO002`: a malformed marker, or a primary-argument marker that does not
  name the one positional parameter;
- `KWO003`: a marker or arithmetic declaration that exempts nothing;
- `KWO004`: a definition other than an operator in the arithmetic-only module;
- `KWO005`: a primary-argument marker on a definition that is no reviewed
  public loader.
"""

import ast
import io
import json
import re
import sys
import tokenize
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from tests.ci.source_paths import (
    REPOSITORY_ROOT,
    SourcePathError,
    expand_source_paths,
    repository_parts,
    usage_error,
)

type SourceText = str
type QualifiedName = str


_EXEMPTION_PREFIX = "# keyword-only-exempt:"
_LIBRARY_CALLBACK_EXEMPTION = re.compile(
    rf"{_EXEMPTION_PREFIX} library-callback="
    r"(?!dags(?:\.|$))[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
)
_PRIMARY_ARGUMENT_EXEMPTION = re.compile(
    rf"{_EXEMPTION_PREFIX} primary-argument=(?P<name>[A-Za-z_]\w*)"
)
_MARKDOWN_FENCE_START = re.compile(
    r"^(?P<indent> {0,3})(?P<fence>`{3,}|~{3,})[ \t]*(?:python|py)(?:[ \t]+.*)?$"
)


# The reviewed public loaders, as (path parts below the repository, function).
PRIMARY_ARGUMENT_LOADERS = frozenset(
    {(("src", "lcm", "persistence.py"), "load_snapshot")}
)


_ARITHMETIC_MODULE = (
    "src",
    "_lcm",
    "egm",
    "upper_envelope",
    "double_double.py",
)
_ARITHMETIC_DECLARATION = "Keyword-only exemption: arithmetic-only module."
_ARITHMETIC_OPERATORS = frozenset(
    {
        "_shift_clear_of_the_split_floor",
        "_split",
        "dd_add",
        "dd_add_float",
        "dd_from_difference",
        "dd_mul_float",
        "dd_negate",
        "dd_quotient",
        "is_stored_zero",
        "scale_by_power_of_two",
        "scale_tail_bound",
        "two_prod",
        "two_sum",
    }
)


@dataclass(frozen=True, kw_only=True)
class KeywordOnlyViolation:
    """A function definition that violates the keyword-only convention."""

    path: Path
    line: int
    qualified_name: QualifiedName
    code: str
    positional_parameters: tuple[str, ...]
    cell: int | None = None


@dataclass(frozen=True, kw_only=True)
class _Definition:
    node: ast.FunctionDef | ast.AsyncFunctionDef
    qualified_name: QualifiedName
    is_method: bool


@dataclass(frozen=True, kw_only=True)
class _SourceUnit:
    source: SourceText
    line_offset: int = 0
    cell: int | None = None


class _DefinitionVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.definitions: list[_Definition] = []
        self._scope: list[tuple[str, str]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append((node.name, "class"))
        self.generic_visit(node)
        self._scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.definitions.append(
            _Definition(
                node=node,
                qualified_name=".".join(
                    (*[name for name, _kind in self._scope], node.name)
                ),
                is_method=bool(self._scope and self._scope[-1][1] == "class"),
            )
        )
        self._scope.append((node.name, "function"))
        self.generic_visit(node)
        self._scope.pop()


def _parameter_info(
    *, node: ast.FunctionDef | ast.AsyncFunctionDef, is_method: bool
) -> tuple[tuple[str, ...], int]:
    positional_parameters = [
        argument.arg for argument in (*node.args.posonlyargs, *node.args.args)
    ]
    parameter_count = len(positional_parameters) + len(node.args.kwonlyargs)

    if (
        is_method
        and positional_parameters
        and positional_parameters[0] in {"self", "cls"}
    ):
        positional_parameters = positional_parameters[1:]
        parameter_count -= 1

    return tuple(positional_parameters), parameter_count


def _standalone_comments(*, source: SourceText) -> dict[int, str]:
    source_lines = source.splitlines()
    comments: dict[int, str] = {}
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for token in tokens:
        if token.type != tokenize.COMMENT:
            continue
        line_number, column = token.start
        if source_lines[line_number - 1][:column].strip():
            continue
        comments[line_number] = token.string.strip()
    return comments


def _exemption_for(
    *,
    definition: _Definition,
    comments: dict[int, str],
) -> tuple[str | None, int | None]:
    decorator_lines = [decorator.lineno for decorator in definition.node.decorator_list]
    definition_start = min([definition.node.lineno, *decorator_lines])
    marker_line = definition_start - 1
    if marker_line < 1:
        return None, None

    marker = comments.get(marker_line, "")
    if not marker.startswith(_EXEMPTION_PREFIX):
        return None, None
    if _LIBRARY_CALLBACK_EXEMPTION.fullmatch(marker):
        return "library-callback", marker_line
    primary_match = _PRIMARY_ARGUMENT_EXEMPTION.fullmatch(marker)
    if primary_match is not None:
        return f"primary-argument={primary_match.group('name')}", marker_line
    return "malformed", marker_line


def _regular_violation(
    *,
    definition: _Definition,
    is_noncompliant: bool,
    arithmetic_module: bool,
    parts: tuple[str, ...],
    path: Path,
    positional_parameters: tuple[str, ...],
    comments: dict[int, str],
) -> KeywordOnlyViolation | None:
    exemption, marker_line = _exemption_for(definition=definition, comments=comments)
    violation_line = marker_line if marker_line is not None else definition.node.lineno
    if exemption == "malformed":
        code = "KWO002"
    elif exemption == "library-callback":
        if is_noncompliant and not arithmetic_module:
            return None
        code = "KWO003"
    elif exemption is not None and exemption.startswith("primary-argument="):
        primary_argument = exemption.removeprefix("primary-argument=")
        if not is_noncompliant:
            code = "KWO003"
        elif positional_parameters != (primary_argument,):
            code = "KWO002"
        elif (parts, definition.qualified_name) not in PRIMARY_ARGUMENT_LOADERS:
            code = "KWO005"
        else:
            return None
    elif not is_noncompliant or arithmetic_module:
        return None
    else:
        code = "KWO001"

    return KeywordOnlyViolation(
        path=path,
        line=violation_line,
        qualified_name=definition.qualified_name,
        code=code,
        positional_parameters=positional_parameters,
    )


def _arithmetic_violation(
    *,
    definition: _Definition,
    path: Path,
    positional_parameters: tuple[str, ...],
) -> KeywordOnlyViolation | None:
    if definition.qualified_name in _ARITHMETIC_OPERATORS:
        return None
    return KeywordOnlyViolation(
        path=path,
        line=definition.node.lineno,
        qualified_name=definition.qualified_name,
        code="KWO004",
        positional_parameters=positional_parameters,
    )


def _orphaned_exemption_violations(
    *,
    definitions: list[_Definition],
    path: Path,
    comments: dict[int, str],
) -> list[KeywordOnlyViolation]:
    attached_marker_lines = {
        marker_line
        for definition in definitions
        for _exemption, marker_line in [
            _exemption_for(definition=definition, comments=comments)
        ]
        if marker_line is not None
    }
    violations = []
    for line_number, marker in comments.items():
        if (
            not marker.startswith(_EXEMPTION_PREFIX)
            or line_number in attached_marker_lines
        ):
            continue
        is_recognized = bool(
            _LIBRARY_CALLBACK_EXEMPTION.fullmatch(marker)
            or _PRIMARY_ARGUMENT_EXEMPTION.fullmatch(marker)
        )
        code = "KWO003" if is_recognized else "KWO002"
        violations.append(
            KeywordOnlyViolation(
                path=path,
                line=line_number,
                qualified_name="<module>",
                code=code,
                positional_parameters=(),
            )
        )
    return violations


def _violations_for_source(
    *, path: Path, source_unit: _SourceUnit, repository_root: Path
) -> list[KeywordOnlyViolation]:
    tree = ast.parse(source_unit.source, filename=str(path))
    comments = _standalone_comments(source=source_unit.source)
    parts = repository_parts(path=path, repository_root=repository_root)
    arithmetic_module = parts == _ARITHMETIC_MODULE and _ARITHMETIC_DECLARATION in (
        ast.get_docstring(tree, clean=False) or ""
    )
    used_arithmetic_exemption = False
    violations: list[KeywordOnlyViolation] = []
    visitor = _DefinitionVisitor()
    visitor.visit(tree)
    violations.extend(
        _orphaned_exemption_violations(
            definitions=visitor.definitions,
            path=path,
            comments=comments,
        )
    )
    for definition in visitor.definitions:
        positional_parameters, parameter_count = _parameter_info(
            node=definition.node, is_method=definition.is_method
        )
        is_noncompliant = parameter_count >= 2 and bool(positional_parameters)
        if arithmetic_module:
            violation = _arithmetic_violation(
                definition=definition,
                path=path,
                positional_parameters=positional_parameters,
            )
            if violation is not None:
                violations.append(violation)
            used_arithmetic_exemption |= is_noncompliant and violation is None
        violation = _regular_violation(
            definition=definition,
            is_noncompliant=is_noncompliant,
            arithmetic_module=arithmetic_module,
            parts=parts,
            path=path,
            positional_parameters=positional_parameters,
            comments=comments,
        )
        if violation is not None:
            violations.append(violation)

    if arithmetic_module and not used_arithmetic_exemption:
        violations.append(
            KeywordOnlyViolation(
                path=path,
                line=1,
                qualified_name="<module>",
                code="KWO003",
                positional_parameters=(),
            )
        )
    violations.sort(key=lambda violation: violation.line)
    return [
        replace(
            violation,
            line=violation.line + source_unit.line_offset,
            cell=source_unit.cell,
        )
        for violation in violations
    ]


def _markdown_source_units(*, source: SourceText) -> tuple[_SourceUnit, ...]:
    lines = source.splitlines()
    source_units: list[_SourceUnit] = []
    line_index = 0
    while line_index < len(lines):
        opening_match = _MARKDOWN_FENCE_START.fullmatch(lines[line_index])
        if opening_match is None:
            line_index += 1
            continue

        fence = opening_match.group("fence")
        indentation = len(opening_match.group("indent"))
        closing_fence = re.compile(
            rf"^ {{0,3}}{re.escape(fence[0])}{{{len(fence)},}}[ \t]*$"
        )
        line_offset = line_index + 1
        line_index += 1
        code_lines: list[str] = []
        while line_index < len(lines) and not closing_fence.fullmatch(
            lines[line_index]
        ):
            line = lines[line_index]
            if indentation and line.startswith(" " * indentation):
                line = line[indentation:]
            code_lines.append(line)
            line_index += 1
        source_units.append(
            _SourceUnit(source="\n".join(code_lines), line_offset=line_offset)
        )
        line_index += 1

    return tuple(source_units)


def _notebook_source_units(*, source: SourceText) -> tuple[_SourceUnit, ...]:
    notebook = json.loads(source)
    source_units: list[_SourceUnit] = []
    for cell_number, cell in enumerate(notebook["cells"], start=1):
        if cell.get("cell_type") != "code":
            continue
        cell_source = cell.get("source", "")
        if isinstance(cell_source, list):
            code = "".join(cell_source)
        else:
            code = str(cell_source)
        source_units.append(_SourceUnit(source=code, cell=cell_number))
    return tuple(source_units)


def _source_units_for_path(*, path: Path) -> tuple[_SourceUnit, ...]:
    source = path.read_text()
    if path.suffix == ".py":
        return (_SourceUnit(source=source),)
    if path.suffix == ".md":
        return _markdown_source_units(source=source)
    if path.suffix == ".ipynb":
        return _notebook_source_units(source=source)
    return ()


def find_keyword_only_violations(
    *, paths: Iterable[Path], repository_root: Path = REPOSITORY_ROOT
) -> tuple[KeywordOnlyViolation, ...]:
    """Return convention violations in ``paths`` in stable source order."""
    root = repository_root.resolve()
    return tuple(
        violation
        for path in paths
        for source_unit in _source_units_for_path(path=path)
        for violation in _violations_for_source(
            path=path, source_unit=source_unit, repository_root=root
        )
    )


def _render_violation(violation: KeywordOnlyViolation) -> str:
    if violation.code == "KWO001":
        detail = "make positional parameters keyword-only: " + ", ".join(
            violation.positional_parameters
        )
    elif violation.code == "KWO002":
        detail = "malformed or invalid keyword-only exemption"
    elif violation.code == "KWO003":
        detail = "stale keyword-only exemption"
    elif violation.code == "KWO005":
        detail = (
            "a primary-argument exemption belongs to a reviewed public loader "
            "only; make the parameter keyword-only"
        )
    else:
        detail = "non-operator definition in arithmetic-only module"
    if violation.cell is None:
        location = f"{violation.path}:{violation.line}"
    else:
        location = f"{violation.path}:cell {violation.cell}:line {violation.line}"
    return f"{location}: {violation.code} {violation.qualified_name}: {detail}"


def main(*, paths: Iterable[Path]) -> int:
    """Print violations for pre-commit and return its process exit status.

    A directory is walked for `.py`, `.md` and notebook files; an argument naming
    none exits 2.
    """
    try:
        sources = expand_source_paths(
            paths=paths, suffixes=frozenset({".py", ".md", ".ipynb"})
        )
    except SourcePathError as error:
        return usage_error(error)
    violations = find_keyword_only_violations(paths=sources)
    for violation in violations:
        sys.stdout.write(f"{_render_violation(violation)}\n")
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main(paths=(Path(argument) for argument in sys.argv[1:])))
