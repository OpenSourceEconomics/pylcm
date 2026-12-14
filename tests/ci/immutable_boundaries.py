"""Check that no mutable or abstract container crosses a boundary in the engine.

Inside `src/_lcm` a value that crosses a function, class or module boundary is a
`tuple`, `frozenset` or `frozendict`; a mutable container may live only inside
one function body. The rules:

- `IMM001`: an annotation that names a refused container anywhere inside it, on
  a function or method parameter, a return, a type-parameter bound or default, a
  class or dataclass attribute (class body or `self.x: ...`), or a module-level
  variable;
- `IMM002`: a type alias defined as such a type (`type X = ...`,
  `X: TypeAlias = ...`, a module-level `X = dict[...]`, `TypeAliasType`,
  `NewType`); annotations that use the alias are not reported again;
- `IMM003`: a class attribute whose default is mutable: a
  `field(default_factory=...)` that builds a mutable container, a
  `field(default=...)` or a plain class-body value that is one;
- `IMM004`: a module-level name bound to a mutable container display or
  constructor (`{}`, `[]`, `set()`, `defaultdict(...)`,
  `WeakValueDictionary()`, ...), except `__all__`;
- `IMM005`: a `TypedDict` definition, a dict at runtime; its fields are not
  reported;
- `IMM006`: a `# noqa` naming an `IMM` code that its line does not report;
- `IMM007`: a `typing.cast` whose target names `frozendict`, `tuple` or
  `frozenset` anywhere in it, applied to a dict, list or set display or
  comprehension or a mutable constructor call: always wrong;
- `IMM008`: any other `typing.cast` whose target names one of those three; it
  needs `# noqa: IMM008 - <why the value is immutable>`.

The cast codes apply anywhere in a file, function bodies included, and are
reported on the line where the `cast(` call starts. A cast is `typing.cast`
reached by name (also renamed on import) or through the `typing` module; a
`cast` from anywhere else is not checked.

The refused containers are `dict`, `list`, `set`, `bytearray`, the
`collections` containers (`defaultdict`, `deque`, `OrderedDict`, `Counter`,
`ChainMap`), the weak containers, their `typing` capitals (`Set` is refused
whether it is `typing.Set` or `collections.abc.Set`), the mutable ABCs, and the
abstract ones that admit a mutable value: `Mapping`, `Sequence`,
`Collection`, `AbstractSet` and `Iterable`. `Iterable` is allowed only as the
outermost type of a return annotation, where a generator declares what it
yields; `Iterator`, `Generator` and their async forms are one-shot streams and
are never refused. Their arguments are checked like any other.

An annotation is read the way `precise_annotations` reads it: a string is
parsed as the type it spells, `Annotated` and jaxtyping dtypes contribute only
their first argument, `Literal` and `type[...]` contribute nothing. `*args`,
`**kwargs` and local variables are not boundaries. `np.ndarray` is out of scope.

An annotation is reported once, at its start, naming every refused container
in it. A deliberate finding takes `# noqa: IMMxxx - <reason>` on the reported
line. A code without a reason suppresses nothing.
"""

import ast
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tests.ci.precise_annotations import (
    SourceText,
    _cast_target,
    _comments,
    _head_name,
    _imported_names,
    _is_implicit_alias,
    _is_type_name,
    _Names,
    _noqa_reason,
    _type_children,
)

_MUTABLE = frozenset(
    {
        "ChainMap",
        "Counter",
        "DefaultDict",
        "Deque",
        "Dict",
        "List",
        "MutableMapping",
        "MutableSequence",
        "MutableSet",
        "OrderedDict",
        "Set",
        "WeakKeyDictionary",
        "WeakSet",
        "WeakValueDictionary",
        "bytearray",
        "defaultdict",
        "deque",
        "dict",
        "list",
        "set",
    }
)
_ABSTRACT = frozenset({"AbstractSet", "Collection", "Iterable", "Mapping", "Sequence"})
_REFUSED = _MUTABLE | _ABSTRACT
_NO_ARGUMENTS_READ = frozenset({"type", "Type"})
_IMMUTABLE = frozenset({"FrozenSet", "Tuple", "frozendict", "frozenset", "tuple"})
_TYPING_MODULES = frozenset({"typing", "typing_extensions"})
_SUMMARY_OPTION = "--summary"

type _Scope = Literal["module", "class", "function"]


@dataclass(frozen=True, kw_only=True)
class BoundaryViolation:
    """One mutable or abstract container at a boundary."""

    path: Path
    line: int
    column: int
    """The one-based column of the reported node."""

    code: str
    message: str


@dataclass(frozen=True, kw_only=True)
class _Finding:
    line: int
    column: int
    code: str
    message: str


def find_boundary_violations(*, paths: Iterable[Path]) -> tuple[BoundaryViolation, ...]:
    """Return the violations in the `.py` files among `paths`.

    Findings keep the order of `paths`, and within a file are sorted by line,
    column and code.
    """
    return tuple(
        BoundaryViolation(
            path=path,
            line=finding.line,
            column=finding.column,
            code=finding.code,
            message=finding.message,
        )
        for path in paths
        if path.suffix == ".py"
        for finding in _findings_for_source(source=path.read_text(encoding="utf-8"))
    )


def main(*, paths: Iterable[Path], summary: bool) -> int:
    """Print every violation, or with `summary` the counts; return the exit status."""
    violations = find_boundary_violations(paths=paths)
    if not violations:
        return 0
    if summary:
        per_code = Counter(violation.code for violation in violations)
        per_file = Counter(str(violation.path) for violation in violations)
        lines = (
            *(f"{code} {per_code[code]}" for code in sorted(per_code)),
            *(f"{path} {per_file[path]}" for path in sorted(per_file)),
            f"{len(violations)} findings in {len(per_file)} files",
        )
    else:
        lines = tuple(
            f"{violation.path}:{violation.line}:{violation.column} "
            f"{violation.code} {violation.message}"
            for violation in violations
        )
    for line in lines:
        sys.stdout.write(f"{line}\n")
    return 1


def _findings_for_source(*, source: SourceText) -> list[_Finding]:
    comments = _comments(source=source)
    tree = ast.parse(source)
    raw = tuple(_raw_findings(tree=tree, names=_imported_names(tree=tree)))
    reported = {(finding.line, finding.code) for finding in raw}
    findings = [
        _Finding(
            line=line,
            column=1,
            code="IMM006",
            message=f"`# noqa: {code}` matches no finding on this line; remove it",
        )
        for line, (comment, _) in comments.items()
        for code in _noqa_reason(comment=comment)
        if code.startswith("IMM") and (line, code) not in reported
    ]
    for finding in raw:
        reason = _noqa_reason(comment=comments.get(finding.line, ("", False))[0]).get(
            finding.code
        )
        if reason is None:
            findings.append(finding)
        elif not reason:
            findings.append(
                _Finding(
                    line=finding.line,
                    column=finding.column,
                    code=finding.code,
                    message=f"{finding.message}; `# noqa: {finding.code}` needs a "
                    "reason",
                )
            )
    return sorted(
        findings, key=lambda finding: (finding.line, finding.column, finding.code)
    )


def _raw_findings(*, tree: ast.Module, names: _Names) -> Iterator[_Finding]:
    yield from _module_state(statements=tree.body, names=names)
    yield from _scope(statements=tree.body, names=names, kind="module")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_typing_cast(node=node.func, names=names):
            yield from _cast(node=node, names=names)


def _is_typing_cast(*, node: ast.expr, names: _Names) -> bool:
    if isinstance(node, ast.Name):
        return names.imported.get(node.id) == "cast"
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "cast"
        and isinstance(node.value, ast.Name)
        and names.module(node.value.id) in _TYPING_MODULES
    )


def _cast(*, node: ast.Call, names: _Names) -> Iterator[_Finding]:
    """Report a cast to a type that names an immutable container."""
    target = _cast_target(node)
    if target is None:
        return
    immutable = tuple(
        dict.fromkeys(
            head for head in _heads(node=target, names=names) if head in _IMMUTABLE
        )
    )
    if not immutable:
        return
    value = (
        node.args[1]
        if len(node.args) >= 2
        else next(
            (keyword.value for keyword in node.keywords if keyword.arg == "val"), None
        )
    )
    spelled = ", ".join(f"`{head}`" for head in immutable)
    if value is not None and _is_mutable_value(node=value, names=names):
        code, message = "IMM007", f"cast to {spelled} hides a mutable container"
    else:
        code, message = (
            "IMM008",
            f"cast to {spelled}; state why the value is immutable in a noqa",
        )
    yield _Finding(
        line=node.lineno, column=node.col_offset + 1, code=code, message=message
    )


def _heads(*, node: ast.expr, names: _Names) -> Iterator[str]:
    """Yield the name of every type head in a type expression, strings parsed."""
    if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
        head = _head_name(
            node=node.value if isinstance(node, ast.Subscript) else node, names=names
        )
        if head is not None:
            yield head
        if head in _NO_ARGUMENTS_READ:
            return
    for child, _ in _type_children(node=node, line_offset=0, names=names):
        yield from _heads(node=child, names=names)


def _scope(
    *, statements: list[ast.stmt], names: _Names, kind: _Scope
) -> Iterator[_Finding]:
    """Walk one module, class or function body; `kind` names the scope."""
    for statement in statements:
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            yield from _function(node=statement, names=names)
        elif isinstance(statement, ast.ClassDef):
            yield from _class(node=statement, names=names)
        elif isinstance(statement, ast.TypeAlias):
            yield from _type_params(params=statement.type_params, names=names)
            yield from _alias(node=statement, value=statement.value, names=names)
        elif isinstance(statement, ast.AnnAssign):
            yield from _annotated_assignment(node=statement, names=names, kind=kind)
        elif isinstance(statement, ast.Assign):
            yield from _assignment(node=statement, names=names, kind=kind)
        else:
            for block in _blocks(statement):
                yield from _scope(statements=block, names=names, kind=kind)


def _blocks(statement: ast.stmt) -> Iterator[list[ast.stmt]]:
    """Yield the statement lists nested in a compound statement of the same scope."""
    for field in ("body", "orelse", "finalbody"):
        block = getattr(statement, field, None)
        if isinstance(block, list):
            yield block
    for handler in getattr(statement, "handlers", ()):
        yield handler.body
    for case in getattr(statement, "cases", ()):
        yield case.body


def _function(
    *, node: ast.FunctionDef | ast.AsyncFunctionDef, names: _Names
) -> Iterator[_Finding]:
    yield from _type_params(params=node.type_params, names=names)
    arguments = node.args
    for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
        yield from _annotation(
            node=argument.annotation,
            names=names,
            what=f"param `{argument.arg}`",
            outer_iterable=False,
        )
    yield from _annotation(
        node=node.returns, names=names, what="return", outer_iterable=True
    )
    yield from _scope(statements=node.body, names=names, kind="function")


def _class(*, node: ast.ClassDef, names: _Names) -> Iterator[_Finding]:
    if any(_head_name(node=base, names=names) == "TypedDict" for base in node.bases):
        yield _typed_dict(node=node)
        return
    yield from _type_params(params=node.type_params, names=names)
    yield from _scope(statements=node.body, names=names, kind="class")


def _typed_dict(*, node: ast.ClassDef | ast.Assign) -> _Finding:
    return _Finding(
        line=node.lineno,
        column=node.col_offset + 1,
        code="IMM005",
        message="a `TypedDict` is a dict at runtime; use a frozen dataclass",
    )


def _type_params(*, params: list[ast.type_param], names: _Names) -> Iterator[_Finding]:
    for param in params:
        if not isinstance(param, ast.TypeVar | ast.ParamSpec | ast.TypeVarTuple):
            continue
        bound = param.bound if isinstance(param, ast.TypeVar) else None
        for node in (bound, param.default_value):
            yield from _annotation(
                node=node,
                names=names,
                what=f"type parameter `{param.name}`",
                outer_iterable=False,
            )


def _annotated_assignment(
    *, node: ast.AnnAssign, names: _Names, kind: _Scope
) -> Iterator[_Finding]:
    if _head_name(node=node.annotation, names=names) == "TypeAlias":
        if node.value is not None:
            yield from _alias(node=node, value=node.value, names=names)
        return
    attribute = isinstance(node.target, ast.Attribute)
    if kind == "function" and not attribute:
        return
    what = "attribute" if attribute or kind == "class" else "variable"
    yield from _annotation(
        node=node.annotation,
        names=names,
        what=f"{what} `{_target_name(node.target)}`",
        outer_iterable=False,
    )
    if kind == "class" and node.value is not None:
        yield from _class_default(value=node.value, names=names)


def _assignment(*, node: ast.Assign, names: _Names, kind: _Scope) -> Iterator[_Finding]:
    (target, *others) = node.targets
    if _call_head(node=node.value, names=names) == "TypedDict":
        yield _typed_dict(node=node)
    elif _call_head(node=node.value, names=names) in {"TypeAliasType", "NewType"}:
        call = node.value
        if isinstance(call, ast.Call) and len(call.args) >= 2:
            yield from _alias(node=node, value=call.args[1], names=names)
    elif (
        kind == "module"
        and not others
        and isinstance(target, ast.Name)
        and _is_type_name(target.id)
        and _is_implicit_alias(value=node.value, names=names)
    ):
        yield from _alias(node=node, value=node.value, names=names)
    elif kind == "class":
        yield from _class_default(value=node.value, names=names)


def _alias(*, node: ast.stmt, value: ast.expr, names: _Names) -> Iterator[_Finding]:
    heads = _refused_heads(node=value, names=names, outer_iterable=False)
    if heads:
        yield _Finding(
            line=node.lineno,
            column=node.col_offset + 1,
            code="IMM002",
            message=f"type alias names a mutable or abstract container: {heads}",
        )


def _class_default(*, value: ast.expr, names: _Names) -> Iterator[_Finding]:
    if _call_head(node=value, names=names) == "field" and isinstance(value, ast.Call):
        for keyword in value.keywords:
            if (
                keyword.arg == "default_factory"
                and _builds_mutable(factory=keyword.value, names=names)
            ) or (
                keyword.arg == "default"
                and _is_mutable_value(node=keyword.value, names=names)
            ):
                yield _default_finding(node=keyword.value)
    elif _is_mutable_value(node=value, names=names):
        yield _default_finding(node=value)


def _default_finding(*, node: ast.expr) -> _Finding:
    return _Finding(
        line=node.lineno,
        column=node.col_offset + 1,
        code="IMM003",
        message="attribute default is a mutable container",
    )


def _module_state(*, statements: list[ast.stmt], names: _Names) -> Iterator[_Finding]:
    """Report module-level names bound to a mutable container, outside any scope."""
    for statement in statements:
        if isinstance(statement, ast.Assign | ast.AnnAssign):
            targets = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else (statement.target,)
            )
            if (
                statement.value is not None
                and _is_mutable_value(node=statement.value, names=names)
                and not any(_target_name(target) == "__all__" for target in targets)
            ):
                yield _Finding(
                    line=statement.lineno,
                    column=statement.col_offset + 1,
                    code="IMM004",
                    message="module-level name bound to a mutable container",
                )
        elif not isinstance(
            statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        ):
            for block in _blocks(statement):
                yield from _module_state(statements=block, names=names)


def _annotation(
    *, node: ast.expr | None, names: _Names, what: str, outer_iterable: bool
) -> Iterator[_Finding]:
    if node is None:
        return
    heads = _refused_heads(node=node, names=names, outer_iterable=outer_iterable)
    if heads:
        yield _Finding(
            line=node.lineno,
            column=node.col_offset + 1,
            code="IMM001",
            message=f"{what} names a mutable or abstract container: {heads}",
        )


def _refused_heads(*, node: ast.expr, names: _Names, outer_iterable: bool) -> str:
    """Return the refused containers in a type expression as "`a`, `b`", or ""."""
    found = tuple(dict.fromkeys(_refused(node=node, names=names, top=outer_iterable)))
    return ", ".join(f"`{name}`" for name in found)


def _refused(*, node: ast.expr, names: _Names, top: bool) -> Iterator[str]:
    """Yield each refused container in `node`; `top` allows an outermost `Iterable`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        for child, _ in _type_children(node=node, line_offset=0, names=names):
            yield from _refused(node=child, names=names, top=top)
        return
    head_node = node.value if isinstance(node, ast.Subscript) else node
    head = _head_name(node=head_node, names=names)
    if head in _REFUSED and not (top and head == "Iterable"):
        yield head
    if head in _NO_ARGUMENTS_READ:
        return
    for child, _ in _type_children(node=node, line_offset=0, names=names):
        yield from _refused(node=child, names=names, top=False)


def _builds_mutable(*, factory: ast.expr, names: _Names) -> bool:
    if isinstance(factory, ast.Lambda):
        return _is_mutable_value(node=factory.body, names=names)
    return _head_name(node=factory, names=names) in _MUTABLE


def _is_mutable_value(*, node: ast.expr, names: _Names) -> bool:
    """Return whether `node` builds a mutable container."""
    if isinstance(
        node, ast.Dict | ast.List | ast.Set | ast.DictComp | ast.ListComp | ast.SetComp
    ):
        return True
    return _call_head(node=node, names=names) in _MUTABLE


def _call_head(*, node: ast.expr | None, names: _Names) -> str | None:
    if isinstance(node, ast.Call):
        return _head_name(node=node.func, names=names)
    return None


def _target_name(target: ast.expr) -> str | None:
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return None


if __name__ == "__main__":
    _arguments = sys.argv[1:]
    _summary = _SUMMARY_OPTION in _arguments
    raise SystemExit(
        main(
            paths=[
                Path(argument) for argument in _arguments if argument != _SUMMARY_OPTION
            ],
            summary=_summary,
        )
    )
