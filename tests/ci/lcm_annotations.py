"""Check the annotation rules that only this project needs.

The shared `precise-annotations` hook refuses `object`, `Any`, aliases without a
`type` statement and jaxtyping shapes that ruff breaks. This one adds:

- `LCM001`: bare `str` on a name that has a domain alias (a regime, state,
  action, function, qualified or parameter name), or on a target, source or
  argument name, whose alias is picked by hand;
- `LCM002`: a builtin or standard-library generic without its type arguments
  (`Callable`, `dict`, ...), which leaves them `Any`;
- `LCM003`: a `# noqa` naming an `LCM` code that its line does not report;
- `LCM004`: `HostArray` from `_lcm.typing` in an attribute of a class under
  `src/lcm` or `src/_lcm`, also through a `type` alias of the same file. The
  shared `immutability` hook does not see the writable array behind the name;
- `LCM005`: `object` or `Any` in a notebook, which the shared hook does not read.

The rules apply to parameters, returns, variables, attributes, type aliases,
type-parameter bounds and defaults, class bases and `cast` targets, string
annotations included, and to what is written into `__annotations__`: by an
assignment of a dict display or `dict(...)` call, an item assignment,
`X.__annotations__.update(...)`, or `setattr` or `X.__setattr__` with that name.
A name counts as the type that a module-level import binds it to; a name
rebound in an enclosing function or class is an ordinary name there.

A deliberate finding takes `# noqa: LCMxxx - <reason>` on its line. A code
without a reason suppresses nothing.

`engine_mapping_annotations` and `mapping_order` read annotations and `# noqa`
comments through the helpers below.
"""

import ast
import io
import json
import re
import sys
import tokenize
import types
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from tests.ci.source_paths import SourcePathError, expand_source_paths, usage_error

type SourceText = str


_OBJECT_MODULES = frozenset({"builtins"})
# Modules whose imported names the rules know by their imported spelling.
_TYPING_SOURCES = frozenset(
    {
        "builtins",
        "collections",
        "collections.abc",
        "jaxtyping",
        "types",
        "typing",
        "typing_extensions",
    }
)
_WRITABLE_ARRAYS = frozenset({"HostArray", "HostArraySource"})
_IMPRECISE = frozenset({"object", "Any"})
_FIRST_ARGUMENT_ONLY = frozenset(
    {
        "Annotated",
        "BFloat16",
        "Bool",
        "Complex",
        "Complex64",
        "Complex128",
        "Float",
        "Float16",
        "Float32",
        "Float64",
        "Inexact",
        "Int",
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "Integer",
        "Key",
        "Num",
        "PyTree",
        "Real",
        "Shaped",
        "UInt",
        "UInt8",
        "UInt16",
        "UInt32",
        "UInt64",
    }
)
_TYPE_PARAMETER_FACTORIES = frozenset({"TypeVar", "ParamSpec", "TypeVarTuple"})
# `_lcm.typing`'s runtime definition of `CheckedFrozenDict`, spelled exactly. It is
# the one alias that may skip the `type` statement and, in the engine, name
# `Mapping`: beartype checks a `frozendict`'s entries only through it
# (beartype/beartype#783), and ty reads it as `frozendict[K, V]`.
CHECKED_FROZENDICT_ALIAS = (
    "CheckedFrozenDict = Annotated[Mapping[_K, _V], IsInstance[frozendict]]"
)
# The one module that may hold it, and how it must stand there.
CHECKED_FROZENDICT_MODULE = (
    Path(__file__).resolve().parents[2] / "src" / "_lcm" / "typing.py"
)
_CHECKED_FROZENDICT_GUARDED = "type CheckedFrozenDict[K, V] = frozendict[K, V]"
_CHECKED_FROZENDICT_PARAMETERS = frozenset({"_K = TypeVar('_K')", "_V = TypeVar('_V')"})
_CHECKED_FROZENDICT_IMPORTS = frozendict(
    {
        "Annotated": "typing",
        "IsInstance": "beartype.vale",
        "Mapping": "collections.abc",
        "TYPE_CHECKING": "typing",
        "TypeVar": "typing",
    }
)
_MAPPING_HEADS = frozenset(
    {
        "Mapping",
        "frozendict",
        "dict",
        *(name for name, cls in vars(types).items() if cls is type(vars(type))),
    }
)
_GENERICS = frozenset(
    {
        "AbstractSet",
        "AsyncGenerator",
        "AsyncIterable",
        "AsyncIterator",
        "Awaitable",
        "Callable",
        "ChainMap",
        "Collection",
        "Container",
        "Coroutine",
        "Counter",
        "Generator",
        "ItemsView",
        "Iterable",
        "Iterator",
        "KeysView",
        *_MAPPING_HEADS,
        "MutableMapping",
        "MutableSequence",
        "MutableSet",
        "OrderedDict",
        "Reversible",
        "Sequence",
        "Set",
        "ValuesView",
        "defaultdict",
        "deque",
        "frozenset",
        "list",
        "set",
        "tuple",
        "type",
    }
)
_COLLECTION_HEADS = frozenset(
    {
        "AbstractSet",
        "Collection",
        "Iterable",
        "Iterator",
        "Sequence",
        "frozenset",
        "list",
        "set",
        "tuple",
    }
)
_STATE = r"(?<!post_decision_)(?<!next_)state"
_DOMAIN = r"(?:target|source|arg)(?:_name)?"


@dataclass(frozen=True, kw_only=True)
class _NameRule:
    alias: str | None
    """The alias to name, or `None` when the author picks a domain alias."""

    scalar: re.Pattern[str]
    elements: re.Pattern[str]
    keys: re.Pattern[str] | None = None


_NAME_RULES = (
    _NameRule(
        alias="RegimeName",
        scalar=re.compile(r"(?:\w+_)?regime(?:_name)?"),
        elements=re.compile(r"(?:\w+_)?regime_names"),
        keys=re.compile(r"(?:\w+_)?(?:regime_to_\w+|(?:by|per)_regime(?:_name)?)"),
    ),
    _NameRule(
        alias="StateName",
        scalar=re.compile(rf"(?:\w+_)?{_STATE}(?:_name)?"),
        elements=re.compile(rf"(?:\w+_)?{_STATE}_names"),
    ),
    _NameRule(
        alias="ActionName",
        scalar=re.compile(r"(?:\w+_)?action(?:_name)?"),
        elements=re.compile(r"(?:\w+_)?action_names"),
    ),
    _NameRule(
        alias="FunctionName",
        scalar=re.compile(r"(?:\w+_)?func(?:tion)?(?:_name)?"),
        elements=re.compile(r"(?:\w+_)?func(?:tion)?_names"),
    ),
    _NameRule(
        alias="QualifiedName",
        scalar=re.compile(r"(?:\w+_)?(?:flat_param(?:eter)?_name|q(?:ualified_)?name)"),
        elements=re.compile(
            r"(?:\w+_)?(?:flat_param(?:eter)?_names|q(?:ualified_)?names)"
        ),
    ),
    _NameRule(
        alias="ParameterName",
        scalar=re.compile(r"(?:\w+_)?(?<!signature_)param(?:eter)?_name"),
        elements=re.compile(r"(?:\w+_)?(?<!signature_)param(?:eter)?_names"),
    ),
    _NameRule(
        alias=None,
        scalar=re.compile(rf"(?:\w+_)?{_DOMAIN}"),
        elements=re.compile(rf"(?:\w+_)?{_DOMAIN}s"),
        keys=re.compile(
            rf"(?:\w+_)?(?:{_DOMAIN}s|{_DOMAIN}_to_\w+|(?:by|per)_{_DOMAIN})"
        ),
    ),
)
_NOQA = re.compile(r"#\s*noqa:\s*(?P<codes>[A-Z]+\d+(?:[\s,]+[A-Z]+\d+)*)(?P<rest>.*)")
_NOQA_REASON = re.compile(r"\s+(?:--?|—)\s+\S.*")


@dataclass(frozen=True, kw_only=True)
class AnnotationViolation:
    """One annotation that does not name a precise type."""

    path: Path
    line: int
    code: str
    construct: str
    detail: str
    cell: int | None = None
    """The one-based cell number when `path` is a notebook."""


@dataclass(frozen=True, kw_only=True)
class _Finding:
    line: int
    code: str
    construct: str
    detail: str


@dataclass(frozen=True, kw_only=True)
class _Names:
    """How the names of one scope resolve to the names the rules know."""

    imported: frozendict[str, str]
    """Each local name an import from a known module binds, to the name it imports."""

    modules: frozendict[str, str]
    """Each local name bound to a known module, to that module's name."""

    shadowed: frozenset[str] = frozenset()
    """Names rebound in an enclosing function or class, which stay ordinary."""

    sanctioned: ast.stmt | None
    """The runtime `CheckedFrozenDict` definition when this file holds it."""

    def resolve(self, name: str) -> str:
        return name if name in self.shadowed else self.imported.get(name, name)

    def module(self, name: str) -> str:
        return name if name in self.shadowed else self.modules.get(name, name)


@dataclass(frozen=True, kw_only=True)
class _SourceUnit:
    source: SourceText
    cell: int | None = None


def find_annotation_violations(
    *, paths: Iterable[Path]
) -> tuple[AnnotationViolation, ...]:
    """Return the violations in the `.py` files and notebooks among `paths`.

    Findings keep the order of `paths`, and within a file or cell are sorted by
    line and code.
    """
    return tuple(
        violation for path in paths for violation in _violations_for_path(path=path)
    )


def _violations_for_path(*, path: Path) -> Iterator[AnnotationViolation]:
    names = None
    for unit in _source_units(path=path):
        tree = ast.parse(unit.source)
        names = _imported_names(tree=tree, path=path, previous=names)
        for finding in _findings_for_source(
            source=unit.source, tree=tree, names=names, path=path
        ):
            yield AnnotationViolation(
                path=path,
                line=finding.line,
                code=finding.code,
                construct=finding.construct,
                detail=finding.detail,
                cell=unit.cell,
            )


def main(*, paths: Iterable[Path]) -> int:
    """Print every violation and a count per rule; return the exit status.

    A directory is walked for `.py` files and notebooks; an argument naming none
    exits 2.
    """
    try:
        sources = expand_source_paths(
            paths=paths, suffixes=frozenset({".py", ".ipynb"})
        )
    except SourcePathError as error:
        return usage_error(error)
    violations = find_annotation_violations(paths=sources)
    if not violations:
        return 0
    for violation in violations:
        sys.stdout.write(f"{_render(violation)}\n")
    counts = Counter(violation.code for violation in violations)
    per_code = ", ".join(f"{code} {counts[code]}" for code in sorted(counts))
    files = len({violation.path for violation in violations})
    sys.stdout.write(f"{len(violations)} findings in {files} files: {per_code}\n")
    return 1


def _source_units(*, path: Path) -> tuple[_SourceUnit, ...]:
    if path.suffix == ".py":
        return (_SourceUnit(source=path.read_text()),)
    if path.suffix != ".ipynb":
        return ()
    cells = json.loads(path.read_text())["cells"]
    return tuple(
        _SourceUnit(source="".join(cell["source"]), cell=number)
        for number, cell in enumerate(cells, start=1)
        if cell["cell_type"] == "code"
    )


def _render(violation: AnnotationViolation) -> str:
    location = (
        f"{violation.path}:{violation.line}"
        if violation.cell is None
        else f"{violation.path}:cell {violation.cell}:line {violation.line}"
    )
    return f"{location}: {violation.code} {violation.construct}: {violation.detail}"


def _findings_for_source(
    *, source: SourceText, tree: ast.Module, names: _Names, path: Path
) -> list[_Finding]:
    comments = _comments(source=source)
    in_package = "src" in path.parts and not {"lcm", "_lcm"}.isdisjoint(path.parts)
    visitor = _AnnotationVisitor(
        names=names,
        writable=_writable_names(tree=tree) if in_package else frozenset(),
        imprecise=_IMPRECISE if path.suffix == ".ipynb" else frozenset(),
    )
    visitor.visit(tree)
    findings: list[_Finding] = []
    reported = {(finding.line, finding.code) for finding in visitor.findings}
    for line, (comment, _) in comments.items():
        findings.extend(
            _Finding(
                line=line,
                code="LCM003",
                construct="noqa",
                detail=f"`# noqa: {code}` matches no finding on this line; remove it",
            )
            for code in _noqa_reason(comment=comment)
            if code.startswith("LCM") and (line, code) not in reported
        )
    for finding in visitor.findings:
        noqa = _noqa_reason(comment=comments.get(finding.line, ("", False))[0])
        reason = noqa.get(finding.code)
        if reason is None:
            findings.append(finding)
        elif not reason:
            findings.append(
                replace(
                    finding,
                    detail=f"{finding.detail}; `# noqa: {finding.code}` needs a "
                    f"reason: `# noqa: {finding.code} - <why>`",
                )
            )
    return sorted(findings, key=lambda finding: (finding.line, finding.code))


def _comments(*, source: SourceText) -> dict[int, tuple[str, bool]]:
    """Map each line with a comment to its text and whether it stands alone."""
    lines = source.splitlines()
    comments: dict[int, tuple[str, bool]] = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            line, column = token.start
            comments[line] = (token.string, not lines[line - 1][:column].strip())
    return comments


def _noqa_reason(*, comment: str) -> dict[str, bool]:
    """Map each code a `# noqa:` comment names to whether it gives a reason."""
    match = _NOQA.search(comment)
    if match is None:
        return {}
    has_reason = _NOQA_REASON.fullmatch(match["rest"]) is not None
    return dict.fromkeys(re.split(r"[\s,]+", match["codes"]), has_reason)


class _AnnotationVisitor(ast.NodeVisitor):
    def __init__(
        self, *, names: _Names, writable: frozenset[str], imprecise: frozenset[str]
    ) -> None:
        self._writable = writable
        self._imprecise = imprecise
        self.findings: list[_Finding] = []
        self._generated_values: set[ast.expr] = set()
        self._scopes: list[str] = []
        self._names = names

    def _enter_scope(self, *, kind: str, node: _ScopeNode) -> None:
        self._scopes.append(kind)
        self._names = replace(
            self._names, shadowed=self._names.shadowed | _scope_bindings(node=node)
        )

    def _leave_scope(self, *, shadowed: frozenset[str]) -> None:
        self._scopes.pop()
        self._names = replace(self._names, shadowed=shadowed)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._check_type_params(node.type_params)
        for base in node.bases:
            self._check_type(node=base, construct="base")
        for child in (*node.decorator_list, *node.keywords):
            self.visit(child)
        shadowed = self._names.shadowed
        self._enter_scope(kind="class", node=node)
        for statement in node.body:
            self.visit(statement)
        self._leave_scope(shadowed=shadowed)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _check_generated(self, node: ast.Assign | ast.AnnAssign | ast.Call) -> None:
        for identifier, annotation in generated_annotations(
            node=node, names=self._names
        ):
            self._generated_values.add(annotation)
            self._check_type(node=annotation, construct="generated")
            self._check_label(
                annotation=annotation, identifier=identifier, construct="generated"
            )

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._check_generated(node)
        if isinstance(node.target, ast.Attribute) or self._scopes[-1:] == ["class"]:
            construct = "attribute"
        else:
            construct = "variable"
        self._check_type(node=node.annotation, construct=construct)
        self._check_label(
            annotation=node.annotation,
            identifier=_target_name(node.target),
            construct=construct,
        )
        if node.value is not None:
            self.visit(node.value)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self._check_type_params(node.type_params)
        self._check_type(node=node.value, construct="type-alias")

    def visit_Assign(self, node: ast.Assign) -> None:
        self._check_generated(node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        callee = _head_name(node=node.func, names=self._names)
        self._check_generated(node)
        keywords = node.keywords
        for keyword in keywords:
            if (
                keyword.arg in {"annotation", "return_annotation"}
                and keyword.value not in self._generated_values
            ):
                self._check_type(node=keyword.value, construct="generated")
        if callee == "cast" and (target := _cast_target(node)) is not None:
            self._check_type(node=target, construct="cast")
            arguments = node.args[1:]
            keywords = [keyword for keyword in keywords if keyword.value is not target]
        elif callee == "NewType" and len(node.args) >= 2:
            self._check_type(node=node.args[1], construct="type-alias")
            arguments = node.args[2:]
        elif callee in _TYPE_PARAMETER_FACTORIES:
            for expression in _type_parameter_operands(node):
                self._check_type(node=expression, construct="type-param")
            return
        else:
            self.generic_visit(node)
            return
        for argument in (*arguments, *(keyword.value for keyword in keywords)):
            self.visit(argument)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._check_type_params(node.type_params)
        arguments = node.args
        for argument in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
        ):
            self._check_type(node=argument.annotation, construct="param")
            if argument.annotation is not None:
                self._check_label(
                    annotation=argument.annotation,
                    identifier=argument.arg,
                    construct="param",
                )
        for argument, construct in (
            (arguments.vararg, "vararg"),
            (arguments.kwarg, "kwarg"),
        ):
            if argument is not None:
                self._check_type(node=argument.annotation, construct=construct)
        self._check_type(node=node.returns, construct="return")
        for child in (
            *node.decorator_list,
            *arguments.defaults,
            *(default for default in arguments.kw_defaults if default is not None),
        ):
            self.visit(child)
        shadowed = self._names.shadowed
        self._enter_scope(kind="function", node=node)
        for statement in node.body:
            self.visit(statement)
        self._leave_scope(shadowed=shadowed)

    def _check_type_params(self, type_params: list[ast.type_param]) -> None:
        for type_param in type_params:
            if isinstance(type_param, ast.TypeVar):
                self._check_type(node=type_param.bound, construct="type-param")
            if isinstance(type_param, ast.TypeVar | ast.ParamSpec | ast.TypeVarTuple):
                self._check_type(node=type_param.default_value, construct="type-param")

    def _check_type(self, *, node: ast.expr | None, construct: str) -> None:
        self.findings.extend(
            _Finding(
                line=line,
                code="LCM002",
                construct=construct,
                detail=f"`{name}` without type arguments leaves them `Any`; "
                "spell them out",
            )
            for line, name in _named_types(
                node=node, line_offset=0, names=self._names, wanted=_GENERICS
            )
        )
        self.findings.extend(
            _Finding(
                line=line,
                code="LCM005",
                construct=construct,
                detail=f"`{name}` in a notebook; name the precise type",
            )
            for line, name in _named_types(
                node=node, line_offset=0, names=self._names, wanted=self._imprecise
            )
        )
        if construct == "attribute":
            self.findings.extend(
                _Finding(
                    line=line,
                    code="LCM004",
                    construct=construct,
                    detail=f"`{name}` is a writable array; store a `ReadOnlyHostArray`",
                )
                for line, name in _named_types(
                    node=node,
                    line_offset=0,
                    names=self._names,
                    wanted=self._writable,
                    skip=frozenset({"Callable"}),
                )
            )

    def _check_label(
        self, *, annotation: ast.expr, identifier: str | None, construct: str
    ) -> None:
        if identifier is None:
            return
        detail = _label_detail(
            annotation=annotation, identifier=identifier, names=self._names
        )
        if detail is not None:
            self.findings.append(
                _Finding(
                    line=annotation.lineno,
                    code="LCM001",
                    construct=construct,
                    detail=detail,
                )
            )


def _writable_names(*, tree: ast.Module) -> frozenset[str]:
    """Return the names under which `tree` reaches a writable array of `_lcm.typing`.

    A `type` alias counts if it stands below the names it is built on.
    """
    names = frozenset(
        alias.asname or alias.name
        for node in _module_scope_nodes(tree.body)
        if isinstance(node, ast.ImportFrom) and node.module == "_lcm.typing"
        for alias in node.names
        if alias.name in _WRITABLE_ARRAYS
    )
    plain = _Names(imported=frozendict(), modules=frozendict(), sanctioned=None)
    for node in _module_scope_nodes(tree.body):
        if isinstance(node, ast.TypeAlias) and any(
            _named_types(
                node=node.value,
                line_offset=0,
                names=plain,
                wanted=names,
                skip=frozenset({"Callable"}),
            )
        ):
            names |= {node.name.id}
    return names


def _named_types(
    *,
    node: ast.expr | None,
    line_offset: int,
    names: _Names,
    wanted: frozenset[str],
    skip: frozenset[str] = frozenset(),
) -> Iterator[tuple[int, str]]:
    """Yield the line and name of every `wanted` type without arguments.

    The arguments of a type in `skip` are not read.
    """
    if node is None:
        return
    head = _head_name(node=node, names=names)
    if isinstance(node, ast.Name | ast.Attribute) and head in wanted:
        yield node.lineno + line_offset, str(head)
        return
    if (
        isinstance(node, ast.Subscript)
        and _head_name(node=node.value, names=names) in skip
    ):
        return
    for child, child_offset in _type_children(
        node=node, line_offset=line_offset, names=names
    ):
        yield from _named_types(
            node=child, line_offset=child_offset, names=names, wanted=wanted, skip=skip
        )


def _type_children(
    *, node: ast.expr, line_offset: int, names: _Names
) -> list[tuple[ast.expr, int]]:
    """Return the sub-expressions of a type expression that are types themselves.

    A string is parsed as the type it spells. A subscript contributes its
    arguments, never its head. `Literal` contributes nothing; a jaxtyping dtype,
    `PyTree` and `Annotated` contribute only their first argument, so a shape, a
    structure name or metadata is never read as a type.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        parsed = _parse_type_string(node.value)
        return [] if parsed is None else [(parsed, line_offset + node.lineno - 1)]
    if isinstance(node, ast.Subscript):
        head = _head_name(node=node.value, names=names)
        elements = _subscript_elements(node)
        if head == "Literal":
            elements = []
        elif head in _FIRST_ARGUMENT_ONLY:
            elements = elements[:1]
        return [(element, line_offset) for element in elements]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return [(node.left, line_offset), (node.right, line_offset)]
    if isinstance(node, ast.Tuple | ast.List):
        return [(element, line_offset) for element in node.elts]
    if isinstance(node, ast.Starred):
        return [(node.value, line_offset)]
    return []


def _label_detail(
    *, annotation: ast.expr, identifier: str, names: _Names
) -> str | None:
    name = identifier.lstrip("_")
    annotation = _without_none(_unquoted(annotation))
    if _is_str(node=annotation, names=names):
        role, rule = "", _matching_rule(name=name, shape="scalar")
    elif isinstance(annotation, ast.Subscript) and _is_str(
        node=next(iter(_subscript_elements(annotation)), None), names=names
    ):
        head = _head_name(node=annotation.value, names=names)
        if head in _COLLECTION_HEADS:
            role, rule = "the elements of ", _matching_rule(name=name, shape="elements")
        elif head in _MAPPING_HEADS:
            role, rule = "the keys of ", _matching_rule(name=name, shape="keys")
        else:
            return None
    else:
        return None
    if rule is None:
        return None
    target = "a domain alias" if rule.alias is None else f"`{rule.alias}`"
    verb = "with" if rule.alias is None else "as"
    return f"annotate {role}`{identifier}` {verb} {target}, not `str`"


def _matching_rule(*, name: str, shape: str) -> _NameRule | None:
    for rule in _NAME_RULES:
        pattern = getattr(rule, shape)
        if pattern is not None and pattern.fullmatch(name):
            return rule
    return None


def _subscript_elements(node: ast.Subscript) -> list[ast.expr]:
    return node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]


def _is_spelled(
    *, node: ast.expr, name: str, modules: frozenset[str], names: _Names
) -> bool:
    if isinstance(node, ast.Name):
        return names.resolve(node.id) == name
    return (
        isinstance(node, ast.Attribute)
        and node.attr == name
        and isinstance(node.value, ast.Name)
        and names.module(node.value.id) in modules
    )


def _is_str(*, node: ast.expr | None, names: _Names) -> bool:
    return node is not None and _is_spelled(
        node=node, name="str", modules=_OBJECT_MODULES, names=names
    )


def _unquoted(annotation: ast.expr) -> ast.expr:
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        parsed = _parse_type_string(annotation.value)
        if parsed is not None:
            return parsed
    return annotation


def _without_none(annotation: ast.expr) -> ast.expr:
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        if _is_none(annotation.right):
            return annotation.left
        if _is_none(annotation.left):
            return annotation.right
    return annotation


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _parse_type_string(text: str) -> ast.expr | None:
    try:
        return ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return None


def _head_name(*, node: ast.expr, names: _Names) -> str | None:
    if isinstance(node, ast.Name):
        return names.resolve(node.id)
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


type _GeneratedField = tuple[str | None, ast.expr]


def generated_annotations(
    *, node: ast.Assign | ast.AnnAssign | ast.Call, names: _Names
) -> Iterator[_GeneratedField]:
    """Yield each written annotation and its field name when statically known."""
    if isinstance(node, ast.Call):
        yield from _generated_call_annotations(node=node, names=names)
        return
    if node.value is None:
        return
    targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
    for target in targets:
        if _target_name(target) == "__annotations__":
            yield from _mapping_fields(node=node.value, names=names)
            return
        if (
            isinstance(target, ast.Subscript)
            and _target_name(target.value) == "__annotations__"
        ):
            yield _field_name(target.slice), node.value
            return


def _generated_call_annotations(
    *, node: ast.Call, names: _Names
) -> Iterator[_GeneratedField]:
    """Read annotations installed by update, setattr and __setattr__."""
    func = node.func
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "update"
        and _target_name(func.value) == "__annotations__"
    ):
        yield from _constructor_fields(node=node, names=names)
    elif (
        (
            _is_spelled(node=func, name="setattr", modules=_OBJECT_MODULES, names=names)
            or (isinstance(func, ast.Attribute) and func.attr == "__setattr__")
        )
        and len(node.args) >= 2
        and _field_name(node.args[-2]) == "__annotations__"
    ):
        yield from _mapping_fields(node=node.args[-1], names=names)


def _field_name(key: ast.expr) -> str | None:
    if isinstance(key, ast.Constant) and isinstance(key.value, str):
        return key.value
    return None


def _mapping_fields(*, node: ast.expr, names: _Names) -> Iterator[_GeneratedField]:
    """Read a mapping display, constructor or union without treating keys as types."""
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=True):
            if key is None:
                yield from _mapping_fields(node=value, names=names)
            else:
                yield _field_name(key), value
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        yield from _mapping_fields(node=node.left, names=names)
        yield from _mapping_fields(node=node.right, names=names)
    elif isinstance(node, ast.Call) and _is_spelled(
        node=node.func, name="dict", modules=_OBJECT_MODULES, names=names
    ):
        yield from _constructor_fields(node=node, names=names)
    elif isinstance(node, ast.DictComp):
        if node.value is None:
            yield from _mapping_fields(node=node.key, names=names)
        else:
            yield _field_name(node.key), node.value


def _constructor_fields(*, node: ast.Call, names: _Names) -> Iterator[_GeneratedField]:
    """Read positional and keyword fields passed to `dict` and `update`."""
    for argument in node.args:
        yield from _mapping_or_pairs(node=argument, names=names)
    for keyword in node.keywords:
        if keyword.arg is None:
            yield from _mapping_fields(node=keyword.value, names=names)
        else:
            yield keyword.arg, keyword.value


def _mapping_or_pairs(*, node: ast.expr, names: _Names) -> Iterator[_GeneratedField]:
    if isinstance(node, ast.Tuple | ast.List):
        pairs = node.elts
    elif isinstance(node, ast.GeneratorExp | ast.ListComp):
        pairs = [node.elt]
    else:
        yield from _mapping_fields(node=node, names=names)
        return
    for pair in pairs:
        if isinstance(pair, ast.Starred):
            yield from _mapping_or_pairs(node=pair.value, names=names)
        elif isinstance(pair, ast.Tuple | ast.List) and len(pair.elts) == 2:
            key, value = pair.elts
            yield _field_name(key), value


def _type_parameter_operands(node: ast.Call) -> Iterator[ast.expr]:
    yield from node.args[1:]
    for keyword in node.keywords:
        if keyword.arg in {"bound", "default"}:
            yield keyword.value


def _cast_target(node: ast.Call) -> ast.expr | None:
    """Return the type argument of a `cast` call, positional or keyword."""
    if node.args:
        return node.args[0]
    return next(
        (keyword.value for keyword in node.keywords if keyword.arg == "typ"), None
    )


def _imported_names(
    *,
    tree: ast.Module,
    path: Path | None,
    previous: _Names | None = None,
) -> _Names:
    """Collect the names that module-level imports from known modules bind.

    An import inside a function or class binds only there; a later module-level
    import of a name replaces an earlier one. `path` is the file `tree`
    was read from, `None` for a source with no file.
    """
    if previous is None:
        previous = _Names(imported=frozendict(), modules=frozendict(), sanctioned=None)
    imported = dict(previous.imported)
    modules = dict(previous.modules)
    for node in _module_scope_nodes(tree.body):
        if not isinstance(node, ast.ImportFrom | ast.Import):
            continue
        for alias in node.names:
            local = alias.asname or alias.name.partition(".")[0]
            imported.pop(local, None)
            modules.pop(local, None)
            if isinstance(node, ast.ImportFrom) and (node.module in _TYPING_SOURCES):
                imported[local] = alias.name
            elif isinstance(node, ast.Import) and alias.name in _TYPING_SOURCES:
                # A dotted import binds the top-level package unless it has an alias.
                modules[local] = alias.name if alias.asname else local
    return _Names(
        imported=frozendict(imported),
        modules=frozendict(modules),
        sanctioned=_checked_frozendict_definition(tree=tree, path=path),
    )


def _module_scope_nodes(nodes: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """Yield `nodes` and what they hold in source order, short of a new scope."""
    for node in nodes:
        yield node
        if not isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
        ):
            yield from _module_scope_nodes(ast.iter_child_nodes(node))


def _checked_frozendict_definition(
    *, tree: ast.Module, path: Path | None
) -> ast.stmt | None:
    """Return the runtime `CheckedFrozenDict` definition, if `tree` holds it.

    It is the last statement of the `else:` branch of a module-level
    `if TYPE_CHECKING:` whose body is the `type` statement ty reads, in
    `CHECKED_FROZENDICT_MODULE`. Its runtime branch declares two independent
    type variables. Each variable and required import binds once in the file,
    and `frozendict` names the builtin.
    """
    if path is None or path.resolve() != CHECKED_FROZENDICT_MODULE:
        return None
    module_imports = {
        alias.asname or alias.name: (node.module, alias.name)
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.level == 0
        for alias in node.names
    }
    bindings = Counter(_bound_names(tree))
    if bindings["_K"] != 1 or bindings["_V"] != 1:
        return None
    if bindings["frozendict"] or any(
        bindings[name] != 1 or module_imports.get(name) != (module, name)
        for name, module in _CHECKED_FROZENDICT_IMPORTS.items()
    ):
        return None
    found = [
        statement.orelse[-1]
        for statement in tree.body
        if isinstance(statement, ast.If)
        and isinstance(statement.test, ast.Name)
        and statement.test.id == "TYPE_CHECKING"
        and [ast.unparse(line) for line in statement.body]
        == [_CHECKED_FROZENDICT_GUARDED]
        and len(statement.orelse) == 3
        and {ast.unparse(line) for line in statement.orelse[:-1]}
        == _CHECKED_FROZENDICT_PARAMETERS
        and ast.unparse(statement.orelse[-1]) == CHECKED_FROZENDICT_ALIAS
    ]
    return found[0] if len(found) == 1 else None


def _bound_names(tree: ast.Module) -> Iterator[str]:
    """Yield a name for every binding of it anywhere in `tree`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            yield from (
                alias.asname or alias.name.partition(".")[0] for alias in node.names
            )
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            yield node.id
        elif isinstance(
            node,
            ast.FunctionDef
            | ast.AsyncFunctionDef
            | ast.ClassDef
            | ast.TypeVar
            | ast.ParamSpec
            | ast.TypeVarTuple,
        ):
            yield node.name
        elif isinstance(node, ast.arg):
            yield node.arg
        elif isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar):
            if node.name is not None:
                yield node.name
        elif isinstance(node, ast.MatchMapping) and node.rest is not None:
            yield node.rest
        elif isinstance(node, ast.Global | ast.Nonlocal):
            yield from node.names


type _ScopeNode = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _scope_bindings(*, node: _ScopeNode) -> frozenset[str]:
    """Return the names a function or class body binds other than known imports.

    Nested functions, classes and lambdas bind in their own scopes, so only their
    names count here.
    """
    bound: set[str] = set()
    if not isinstance(node, ast.ClassDef):
        arguments = node.args
        bound.update(
            argument.arg
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                *(a for a in (arguments.vararg, arguments.kwarg) if a is not None),
            )
        )
    pending: list[ast.AST] = list(node.body)
    while pending:
        child = pending.pop()
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bound.add(child.name)
            continue
        if isinstance(child, ast.Lambda):
            continue
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            bound.add(child.id)
        elif isinstance(child, ast.ImportFrom) and child.module not in _TYPING_SOURCES:
            bound.update(alias.asname or alias.name for alias in child.names)
        elif isinstance(child, ast.Import):
            bound.update(
                alias.asname or alias.name.partition(".")[0]
                for alias in child.names
                if alias.name not in _TYPING_SOURCES
            )
        pending.extend(ast.iter_child_nodes(child))
    return frozenset(bound)


def _target_name(target: ast.expr) -> str | None:
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return None


if __name__ == "__main__":
    raise SystemExit(main(paths=[Path(argument) for argument in sys.argv[1:]]))
