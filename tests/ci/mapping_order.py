"""Check that no positions are taken from a mapping's key order.

A mapping carries names and no order: JAX flattens a `dict` or `frozendict` in
sorted key order, so a mapping that passes through a compiled call comes back
key-sorted. Wherever positions are needed, the order comes from an explicit
tuple of names. The rules report a mapping view (`.values()`, `.items()` or
`.keys()`, called without arguments) or a mapping iterated directly that feeds a
positional consumer:

- `MOR001`: the view or mapping splatted into a call;
- `MOR002`: the view or mapping passed directly to `tuple(...)` or `list(...)`,
  or iterated by a generator passed directly to `tuple(...)` or `list(...)`, or
  by a list comprehension that is not reduced in place (`all`, `sum`, `sorted`,
  `frozenset`, ...), or used for unpacking, positional pairing with `zip`,
  or keyed extrema and sorting where ties retain input order;
- `MOR003`: the view or mapping, or a comprehension over it, anywhere inside the
  arguments of an array constructor (`stack`, `concatenate`, `array`,
  `meshgrid`, ...);
- `MOR004`: the view or mapping passed directly to `enumerate(...)`;
- `MOR005`: a `# noqa` naming a code of this check that its line does not report.

A view gets one finding: the code of its direct consumer, else `MOR003`.

The check is syntactic and cannot know types. A name or attribute counts as a
mapping only where its own function (or an enclosing one) calls a view on the
same spelling, annotates it with a mapping type (`Mapping`, `dict`,
`frozendict`, ...; for `self.x`, a class field), or assigns it a dict display or
a mapping constructor or a view. An `isinstance` test limits evidence from
view calls on polymorphic values, while declared mappings retain their type. A mapping
hidden behind a type alias or passed in without such evidence is missed, as is
a loop that appends to a list; `tuple(m)` that a `for` loop only iterates is
not reported.

Mappings iterated directly and views iterated by a comprehension are checked
only in the files that `--iteration-files=<regex>` matches; every other file
gets the view rules alone. Without the option every file gets all rules.

A deliberate finding takes `# noqa: MORxxx - <reason>` on the line of the
view. A code without a reason suppresses nothing.
"""

import ast
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeIs

from tests.ci.precise_annotations import _comments, _noqa_reason
from tests.ci.source_paths import SourcePathError, expand_source_paths, usage_error

type SourceText = str

_VIEWS = frozenset({"values", "items", "keys"})
_SEQUENCES = frozenset({"tuple", "list"})
_ARRAY_CONSTRUCTORS = frozenset(
    {
        "array",
        "asarray",
        "broadcast_arrays",
        "column_stack",
        "concatenate",
        "hstack",
        "ix_",
        "meshgrid",
        "ravel_multi_index",
        "stack",
        "unravel_index",
        "vstack",
    }
)
_MAPPING_TYPES = frozenset(
    {
        "ChainMap",
        "Counter",
        "Mapping",
        "MutableMapping",
        "OrderedDict",
        "defaultdict",
        "dict",
        "frozendict",
    }
)
_MAPPING_BUILDERS = frozenset(
    {"Counter", "OrderedDict", "defaultdict", "dict", "frozendict"}
)
# Consumers whose result does not depend on the order of a list built in place.
_ORDER_FREE = frozenset(
    {
        "all",
        "any",
        "dict",
        "frozendict",
        "frozenset",
        "len",
        "max",
        "min",
        "set",
        "sorted",
        "sum",
    }
)
_SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_REMEDY = "take the values by an explicit tuple of names"
_EVERY_FILE = re.compile("")
_ITERATION_FILES_OPTION = "--iteration-files="


@dataclass(frozen=True, kw_only=True)
class MappingOrderViolation:
    """One mapping view whose key order becomes positions."""

    path: Path
    line: int
    code: str
    construct: str
    detail: str


@dataclass(frozen=True, kw_only=True)
class _Finding:
    line: int
    code: str
    construct: str
    detail: str


def find_mapping_order_violations(
    *, paths: Iterable[Path], iteration_files: re.Pattern[str] = _EVERY_FILE
) -> tuple[MappingOrderViolation, ...]:
    """Return the violations in the `.py` files among `paths`.

    Mappings iterated directly and views iterated by a comprehension are checked
    in the files whose POSIX path `iteration_files` matches (`re.search`).
    Findings keep the order of `paths`, and within a file are sorted by line
    and code.
    """
    return tuple(
        MappingOrderViolation(
            path=path,
            line=finding.line,
            code=finding.code,
            construct=finding.construct,
            detail=finding.detail,
        )
        for path in paths
        if path.suffix == ".py"
        for finding in _findings_for_source(
            source=path.read_text(),
            iteration=iteration_files.search(path.as_posix()) is not None,
        )
    )


def main(
    *, paths: Iterable[Path], iteration_files: re.Pattern[str] = _EVERY_FILE
) -> int:
    """Print every violation and a count per rule; return the exit status.

    A directory is walked for `.py` files; an argument naming none exits 2.
    """
    try:
        sources = expand_source_paths(paths=paths, suffixes=frozenset({".py"}))
    except SourcePathError as error:
        return usage_error(error)
    violations = find_mapping_order_violations(
        paths=sources, iteration_files=iteration_files
    )
    if not violations:
        return 0
    for violation in violations:
        sys.stdout.write(
            f"{violation.path}:{violation.line}: {violation.code} "
            f"{violation.construct}: {violation.detail}\n"
        )
    counts = Counter(violation.code for violation in violations)
    per_code = ", ".join(f"{code} {counts[code]}" for code in sorted(counts))
    files = len({violation.path for violation in violations})
    sys.stdout.write(f"{len(violations)} findings in {files} files: {per_code}\n")
    return 1


def _findings_for_source(*, source: SourceText, iteration: bool) -> list[_Finding]:
    comments = _comments(source=source)
    raw = _view_findings(tree=ast.parse(source), iteration=iteration)
    reported = {(finding.line, finding.code) for finding in raw}
    findings = [
        _Finding(
            line=line,
            code="MOR005",
            construct="noqa",
            detail=f"`# noqa: {code}` matches no finding on this line; remove it",
        )
        for line, (comment, _) in comments.items()
        for code in _noqa_reason(comment=comment)
        if code.startswith("MOR") and (line, code) not in reported  # codespell:ignore
    ]
    for finding in raw:
        reason = _noqa_reason(comment=comments.get(finding.line, ("", False))[0]).get(
            finding.code
        )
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


def _view_findings(*, tree: ast.Module, iteration: bool) -> list[_Finding]:
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    mappings = (
        _mapping_spellings(tree=tree, parents=parents) if iteration else frozendict({})
    )
    findings = []
    for view in ast.walk(tree):
        if not isinstance(view, ast.Call | ast.Name | ast.Attribute):
            continue
        is_view = _is_view(view)
        if not is_view and not _is_known_mapping(
            node=view, parents=parents, mappings=mappings
        ):
            continue
        consumer = _consumer(
            view=view, parents=parents, is_view=is_view, iteration=iteration
        )
        if consumer is None:
            continue
        code, construct, callee = consumer
        spelled = f"`{ast.unparse(view)}`"
        detail = (
            f"{spelled} splatted into a call"
            if code == "MOR001"
            else f"{spelled} passed to `{callee}`"
        )
        findings.append(
            _Finding(
                line=view.lineno,
                code=code,
                construct=construct,
                detail=f"{detail}; {_REMEDY}",
            )
        )
    return findings


def _consumer(
    *,
    view: ast.expr,
    parents: dict[ast.AST, ast.AST],
    is_view: bool,
    iteration: bool,
) -> tuple[str, str, str] | None:
    """Return the code, construct and consumer name of a positional consumer.

    Without `iteration`, a comprehension over the view counts only inside an
    array constructor.
    """
    parent = parents.get(view)
    if isinstance(parent, ast.Starred) and isinstance(parents.get(parent), ast.Call):
        return ("MOR001", "splat", "")
    if iteration and _unpacks(parent=parent, value=view):
        return ("MOR002", "unpack", "sequence unpacking")
    if (
        iteration
        and isinstance(parent, ast.Call)
        and view in parent.args
        and (consumer := _positional_call(parent)) is not None
    ):
        return ("MOR002", consumer, consumer)
    direct = _direct_consumer(view=view, parents=parents, is_view=is_view)
    if direct is not None:
        return direct
    if iteration and isinstance(parent, ast.comprehension) and parent.iter is view:
        return _comprehension_consumer(
            view=view, comprehension=parents[parent], parents=parents
        )
    return _array_consumer(view=view, parents=parents, through_calls=is_view)


def _unpacks(*, parent: ast.AST | None, value: ast.expr) -> bool:
    """A single unstarred target forces a singleton, so order is irrelevant."""
    return (
        isinstance(parent, ast.Assign)
        and parent.value is value
        and any(
            isinstance(target, ast.Tuple | ast.List)
            and (
                len(target.elts) > 1
                or any(isinstance(item, ast.Starred) for item in target.elts)
            )
            for target in parent.targets
        )
    )


def _positional_call(call: ast.Call) -> str | None:
    """Keyed ordering can choose the first of several equal-ranked entries."""
    name = _callee_name(call)
    if name == "zip" and len(call.args) > 1:
        return name
    if (
        name in {"sorted", "min", "max"}
        and len(call.args) == 1
        and any(
            keyword.arg == "key"
            and not (
                isinstance(keyword.value, ast.Constant) and keyword.value.value is None
            )
            for keyword in call.keywords
        )
    ):
        return name
    return None


def _comprehension_consumer(
    *, view: ast.expr, comprehension: ast.AST, parents: dict[ast.AST, ast.AST]
) -> tuple[str, str, str] | None:
    """Return the consumer of a comprehension that iterates `view`.

    A generator counts as the only argument of `tuple` or `list`, a list
    comprehension unless an order-free consumer reduces it in place.
    """
    call = parents.get(comprehension)
    if (
        isinstance(comprehension, ast.GeneratorExp | ast.ListComp)
        and isinstance(call, ast.Call)
        and comprehension in call.args
        and (consumer := _positional_call(call)) is not None
    ):
        return ("MOR002", consumer, consumer)
    name = _callee_name(call) if isinstance(call, ast.Call) else None
    if (
        isinstance(comprehension, ast.GeneratorExp)
        and isinstance(call, ast.Call)
        and call.args == [comprehension]
        and name in _SEQUENCES
    ):
        return ("MOR002", name, name)
    array = _array_consumer(view=view, parents=parents)
    if (
        array is not None
        or not isinstance(comprehension, ast.ListComp)
        or name in _ORDER_FREE
    ):
        return array
    return ("MOR002", "list", "a list comprehension")


def _direct_consumer(
    *, view: ast.expr, parents: dict[ast.AST, ast.AST], is_view: bool
) -> tuple[str, str, str] | None:
    """Return the consumer when `view` is the only argument of `tuple`, `list` or
    the first of `enumerate`; a bare mapping a `for` loop only iterates is none.
    """
    parent = parents.get(view)
    if not (isinstance(parent, ast.Call) and parent.args[:1] == [view]):
        return None
    name = _callee_name(parent)
    looped = isinstance(parents.get(parent), ast.For | ast.AsyncFor)
    if name in _SEQUENCES and len(parent.args) == 1 and (is_view or not looped):
        return ("MOR002", name, name)
    if name == "enumerate":
        return ("MOR004", "enumerate", name)
    return None


def _array_consumer(
    *,
    view: ast.expr,
    parents: dict[ast.AST, ast.AST],
    through_calls: bool = True,
) -> tuple[str, str, str] | None:
    """Return an array constructor consuming this order-bearing expression.

    Known mapping names and view aliases carry order when consumed directly or
    through tuple/list displays. Stop at named lookup, attribute access and an
    intervening call: those consume a value, or need evidence of their own.
    Literal view calls retain the existing ancestor rule.
    """
    node: ast.AST = view
    while (ancestor := parents.get(node)) is not None and not isinstance(
        ancestor, ast.stmt
    ):
        if (
            isinstance(ancestor, ast.Call)
            and node is not ancestor.func
            and _callee_name(ancestor) in _ARRAY_CONSTRUCTORS
        ):
            return ("MOR003", "array", _callee_name(ancestor) or "")
        if not through_calls and not isinstance(
            ancestor, ast.Tuple | ast.List | ast.Starred | ast.keyword
        ):
            return None
        node = ancestor
    return None


def _mapping_spellings(
    *, tree: ast.Module, parents: dict[ast.AST, ast.AST]
) -> frozendict[ast.AST, frozenset[str]]:
    """Map each scope to the spellings it gives evidence of being mappings.

    A class contributes `self.<field>` for each field annotated with a mapping
    type, so that its methods see it.
    """
    found: dict[ast.AST, set[str]] = {}
    viewed: dict[ast.AST, set[str]] = {}
    narrowed: dict[ast.AST, set[str]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and _callee_name(node) == "isinstance"
            and node.args
        ):
            scope = _scope(node=node, parents=parents)
            narrowed.setdefault(scope, set()).add(ast.unparse(node.args[0]))
        elif _is_view(node) and isinstance(node.func, ast.Attribute):
            spelling = ast.unparse(node.func.value)
            viewed.setdefault(_scope(node=node, parents=parents), set()).add(spelling)
        elif isinstance(node, ast.arg) and _is_mapping_type(node.annotation):
            scope = _scope(node=node, parents=parents)
            found.setdefault(scope, set()).add(node.arg)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and (
                _is_mapping_type(node.annotation)
                or (node.value is not None and _is_view(node.value))
            )
        ):
            scope = _scope(node=node, parents=parents)
            name = node.target.id
            found.setdefault(scope, set()).add(
                f"self.{name}" if isinstance(scope, ast.ClassDef) else name
            )
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and (_is_mapping_value(node.value) or _is_view(node.value))
        ):
            scope = _scope(node=node, parents=parents)
            found.setdefault(scope, set()).add(node.targets[0].id)
    for scope, spellings in viewed.items():
        found.setdefault(scope, set()).update(spellings - narrowed.get(scope, set()))
    return frozendict({scope: frozenset(names) for scope, names in found.items()})


def _is_known_mapping(
    *,
    node: ast.AST,
    parents: dict[ast.AST, ast.AST],
    mappings: frozendict[ast.AST, frozenset[str]],
) -> bool:
    if not isinstance(node, ast.Name | ast.Attribute):
        return False
    spelling = ast.unparse(node)
    scope: ast.AST | None = _scope(node=node, parents=parents)
    while scope is not None:
        if spelling in mappings.get(scope, frozenset()):
            return True
        scope = parents.get(scope)
        while scope is not None and not isinstance(scope, _SCOPES):
            scope = parents.get(scope)
    return False


def _scope(*, node: ast.AST, parents: dict[ast.AST, ast.AST]) -> ast.AST:
    """Return the innermost function, lambda, class or module holding `node`.

    A parameter belongs to its function, not to the scope the function is in.
    """
    current = parents[node]
    while not isinstance(current, _SCOPES):
        current = parents[current]
    return current


def _is_mapping_type(annotation: ast.expr | None) -> bool:
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        sides = (annotation.left, annotation.right)
        return any(_is_mapping_type(side) for side in sides) and all(
            _is_mapping_type(side)
            or (isinstance(side, ast.Constant) and side.value is None)
            for side in sides
        )
    if isinstance(annotation, ast.Subscript):
        annotation = annotation.value
    if isinstance(annotation, ast.Name):
        return annotation.id in _MAPPING_TYPES
    if isinstance(annotation, ast.Attribute):
        return annotation.attr in _MAPPING_TYPES
    return False


def _is_mapping_value(value: ast.expr) -> bool:
    if isinstance(value, ast.Dict | ast.DictComp):
        return True
    return isinstance(value, ast.Call) and _callee_name(value) in _MAPPING_BUILDERS


def _is_view(node: ast.AST) -> TypeIs[ast.Call]:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _VIEWS
        and not node.args
        and not node.keywords
    )


def _callee_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


if __name__ == "__main__":
    _arguments = sys.argv[1:]
    _iteration_files = _EVERY_FILE
    if _arguments and _arguments[0].startswith(_ITERATION_FILES_OPTION):
        _iteration_files = re.compile(
            _arguments.pop(0).removeprefix(_ITERATION_FILES_OPTION)
        )
    raise SystemExit(
        main(
            paths=[Path(argument) for argument in _arguments],
            iteration_files=_iteration_files,
        )
    )
