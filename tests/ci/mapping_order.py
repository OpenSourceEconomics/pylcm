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
  or keyed extrema and sorting where ties retain input order (also over a
  tuple or list display that unpacks the view: `min([*m], key=len)`);
- `MOR003`: the view or mapping, or a comprehension over it, anywhere inside the
  arguments of an array constructor (`stack`, `concatenate`, `array`,
  `meshgrid`, ...);
- `MOR004`: the view or mapping passed directly to `enumerate(...)`, as its
  first argument or as `iterable=`;
- `MOR005`: a `# noqa` naming a code of this check that its line does not report;
- `MOR006`: a set whose iteration order becomes positions (see below).

A view gets one finding: the code of its direct consumer, else `MOR003`.

The check is syntactic and cannot know types. A name or attribute counts as a
mapping only where its own function (or an enclosing one) calls a view on the
same spelling, annotates it with a mapping type (`Mapping`, `dict`,
`frozendict`, ...; for `self.x`, a class field), or assigns it a dict display or
a mapping constructor or a view, as the only target or in a chain
(`a = b = m.keys()`). An `isinstance` test limits evidence from
view calls on polymorphic values, while declared mappings retain their type. A mapping
hidden behind a type alias or passed in without such evidence is missed;
`tuple(m)` that a `for` loop only iterates is not reported.

Two walks of a mapping are `MOR002` in the files that `--loop-files=<regex>`
matches. One is a `for` loop over a mapping or a view whose body appends to a
sequence or yields. The other is a mapping, a view or a comprehension over one
unpacked into a tuple or list display (`(*names, *m)`), unless the display's
only reader discards the order: an order-free call, a comprehension, or a `for`
loop whose body neither fills a sequence nor yields, raises or returns an
element. A third walk is `MOR002` in the files that `--pick-files=<regex>`
matches: a `for` loop over a mapping or a view whose body raises (the order
decides which error comes first) or returns anything but a constant (which
element is picked). A loop that only fills a mapping or accumulates in place is
not reported. A parameter annotated as a view (`ItemsView`, `KeysView`,
`ValuesView`) is a mapping in all of these. `for key in sorted(m)` and a walk of
a declared tuple of names that indexes the mapping are the remedies.

Mappings iterated directly and views iterated by a comprehension or a loop are
checked only in the files that `--iteration-files=<regex>` matches; every other
file gets the view rules alone. Without the option every file gets all rules.

A set has no order at all: the iteration order of a set of strings changes with
the interpreter's hash seed, so positions taken from one differ between two
processes. `MOR006` reports a set that feeds one of the consumers above, is
unpacked into a tuple or list display (`(*a_set,)`), is formatted into an
f-string (`f"{a_set}"`), is
joined into a string (`", ".join`), is read through `next(iter(...))`, or is
iterated by a `for` loop whose body appends, adds in place, yields, raises, or
returns a value. `sorted(a_set)` is deterministic and is not reported; whether
sorting is the right order is a separate question. Neither is a set splatted
into a reduction (`min(x, *a_set)`).

A set that only fills a mapping is not reported: a dict comprehension over the
set, a generator of pairs over it handed directly to `dict` or `frozendict`,
and a `for` loop over it whose body does nothing order-dependent but assign by
subscript or call `.setdefault(...)`. A loop that also appends, raises or does
anything else from the list above stays reported. The fill must also give the
same mapping in every order, so each key it writes must be one of:

- distinct for distinct elements: the loop target itself, a tuple holding the
  target (or all of its names), or a string built from the target and
  constants alone (`f"next_{name}"`, `"next_" + name`), also through a local
  that the loop body binds once to such a key;
- written with a value independent of the set element, including through
  local bindings, so a collision stores the same value whatever comes first;
- a set union made with `.setdefault(key, set())` and `.add` or `.update`.

A dictionary update can overwrite an entry. For nested updates either the outer
or the inner key must separate elements with different values. Reads from the
accumulating mapping can depend on previous visits even for distinct keys. A
lookup of the current element alone is safe when all writes use that key.

Any other key may collide, and the element written last wins: `MOR006`. The set
order then becomes the insertion order of that mapping and nothing else, and
the exemption rests on three things that keep
an insertion order from becoming a position: `MOR001` to `MOR005` make readers
take values from a mapping by name; JAX flattens a `dict` or `frozendict` in
sorted key order; and `dags` sorts the free arguments of a composed function, so
neither the order of a function pool nor that of keyword arguments reaches the
traced program. One case escapes all three: a comprehension or loop whose VALUE
expression emits traced operations while it runs under a trace puts the set order
into the compiled program (measured: 24 orders of four names gave 24 different
jaxprs). The check does not detect that case, because it cannot tell from the
syntax whether a call is traced; no such site was found when the exemption was
introduced, and the test that solves under two hash seeds and compares
fingerprints and compiled-program keys is the guard.

An expression counts as a set where it is a set display or comprehension, a call
of `set` or `frozenset`, `|`, `&`, `-` or `^` with a set operand or a
`.keys()`/`.items()` view, a set method that returns a set, a name annotated
`set`, `frozenset` or `AbstractSet` or assigned only such values, a call of a
function annotated to return a set, or an attribute that every class declaring
it annotates as a set. Functions and attributes are read from the checked files
and from the files or directories given by `--set-declarations=<path>`, so that
a set declared in one module is known where another module iterates it. The set
rule runs in the files that `--set-files=<regex>` matches, without the option in
every file.

A deliberate finding takes `# noqa: MORxxx - <reason>` on the line of the
view. A code without a reason suppresses nothing.
"""

import ast
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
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
        "ItemsView",
        "KeysView",
        "Mapping",
        "MutableMapping",
        "OrderedDict",
        "ValuesView",
        "defaultdict",
        "dict",
        "frozendict",
    }
)
_MAPPING_BUILDERS = frozenset(
    {"ChainMap", "Counter", "OrderedDict", "defaultdict", "dict", "frozendict"}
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
_SET_TYPES = frozenset({"AbstractSet", "MutableSet", "Set", "frozenset", "set"})
_SET_BUILDERS = frozenset({"frozenset", "set"})
_SET_METHODS = frozenset(
    {"copy", "difference", "intersection", "symmetric_difference", "union"}
)
_SET_OPERATORS = (ast.BitOr, ast.BitAnd, ast.Sub, ast.BitXor)
_SET_VIEWS = frozenset({"items", "keys"})
_MAPPING_FILLERS = frozenset({"dict", "frozendict"})
# What a `for` loop over a set may do without taking positions from it.
_MAPPING_FILLING_OUTPUTS = frozenset(
    {"assigns by subscript", "calls `.setdefault(...)`"}
)
# What a `for` loop over a mapping may do: fill a mapping or accumulate in place.
_MAPPING_LOOP_FREE_OUTPUTS = _MAPPING_FILLING_OUTPUTS | {"adds in place"}
# The constructs that `--loop-files` turns on.
_WALK_CONSTRUCTS = frozenset({"loop", "display"})
# What `--pick-files` turns on: the order picks an error or an element.
_PICK_OUTPUTS = frozenset({"raises", "returns a value"})
_SEQUENCE_FILLERS = frozenset({"append", "appendleft", "extend", "insert"})
_PROPERTIES = frozenset({"cached_property", "property"})
_SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_REMEDY = "take the values by an explicit tuple of names"
_SET_REMEDY = (
    "a set has no order: take it from a declared tuple of names, or sort at an "
    "I/O boundary"
)
_EVERY_FILE = re.compile("")
_ITERATION_FILES_OPTION = "--iteration-files="
_LOOP_FILES_OPTION = "--loop-files="
_PICK_FILES_OPTION = "--pick-files="
_SET_FILES_OPTION = "--set-files="
_SET_DECLARATIONS_OPTION = "--set-declarations="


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


@dataclass(frozen=True, kw_only=True)
class _SetDeclarations:
    """Names that every declaration in the read files annotates as a set."""

    attributes: frozenset[str]
    functions: frozenset[str]


@dataclass(frozen=True, kw_only=True)
class _Sets:
    """What one file gives evidence of being a set.

    `known` holds, per scope, the spellings that are sets there; `bound` the
    spellings a scope binds at all, which hide an outer scope's set.
    """

    parents: dict[ast.AST, ast.AST]
    known: frozendict[ast.AST, frozenset[str]]
    bound: frozendict[ast.AST, frozenset[str]]
    declarations: _SetDeclarations


def find_mapping_order_violations(
    *,
    paths: Iterable[Path],
    iteration_files: re.Pattern[str] = _EVERY_FILE,
    loop_files: re.Pattern[str] = _EVERY_FILE,
    pick_files: re.Pattern[str] = _EVERY_FILE,
    set_files: re.Pattern[str] = _EVERY_FILE,
    set_declarations: Iterable[Path] = (),
) -> tuple[MappingOrderViolation, ...]:
    """Return the violations in the `.py` files among `paths`.

    Mappings iterated directly and views iterated by a comprehension are checked
    in the files whose POSIX path `iteration_files` matches (`re.search`), loops
    over them that fill a sequence and displays that unpack them where
    `loop_files` matches as well, loops over them that raise or return an
    element where `pick_files` matches as well, and sets in the files
    `set_files` matches. Attributes and functions declared as sets
    are read from `paths` and from the `.py` files `set_declarations` names.
    Findings keep the order of `paths`, and within a file are sorted by line
    and code.
    """
    paths = tuple(path for path in paths if path.suffix == ".py")
    declarations = _set_declarations(
        sources=tuple(path.read_text() for path in (*paths, *set_declarations))
    )
    return tuple(
        MappingOrderViolation(
            path=path,
            line=finding.line,
            code=finding.code,
            construct=finding.construct,
            detail=finding.detail,
        )
        for path in paths
        for finding in _findings_for_source(
            source=path.read_text(),
            iteration=iteration_files.search(path.as_posix()) is not None,
            loops=loop_files.search(path.as_posix()) is not None,
            picks=pick_files.search(path.as_posix()) is not None,
            declarations=(
                declarations if set_files.search(path.as_posix()) is not None else None
            ),
        )
    )


def main(
    *,
    paths: Iterable[Path],
    iteration_files: re.Pattern[str] = _EVERY_FILE,
    loop_files: re.Pattern[str] = _EVERY_FILE,
    pick_files: re.Pattern[str] = _EVERY_FILE,
    set_files: re.Pattern[str] = _EVERY_FILE,
    set_declarations: Iterable[Path] = (),
) -> int:
    """Print every violation and a count per rule; return the exit status.

    A directory is walked for `.py` files; an argument naming none exits 2.
    """
    suffixes = frozenset({".py"})
    try:
        sources = expand_source_paths(paths=paths, suffixes=suffixes)
        declaring = expand_source_paths(paths=set_declarations, suffixes=suffixes)
    except SourcePathError as error:
        return usage_error(error)
    violations = find_mapping_order_violations(
        paths=sources,
        iteration_files=iteration_files,
        loop_files=loop_files,
        pick_files=pick_files,
        set_files=set_files,
        set_declarations=declaring,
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


def _findings_for_source(
    *,
    source: SourceText,
    iteration: bool,
    loops: bool,
    picks: bool,
    declarations: _SetDeclarations | None,
) -> list[_Finding]:
    """Return the findings of one file; `declarations` is None where sets are
    not checked, and a `# noqa: MOR006` there is not reported as unused.
    """
    comments = _comments(source=source)
    tree = ast.parse(source)
    raw = [
        finding
        for finding in _view_findings(tree=tree, iteration=iteration)
        if (loops or finding.construct not in _WALK_CONSTRUCTS)
        and (picks or finding.construct != "pick")
    ]
    if declarations is not None:
        raw += _set_findings(tree=tree, declarations=declarations)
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
        if code.startswith("MOR")  # codespell:ignore
        and (line, code) not in reported
        and (declarations is not None or code != "MOR006")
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
        if code == "MOR001":
            detail = f"{spelled} splatted into a call"
        elif construct in {"loop", "pick"}:
            detail = f"{spelled} iterated by a `for` loop that {callee}"
        elif construct == "display":
            detail = f"{spelled} unpacked into {callee}"
        else:
            detail = f"{spelled} passed to `{callee}`"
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
    if (
        iteration
        and isinstance(parent, ast.For | ast.AsyncFor | ast.comprehension)
        and parent.iter is view
    ):
        return _iteration_consumer(view=view, iterating=parent, parents=parents)
    return _array_consumer(view=view, parents=parents, through_calls=is_view) or (
        _display_consumer(node=view, parents=parents) if iteration else None
    )


def _iteration_consumer(
    *,
    view: ast.expr,
    iterating: ast.For | ast.AsyncFor | ast.comprehension,
    parents: dict[ast.AST, ast.AST],
) -> tuple[str, str, str] | None:
    """Return the consumer of a loop or comprehension that iterates `view`."""
    if isinstance(iterating, ast.comprehension):
        return _comprehension_consumer(
            view=view, comprehension=parents[iterating], parents=parents
        )
    outputs = _mapping_loop_outputs(iterating)
    filled = tuple(output for output in outputs if output not in _PICK_OUTPUTS)
    if filled:
        return ("MOR002", "loop", min(filled))
    return ("MOR002", "pick", min(outputs)) if outputs else None


def _mapping_loop_outputs(loop: ast.For | ast.AsyncFor) -> tuple[str, ...]:
    """Say how the body of `loop` shows the order of the mapping it walks."""
    return tuple(
        output
        for output in _loop_outputs(loop=loop, sequences_only=False)
        if output not in _MAPPING_LOOP_FREE_OUTPUTS
    )


def _display_consumer(
    *, node: ast.expr, parents: dict[ast.AST, ast.AST]
) -> tuple[str, str, str] | None:
    """Return the display finding of `node` unpacked into a tuple or list display.

    The display holds the elements in the order of the mapping. It is not
    reported where its only reader discards that order: an order-free call
    (`frozenset`, `any`, `sorted`, ...), a comprehension, or a `for` loop whose
    body neither fills a sequence nor yields, raises or returns an element.
    """
    starred = parents.get(node)
    display = parents.get(starred) if isinstance(starred, ast.Starred) else None
    if not isinstance(display, ast.Tuple | ast.List):
        return None
    reader = parents.get(display)
    if (
        isinstance(reader, ast.Call)
        and display in reader.args
        and (consumer := _positional_call(reader)) is not None
    ):
        return ("MOR002", consumer, consumer)
    if isinstance(reader, ast.Call) and _callee_name(reader) in _ORDER_FREE:
        return None
    if isinstance(reader, ast.comprehension) and reader.iter is display:
        return None
    if (
        isinstance(reader, ast.For | ast.AsyncFor)
        and reader.iter is display
        and not _mapping_loop_outputs(reader)
    ):
        return None
    return ("MOR002", "display", "a tuple or list display")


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
    if array is None and isinstance(comprehension, ast.GeneratorExp | ast.ListComp):
        display = _display_consumer(node=comprehension, parents=parents)
        if display is not None:
            return display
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
    if _enumerate_keyword(node=view, parents=parents):
        return ("MOR004", "enumerate", "enumerate")
    if not (isinstance(parent, ast.Call) and parent.args[:1] == [view]):
        return None
    name = _callee_name(parent)
    looped = isinstance(parents.get(parent), ast.For | ast.AsyncFor)
    if name in _SEQUENCES and len(parent.args) == 1 and (is_view or not looped):
        return ("MOR002", name, name)
    if name == "enumerate":
        return ("MOR004", "enumerate", name)
    return None


def _enumerate_keyword(*, node: ast.expr, parents: dict[ast.AST, ast.AST]) -> bool:
    """Whether `node` is the `iterable=` keyword of an `enumerate` call."""
    keyword = parents.get(node)
    call = parents.get(keyword) if isinstance(keyword, ast.keyword) else None
    return (
        isinstance(keyword, ast.keyword)
        and keyword.arg == "iterable"
        and isinstance(call, ast.Call)
        and _callee_name(call) == "enumerate"
    )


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


def _loop_outputs(
    *, loop: ast.For | ast.AsyncFor, sequences_only: bool
) -> tuple[str, ...]:
    """Say every way the body of `loop` turns the iteration order into output.

    Appending to a sequence and yielding always count. Unless `sequences_only`,
    so do an assignment by subscript (it fixes a mapping's insertion order), an
    in-place addition, a `raise` (which error comes first) and a `return` of
    anything but a constant (which element is picked).
    """
    outputs = []
    pending: list[ast.AST] = [*loop.body, *loop.orelse]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        output = _statement_output(node=node, sequences_only=sequences_only)
        if output is not None:
            outputs.append(output)
        pending.extend(ast.iter_child_nodes(node))
    return tuple(outputs)


def _statement_output(*, node: ast.AST, sequences_only: bool) -> str | None:
    if isinstance(node, ast.Yield | ast.YieldFrom):
        return "yields"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        fillers = (
            _SEQUENCE_FILLERS if sequences_only else _SEQUENCE_FILLERS | {"setdefault"}
        )
        return f"calls `.{node.func.attr}(...)`" if node.func.attr in fillers else None
    return None if sequences_only else _ordered_statement(node)


def _ordered_statement(node: ast.AST) -> str | None:
    """Say how a statement other than a sequence filler depends on the order."""
    if isinstance(node, ast.Assign | ast.AnnAssign):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(target, ast.Subscript) for target in targets):
            return "assigns by subscript"
    if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
        return "adds in place"
    if isinstance(node, ast.Raise):
        return "raises"
    if (
        isinstance(node, ast.Return)
        and node.value is not None
        and not isinstance(node.value, ast.Constant)
    ):
        return "returns a value"
    return None


def _set_findings(
    *, tree: ast.Module, declarations: _SetDeclarations
) -> list[_Finding]:
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    sets = _known_sets(tree=tree, parents=parents, declarations=declarations)
    findings = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.expr) or not _is_set(node=node, sets=sets):
            continue
        consumer = _set_consumer(node=node, parents=parents)
        if consumer is None:
            continue
        construct, use = consumer
        findings.append(
            _Finding(
                line=node.lineno,
                code="MOR006",
                construct=construct,
                detail=f"`{ast.unparse(node)}` {use}; {_SET_REMEDY}",
            )
        )
    return findings


def _set_consumer(
    *, node: ast.expr, parents: dict[ast.AST, ast.AST]
) -> tuple[str, str] | None:
    """Return the construct and a phrase for the positional consumer of a set."""
    parent = parents.get(node)
    if isinstance(parent, ast.Starred):
        return _set_splat_consumer(into=parents.get(parent), parents=parents)
    if _unpacks(parent=parent, value=node) or isinstance(parent, ast.FormattedValue):
        return (
            ("format", "formatted into a string")
            if isinstance(parent, ast.FormattedValue)
            else ("unpack", "unpacked into several names")
        )
    if isinstance(parent, ast.For | ast.AsyncFor) and parent.iter is node:
        return _set_loop_consumer(loop=parent)
    if isinstance(parent, ast.comprehension) and parent.iter is node:
        return _set_comprehension_consumer(
            node=node, comprehension=parents[parent], parents=parents
        )
    if isinstance(parent, ast.Call) and node in parent.args:
        called = _set_call_consumer(node=node, call=parent, outer=parents.get(parent))
    elif _enumerate_keyword(node=node, parents=parents):
        called = ("enumerate", "passed to `enumerate`")
    else:
        called = None
    if called is not None:
        return called
    array = _array_consumer(view=node, parents=parents, through_calls=False)
    return None if array is None else ("array", f"passed to `{array[2]}`")


def _set_splat_consumer(
    *, into: ast.AST | None, parents: dict[ast.AST, ast.AST]
) -> tuple[str, str] | None:
    """Return the consumer of a starred set: a call or a tuple or list display.

    A display that is itself iterated or passed on carries the set's order to
    its own consumer, which decides; any other display is the consumer.
    """
    if isinstance(into, ast.Tuple | ast.List):
        outer = parents.get(into)
        if isinstance(outer, ast.For | ast.AsyncFor | ast.comprehension):
            return _set_consumer(node=into, parents=parents)
        if isinstance(outer, ast.Call):
            consumer = _set_consumer(node=into, parents=parents)
            if (
                consumer is not None
                or _callee_name(outer) in _ORDER_FREE | _SET_METHODS
            ):
                return consumer
        name = "tuple" if isinstance(into, ast.Tuple) else "list"
        return (name, f"unpacked into a {name} display")
    if isinstance(into, ast.Call) and (
        _callee_name(into) not in _ORDER_FREE | _SET_METHODS
    ):
        return ("splat", "splatted into a call")
    return None


def _set_call_consumer(
    *, node: ast.expr, call: ast.Call, outer: ast.AST | None
) -> tuple[str, str] | None:
    """Return the consumer when the set is a positional argument of `call`."""
    name = _callee_name(call)
    if (consumer := _positional_call(call)) is not None:
        return (consumer, f"passed to `{consumer}`")
    if name in _SEQUENCES and len(call.args) == 1:
        if isinstance(outer, ast.For | ast.AsyncFor) and outer.iter is call:
            return _set_loop_consumer(loop=outer)
        return (name, f"passed to `{name}`")
    uses = {
        "enumerate": call.args[0] is node,
        "join": isinstance(call.func, ast.Attribute),
        "iter": isinstance(outer, ast.Call) and _callee_name(outer) == "next",
    }
    if name is None or not uses.get(name, False):
        return None
    return {
        "enumerate": ("enumerate", "passed to `enumerate`"),
        "join": ("join", "joined into a string"),
        "iter": ("first", "read through `next(iter(...))`"),
    }[name]


def _set_loop_consumer(*, loop: ast.For | ast.AsyncFor) -> tuple[str, str] | None:
    """Return the consumer of a set that `loop` iterates, if not a mapping alone."""
    outputs = sorted(
        set(_loop_outputs(loop=loop, sequences_only=False)) - _MAPPING_FILLING_OUTPUTS
    )
    if outputs:
        return ("loop", f"iterated by a `for` loop that {outputs[0]}")
    if _loop_fill_collides(loop):
        return ("loop", f"iterated by a `for` loop that {_COLLIDES}")
    return None


def _set_comprehension_consumer(
    *, node: ast.expr, comprehension: ast.AST, parents: dict[ast.AST, ast.AST]
) -> tuple[str, str] | None:
    """Return the consumer of a comprehension that iterates the set `node`."""
    call = parents.get(comprehension)
    iterated = parents[node]
    target = iterated.target if isinstance(iterated, ast.comprehension) else None
    fill = _comprehension_fill(comprehension=comprehension, call=call)
    if fill is not None:
        # Filling a mapping takes no positions: its readers take values by name.
        key, value = fill
        if target is None or (
            key is not None
            and value is not None
            and _comprehension_write_is_safe(
                key=key, value=value, target=target, comprehension=comprehension
            )
        ):
            return None
        return ("fill", _COLLIDES)
    if (
        isinstance(comprehension, ast.GeneratorExp | ast.ListComp)
        and isinstance(call, ast.Call)
        and call.args == [comprehension]
        and _callee_name(call) == "join"
        and isinstance(call.func, ast.Attribute)
    ):
        return ("join", "joined into a string")
    consumer = _comprehension_consumer(
        view=node, comprehension=comprehension, parents=parents
    )
    if consumer is None:
        return None
    _, construct, callee = consumer
    return (
        construct,
        f"iterated by {callee}"
        if callee.startswith("a ")
        else f"iterated into `{callee}`",
    )


_COLLIDES = "fills a mapping whose keys may collide"


def _comprehension_fill(
    *, comprehension: ast.AST, call: ast.AST | None
) -> tuple[ast.expr | None, ast.expr | None] | None:
    """Return the key and value a comprehension fills a mapping with, if it does.

    A dict comprehension, or a generator or list handed alone to `dict` or
    `frozendict`; a key or value is `None` where the shape is no pair (a `**`
    unpacking comprehension, a generator of anything but 2-tuples).
    """
    if isinstance(comprehension, ast.DictComp):
        return comprehension.key, comprehension.value
    if not (
        isinstance(comprehension, ast.GeneratorExp | ast.ListComp)
        and isinstance(call, ast.Call)
        and call.args == [comprehension]
        and _callee_name(call) in _MAPPING_FILLERS
    ):
        return None
    pair = comprehension.elt
    if isinstance(pair, ast.Tuple) and len(pair.elts) == 2:
        return pair.elts[0], pair.elts[1]
    return None, None


@dataclass(frozen=True, kw_only=True)
class _Write:
    """A mapping entry written during one visit to a set element."""

    receiver: ast.expr
    key: ast.expr
    value: ast.expr


def _loop_fill_collides(loop: ast.For | ast.AsyncFor) -> bool:
    """Check individual writes and dependencies between writes to the same mapping."""
    nodes = tuple(_own_nodes((*loop.body, *loop.orelse)))
    writes = tuple(_mapping_writes(nodes))
    if not writes:
        return False

    bindings = tuple(_local_bindings(nodes))
    bound = Counter(
        node.id
        for node in nodes
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
    )
    aliases = frozendict(
        {
            target.id: node.value
            for node in nodes
            if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None
            for target in _binding_targets(node)
            if isinstance(target, ast.Name) and bound[target.id] == 1
        }
    )
    names = _names_in(loop.target)
    dependent = _dependent_names(names=names, bindings=bindings)
    local = (
        frozenset()
        if names.intersection(bound)
        else _local_reads(nodes=nodes, writes=writes, target=loop.target)
    )
    accumulating = _dependent_names(
        names=frozenset(ast.unparse(write.receiver) for write in writes)
        | _carried_names(nodes=nodes, dependent=dependent - names),
        local=local,
        bindings=bindings,
    )
    for write in writes:
        if _reads(node=write.key, names=accumulating, local=local) or _reads(
            node=write.value, names=accumulating, local=local
        ):
            return True
        if not _reads(node=write.value, names=dependent):
            continue
        if names.intersection(bound) or not _is_injective(
            key=write.key, target=loop.target, names=names, aliases=aliases
        ):
            return True
        if _overlapping_key(write=write, writes=writes):
            return True
    return False


def _local_reads(
    *, nodes: tuple[ast.AST, ...], writes: tuple[_Write, ...], target: ast.expr
) -> frozenset[ast.expr]:
    """Ignore only the receiver of a lookup confined to the current element.

    Reading a default argument or a different entry can still observe earlier
    visits. A second key expression can make even this entry observable.
    """
    receivers = frozenset(
        ast.unparse(write.receiver)
        for write in writes
        if ast.unparse(write.key) == ast.unparse(target)
        and not _overlapping_key(write=write, writes=writes)
    )
    return frozenset(
        receiver
        for node in nodes
        if (lookup := _lookup(node)) is not None
        for receiver, key in (lookup,)
        if ast.unparse(receiver) in receivers
        and ast.unparse(key) == ast.unparse(target)
    )


def _lookup(node: ast.AST) -> tuple[ast.expr, ast.expr] | None:
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        return node.value, node.slice
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and node.args
    ):
        return node.func.value, node.args[0]
    return None


def _overlapping_key(*, write: _Write, writes: tuple[_Write, ...]) -> bool:
    """Different key expressions can address the same slot on different visits."""
    return any(
        other is not write
        and ast.unparse(other.receiver) == ast.unparse(write.receiver)
        and ast.unparse(other.key) != ast.unparse(write.key)
        for other in writes
    )


def _carried_names(
    *, nodes: tuple[ast.AST, ...], dependent: frozenset[str]
) -> frozenset[str]:
    """A read before a local's first assignment can see the previous visit."""
    assigned: set[str] = set()
    carried: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Name) and node.id in dependent:
            if isinstance(node.ctx, ast.Store):
                assigned.add(node.id)
            elif node.id not in assigned:
                carried.add(node.id)
    return frozenset(carried & assigned)


def _mapping_writes(nodes: tuple[ast.AST, ...]) -> Iterator[_Write]:
    for node in nodes:
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            for written in _subscripts(_binding_targets(node)):
                yield _Write(
                    receiver=written.value,
                    key=_entry_key(receiver=written.value, key=written.slice),
                    value=node.value,
                )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "setdefault" and node.args:
                yield _Write(
                    receiver=node.func.value,
                    key=node.args[0],
                    value=node.args[1] if len(node.args) > 1 else ast.Constant(None),
                )
            elif node.func.attr == "update":
                yield from _updates(call=node, receiver=node.func.value)


def _updates(*, call: ast.Call, receiver: ast.expr) -> Iterator[_Write]:
    """An update of a nested dictionary selects both an outer and an inner key."""
    nested = isinstance(receiver, ast.Call) and _is_setdefault(receiver)
    if (
        nested
        and isinstance(receiver, ast.Call)
        and len(receiver.args) > 1
        and _is_set_builder(receiver.args[1])
    ):
        return
    for key, value in _update_entries(call=call, nested=nested):
        yield _Write(
            receiver=receiver,
            key=_entry_key(receiver=receiver, key=key),
            value=value,
        )


def _entry_key(*, receiver: ast.expr, key: ast.expr) -> ast.expr:
    if isinstance(receiver, ast.Call) and _is_setdefault(receiver) and receiver.args:
        return ast.Tuple(elts=[receiver.args[0], key], ctx=ast.Load())
    return key


def _is_set_builder(node: ast.expr) -> bool:
    return isinstance(node, ast.Set) or (
        isinstance(node, ast.Call) and _callee_name(node) == "set"
    )


def _update_entries(
    *, call: ast.Call, nested: bool
) -> Iterator[tuple[ast.expr, ast.expr]]:
    for keyword in call.keywords:
        yield ast.Constant(keyword.arg), keyword.value
    for argument in call.args:
        if isinstance(argument, ast.Dict):
            for key, value in zip(argument.keys, argument.values, strict=True):
                yield key or ast.Constant(None), value
        elif (
            isinstance(argument, ast.Call)
            and _callee_name(argument) in _MAPPING_FILLERS
        ):
            yield from _update_entries(call=argument, nested=True)
        elif nested:
            # Unknown inner keys can collide, even when the default is empty.
            yield ast.Constant(None), argument


def _local_bindings(nodes: tuple[ast.AST, ...]) -> Iterator[tuple[ast.expr, ast.expr]]:
    for node in nodes:
        if (
            isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr)
            and node.value is not None
        ):
            for target in _binding_targets(node):
                yield target, node.value
        elif isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
            yield node.target, node.iter


def _names_in(target: ast.expr) -> frozenset[str]:
    return frozenset(node.id for node in ast.walk(target) if isinstance(node, ast.Name))


def _reads(
    *, node: ast.expr, names: frozenset[str], local: frozenset[ast.expr] = frozenset()
) -> bool:
    return any(
        (isinstance(child, ast.Name) and child.id in names)
        or (isinstance(child, ast.Attribute) and ast.unparse(child) in names)
        for child in ast.walk(node)
        if child not in local
    )


def _dependent_names(
    *,
    names: frozenset[str],
    bindings: tuple[tuple[ast.expr, ast.expr], ...],
    local: frozenset[ast.expr] = frozenset(),
) -> frozenset[str]:
    """Follow local value dependencies, including chains and repeated bindings."""
    while True:
        added = frozenset(
            name
            for target, value in bindings
            if _reads(node=value, names=names, local=local)
            for name in _stored_names(target)
        )
        if added <= names:
            return names
        names |= added


def _stored_names(target: ast.expr) -> Iterator[str]:
    if isinstance(target, ast.Name | ast.Attribute):
        yield ast.unparse(target)
    elif isinstance(target, ast.Tuple | ast.List):
        for item in target.elts:
            yield from _stored_names(item)


def _own_nodes(statements: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """Yield the nodes of `statements`, not those of a nested function."""
    for statement in statements:
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        yield statement
        if isinstance(
            statement, ast.DictComp | ast.ListComp | ast.SetComp | ast.GeneratorExp
        ):
            # Comprehension targets and filters bind before the result expression.
            yield from _own_nodes(statement.generators)
            if isinstance(statement, ast.DictComp):
                yield from _own_nodes((statement.key,))
                if statement.value is not None:
                    yield from _own_nodes((statement.value,))
            else:
                yield from _own_nodes((statement.elt,))
        else:
            yield from _own_nodes(ast.iter_child_nodes(statement))


def _subscripts(targets: Iterable[ast.expr]) -> Iterator[ast.Subscript]:
    for target in targets:
        if isinstance(target, ast.Subscript):
            yield target
        elif isinstance(target, ast.Tuple | ast.List):
            yield from _subscripts(target.elts)


def _is_setdefault(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Attribute) and call.func.attr == "setdefault"


def _comprehension_write_is_safe(
    *, key: ast.expr, value: ast.expr, target: ast.expr, comprehension: ast.AST
) -> bool:
    """A later generator can carry the set element into the stored value."""
    names = _names_in(target)
    bindings = tuple(_local_bindings(tuple(_own_nodes((comprehension,)))))
    return _is_injective(
        key=key, target=target, names=names, aliases=frozendict()
    ) or not _reads(node=value, names=_dependent_names(names=names, bindings=bindings))


def _is_injective(
    *,
    key: ast.expr,
    target: ast.expr,
    names: frozenset[str],
    aliases: frozendict[str, ast.expr],
) -> bool:
    """Whether distinct values of the loop target give distinct keys."""
    if ast.unparse(key) == ast.unparse(target):
        return True
    if isinstance(key, ast.Name) and key.id in aliases and key.id not in names:
        return _is_injective(
            key=aliases[key.id],
            target=target,
            names=names,
            aliases=frozendict(
                {name: expr for name, expr in aliases.items() if name != key.id}
            ),
        )
    if isinstance(key, ast.Tuple):
        held = {
            element.id
            for element in key.elts
            if isinstance(element, ast.Name) and element.id in names
        }
        return held == names or any(
            _is_injective(key=element, target=target, names=names, aliases=aliases)
            for element in key.elts
        )
    if isinstance(key, ast.JoinedStr):
        fields = [part for part in key.values if isinstance(part, ast.FormattedValue)]
        return (
            len(fields) == 1
            and fields[0].format_spec is None
            and fields[0].conversion in {-1, ord("s")}
            and _is_injective(
                key=fields[0].value, target=target, names=names, aliases=aliases
            )
        )
    if isinstance(key, ast.BinOp) and isinstance(key.op, ast.Add):
        for constant, other in ((key.left, key.right), (key.right, key.left)):
            if isinstance(constant, ast.Constant) and isinstance(constant.value, str):
                return _is_injective(
                    key=other, target=target, names=names, aliases=aliases
                )
    return False


def _set_declarations(*, sources: tuple[SourceText, ...]) -> _SetDeclarations:
    """Return the attribute and function names every declaration types as a set.

    A class field and a property are attributes; a name some class declares as
    a set and another as something else is left out, as it cannot be told
    apart where it is read.
    """
    attributes: dict[str, set[bool]] = {}
    functions: dict[str, set[bool]] = {}
    for source in sources:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                functions.setdefault(node.name, set()).add(_is_set_type(node.returns))
            if not isinstance(node, ast.ClassDef):
                continue
            for member in node.body:
                if isinstance(member, ast.AnnAssign) and isinstance(
                    member.target, ast.Name
                ):
                    attributes.setdefault(member.target.id, set()).add(
                        _is_set_type(member.annotation)
                    )
                elif isinstance(member, ast.FunctionDef) and any(
                    _decorator_name(decorator) in _PROPERTIES
                    for decorator in member.decorator_list
                ):
                    attributes.setdefault(member.name, set()).add(
                        _is_set_type(member.returns)
                    )
    return _SetDeclarations(
        attributes=frozenset(
            name for name, kinds in attributes.items() if kinds == {True}
        ),
        functions=frozenset(
            name
            for name, kinds in functions.items()
            if kinds == {True} and name not in attributes
        ),
    )


def _decorator_name(decorator: ast.expr) -> str | None:
    if isinstance(decorator, ast.Call):
        decorator = decorator.func
    if isinstance(decorator, ast.Name):
        return decorator.id
    if isinstance(decorator, ast.Attribute):
        return decorator.attr
    return None


def _known_sets(
    *,
    tree: ast.Module,
    parents: dict[ast.AST, ast.AST],
    declarations: _SetDeclarations,
) -> _Sets:
    """Find, per scope, the spellings that are sets.

    A spelling is a set where it is annotated as one or assigned a set, and
    every value assigned to it in that scope is a set; a name rebound to
    `sorted(name)` is none. An assigned value may name the spelling itself
    (`found = found | more`), so the search repeats until nothing is added.
    """
    declared: dict[ast.AST, set[str]] = {}
    values: dict[ast.AST, dict[str, list[ast.expr | None]]] = {}
    for scope, spelling, is_declared, value in _bindings(tree=tree, parents=parents):
        if is_declared:
            declared.setdefault(scope, set()).add(spelling)
        else:
            values.setdefault(scope, {}).setdefault(spelling, []).append(value)
    bound = frozendict(
        {
            scope: frozenset(declared.get(scope, set()) | set(values.get(scope, {})))
            for scope in (*declared, *values)
        }
    )
    known = {
        scope: frozenset(
            name for name in names if name not in values.get(scope, frozendict())
        )
        for scope, names in declared.items()
    }
    while True:
        sets = _Sets(
            parents=parents,
            known=frozendict(known),
            bound=bound,
            declarations=declarations,
        )
        added = {
            (scope, spelling)
            for scope, assigned in values.items()
            for spelling, assigned_values in assigned.items()
            if spelling not in known.get(scope, frozenset())
            and _assigned_only_sets(
                scope=scope,
                spelling=spelling,
                values=assigned_values,
                declared=spelling in declared.get(scope, set()),
                sets=sets,
            )
        }
        if not added:
            return sets
        for scope, spelling in added:
            known[scope] = known.get(scope, frozenset()) | {spelling}


def _bindings(
    *, tree: ast.Module, parents: dict[ast.AST, ast.AST]
) -> list[tuple[ast.AST, str, bool, ast.expr | None]]:
    """List every binding as scope, spelling, declared-a-set and assigned value.

    The value is None where the binding does not assign one expression to the
    whole spelling (a parameter, a loop or `with` target, an unpacking).
    """
    bindings: list[tuple[ast.AST, str, bool, ast.expr | None]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            scope = _scope(node=node, parents=parents)
            bindings.append((scope, node.arg, _is_set_type(node.annotation), None))
            continue
        annotated = isinstance(node, ast.AnnAssign) and _is_set_type(node.annotation)
        for target in _binding_targets(node):
            for name in ast.walk(target):
                spelled = (
                    _bound_spelling(target=name, parents=parents)
                    if isinstance(name, ast.Name | ast.Attribute)
                    else None
                )
                if spelled is None:
                    continue
                whole = name is target and isinstance(node, ast.Assign | ast.AnnAssign)
                bindings.append(
                    (*spelled, whole and annotated, node.value if whole else None)
                )
    return bindings


def _binding_targets(node: ast.AST) -> list[ast.expr]:
    if isinstance(node, ast.Assign):
        return node.targets
    if isinstance(node, ast.AnnAssign | ast.NamedExpr | ast.For | ast.AsyncFor):
        return [node.target]
    if isinstance(node, ast.withitem) and node.optional_vars is not None:
        return [node.optional_vars]
    return []


def _bound_spelling(
    *, target: ast.Name | ast.Attribute, parents: dict[ast.AST, ast.AST]
) -> tuple[ast.AST, str] | None:
    """Return the scope and spelling a binding target names.

    A class body binds `self.<field>`, and so does `self.<name> = ...` in a
    method: both belong to the class, where every method sees them.
    """
    scope = _scope(node=target, parents=parents)
    if isinstance(target, ast.Name):
        if not isinstance(target.ctx, ast.Store):
            return None
        if isinstance(scope, ast.ClassDef):
            return (scope, f"self.{target.id}")
        return (scope, target.id)
    if not (isinstance(target.value, ast.Name) and target.value.id == "self"):
        return None
    while scope is not None and not isinstance(scope, ast.ClassDef):
        scope = parents.get(scope)
    return None if scope is None else (scope, ast.unparse(target))


def _assigned_only_sets(
    *,
    scope: ast.AST,
    spelling: str,
    values: list[ast.expr | None],
    declared: bool,
    sets: _Sets,
) -> bool:
    """Every assigned value is a set once the spelling itself is taken as one,
    and it is declared a set or one value is a set without that assumption.
    """
    if any(value is None for value in values):
        return False
    assumed = replace(
        sets,
        known=sets.known | {scope: sets.known.get(scope, frozenset()) | {spelling}},
    )
    return all(
        value is not None and _is_set(node=value, sets=assumed) for value in values
    ) and (
        declared
        or any(value is not None and _is_set(node=value, sets=sets) for value in values)
    )


def _is_set(*, node: ast.AST, sets: _Sets) -> bool:
    if isinstance(node, ast.Set | ast.SetComp):
        return True
    if isinstance(node, ast.BinOp):
        return isinstance(node.op, _SET_OPERATORS) and any(
            _is_set(node=side, sets=sets) or _is_set_view(side)
            for side in (node.left, node.right)
        )
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr in _SET_METHODS:
            return _is_set(node=node.func.value, sets=sets)
        return (
            isinstance(node.func, ast.Name) and node.func.id in _SET_BUILDERS
        ) or _callee_name(node) in sets.declarations.functions
    return isinstance(node, ast.Name | ast.Attribute) and _is_known_set(
        node=node, sets=sets
    )


def _is_known_set(*, node: ast.Name | ast.Attribute, sets: _Sets) -> bool:
    """The innermost scope binding the spelling makes it a set, or no scope
    binds it and it reads an attribute declared as a set.
    """
    spelling = ast.unparse(node)
    scope: ast.AST | None = _scope(node=node, parents=sets.parents)
    while scope is not None:
        if spelling in sets.known.get(scope, frozenset()):
            return True
        if spelling in sets.bound.get(scope, frozenset()):
            return False
        scope = sets.parents.get(scope)
        while scope is not None and not isinstance(scope, _SCOPES):
            scope = sets.parents.get(scope)
    return isinstance(node, ast.Attribute) and node.attr in sets.declarations.attributes


def _is_set_view(node: ast.AST) -> bool:
    return (
        _is_view(node)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _SET_VIEWS
    )


def _is_set_type(annotation: ast.expr | None) -> bool:
    return _is_type(annotation=annotation, names=_SET_TYPES)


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
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            for target in _mapping_targets(node):
                scope, spelling = _bound_spelling(target=target, parents=parents) or (
                    _scope(node=node, parents=parents),
                    ast.unparse(target),
                )
                found.setdefault(scope, set()).add(spelling)
    for scope, spellings in viewed.items():
        found.setdefault(scope, set()).update(spellings - narrowed.get(scope, set()))
    return frozendict({scope: frozenset(names) for scope, names in found.items()})


def _mapping_targets(
    node: ast.Assign | ast.AnnAssign,
) -> Iterator[ast.Name | ast.Attribute]:
    """An annotation and a stored mapping or view each supply evidence."""
    declared = isinstance(node, ast.AnnAssign) and _is_mapping_type(node.annotation)
    stored = node.value is not None and (
        _is_mapping_value(node.value) or _is_view(node.value)
    )
    if declared or stored:
        for target in _binding_targets(node):
            if isinstance(target, ast.Name | ast.Attribute):
                yield target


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
    return _is_type(annotation=annotation, names=_MAPPING_TYPES)


def _is_type(*, annotation: ast.expr | None, names: frozenset[str]) -> bool:
    """The annotation names one of `names`, possibly subscripted or `| None`."""
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        sides = (annotation.left, annotation.right)
        return any(_is_type(annotation=side, names=names) for side in sides) and all(
            _is_type(annotation=side, names=names)
            or (isinstance(side, ast.Constant) and side.value is None)
            for side in sides
        )
    if isinstance(annotation, ast.Subscript):
        annotation = annotation.value
    if isinstance(annotation, ast.Name):
        return annotation.id in names
    if isinstance(annotation, ast.Attribute):
        return annotation.attr in names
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
    _loop_files = _EVERY_FILE
    _pick_files = _EVERY_FILE
    _set_files = _EVERY_FILE
    _declaring: list[Path] = []
    while _arguments and _arguments[0].startswith("--"):
        _option = _arguments.pop(0)
        if _option.startswith(_ITERATION_FILES_OPTION):
            _iteration_files = re.compile(_option.removeprefix(_ITERATION_FILES_OPTION))
        elif _option.startswith(_LOOP_FILES_OPTION):
            _loop_files = re.compile(_option.removeprefix(_LOOP_FILES_OPTION))
        elif _option.startswith(_PICK_FILES_OPTION):
            _pick_files = re.compile(_option.removeprefix(_PICK_FILES_OPTION))
        elif _option.startswith(_SET_FILES_OPTION):
            _set_files = re.compile(_option.removeprefix(_SET_FILES_OPTION))
        elif _option.startswith(_SET_DECLARATIONS_OPTION):
            _declaring.append(Path(_option.removeprefix(_SET_DECLARATIONS_OPTION)))
        else:
            sys.stderr.write(f"{_option}: unknown option\n")
            raise SystemExit(2)
    raise SystemExit(
        main(
            paths=[Path(argument) for argument in _arguments],
            iteration_files=_iteration_files,
            loop_files=_loop_files,
            pick_files=_pick_files,
            set_files=_set_files,
            set_declarations=_declaring,
        )
    )
