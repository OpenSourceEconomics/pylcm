"""Annotate every argument that reads a state or action with its role alias.

pylcm refuses a model whose functions read one of a regime's states or actions
through an argument not annotated `ContinuousState`, `DiscreteState`,
`ContinuousAction` or `DiscreteAction` (matching role and grid kind). This script
rewrites those annotations in a project's sources.

It learns roles in two ways:

- Built models: it runs the project's tests with every model build intercepted.
  The first model a test builds reports its violations, which name the function
  and argument exactly, and ends the test; a test that builds no model within a
  few seconds is cut off.
- Declarations: for code that no test builds (documentation, notebooks), it reads
  the `states=` and `actions=` of each `Regime(...)` or `Model(...)` call and
  checks the functions named in the same call.

A shared function whose argument is a state of one kind in one regime and of
another kind (or an action) in another cannot satisfy the rule; such arguments
are listed and left alone.

Usage, from the project root, in the project's environment:

    pixi run python <pylcm>/tools/rewrite_role_annotations.py \\
        --root . --tests tests --records role-records --paths src tests docs

Add `--dry-run` to list the edits without writing them. Run the project's
formatter and linter afterwards (`ruff check --fix` removes imports that no
longer serve).
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import textwrap
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

type Alias = str
# File, first line of the function (decorators included), argument, alias.
type Edit = tuple[str, int, str, Alias]

# Annotations a reader or producer of a role-annotated name may carry before the
# rewrite; any other annotation is left for its author.
_PLAIN_ANNOTATIONS = frozenset(
    {"FloatND", "IntND", "float", "int", "ScalarFloat", "ScalarInt"}
)
ROLE_ALIASES = frozenset(
    {"ContinuousState", "DiscreteState", "ContinuousAction", "DiscreteAction"}
)
_DISCRETE_GRIDS = frozenset({"DiscreteGrid"})
_CONTINUOUS_GRIDS = frozenset(
    {
        "LinSpacedGrid",
        "LogSpacedGrid",
        "IrregSpacedGrid",
        "PiecewiseLinSpacedGrid",
        "PiecewiseLogSpacedGrid",
        "ConditionalAction",
        "AgeSpecializedGrid",
        "PeriodSpecializedGrid",
        "UniformIIDProcess",
        "NormalIIDProcess",
        "LogNormalIIDProcess",
        "NormalMixtureIIDProcess",
        "TauchenAR1Process",
        "RouwenhorstAR1Process",
        "TauchenNormalMixtureAR1Process",
        "JointNormalIIDProcess",
    }
)
_RECORD_DIR = "LCM_ROLE_ANNOTATION_RECORDS"
_SECONDS_PER_TEST = 5
_THOROUGH = "LCM_ROLE_ANNOTATION_THOROUGH"
_SECONDS = "LCM_ROLE_ANNOTATION_SECONDS"


# Built models -----------------------------------------------------------------


class _StopBuild(Exception):  # noqa: N818 - a control-flow signal, not an error
    """Stop a test once its model has been checked."""


def pytest_configure(config: object) -> None:  # noqa: ARG001 - pytest hook signature
    """Intercept every model build of the test session (pytest plugin hook)."""
    import inspect  # noqa: PLC0415 - only the plugin needs it

    import lcm.model  # noqa: PLC0415 - only the plugin imports pylcm
    from lcm._role_annotations import role_annotation_violations  # noqa: PLC0415

    out = Path(os.environ[_RECORD_DIR]) / f"{os.getpid()}.jsonl"

    def record(*, roles, regime_names, regimes, laws, coordinates) -> None:  # noqa: ANN001
        violations = role_annotation_violations(
            roles=roles,
            regime_names=regime_names,
            regimes=regimes,
            laws=laws,
            coordinates=coordinates,
        )
        with out.open("a") as handle:
            for violation in violations:
                function = _innermost(violation.function)
                code = getattr(function, "__code__", None)
                if code is None:
                    continue
                handle.write(
                    json.dumps(
                        {
                            "file": inspect.getsourcefile(function) or code.co_filename,
                            "line": code.co_firstlineno,
                            "argument": violation.argument,
                            "expected": violation.expected,
                            "regime": violation.regime_name,
                            "function": violation.function_name,
                            "test": os.environ.get("PYTEST_CURRENT_TEST", ""),
                        }
                    )
                    + "\n"
                )
        # A test has served its purpose once its first model is checked, unless
        # the later models of a test are to be checked too.
        if violations or not os.environ.get(_THOROUGH):
            raise _StopBuild

    lcm.model.fail_if_role_annotations_are_missing = record


def pytest_runtest_call(item: object) -> Iterator[None]:  # noqa: ARG001
    """Stop a test that builds no model within a few seconds (pytest plugin hook)."""
    import signal  # noqa: PLC0415 - only the plugin needs it

    def stop(*args: object) -> None:  # noqa: ARG001
        raise _StopBuild

    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(int(os.environ.get(_SECONDS, _SECONDS_PER_TEST)))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


pytest_runtest_call.hookwrapper = True  # ty: ignore[unresolved-attribute]


def _innermost(function: object) -> object:
    """Return the function the user wrote behind wrappers.

    `__wrapped__` is followed first: a decorator such as a beartype claw
    returns a function of its own, with a `__code__` whose source is not the
    user's file.
    """
    seen = 0
    while callable(getattr(function, "__wrapped__", None)) and seen < 10:  # noqa: PLR2004
        function, seen = function.__wrapped__, seen + 1
    if not callable(function) or hasattr(function, "__code__"):
        return function
    call = type(function).__call__
    if getattr(call, "__code__", None) is not None and not hasattr(
        function, "__wrapped__"
    ):
        return call
    seen = 0
    while getattr(function, "__code__", None) is None and seen < 10:  # noqa: PLR2004
        inner = next(
            (
                getattr(function, name)
                for name in ("__wrapped__", "func", "function", "__func__")
                if callable(getattr(function, name, None))
            ),
            None,
        )
        if inner is None:
            return function
        function, seen = inner, seen + 1
    return function


def built_edits(
    *,
    root: Path,
    tests: list[str],
    workers: int,
    records: Path,
    thorough: bool,
    seconds: int,
) -> list[Edit]:
    """Run the tests with model builds intercepted; return the reported edits.

    Each test worker appends what it finds to a file in `records` as it goes,
    so the records of an interrupted run still count; without `tests` the
    edits come from the records alone.
    """
    records.mkdir(parents=True, exist_ok=True)
    if tests:
        env = {
            **os.environ,
            **({_THOROUGH: "1"} if thorough else {}),
            _SECONDS: str(seconds),
            _RECORD_DIR: str(records),
            "PYTHONPATH": os.pathsep.join(
                (str(Path(__file__).parent), os.environ.get("PYTHONPATH", ""))
            ),
        }
        command = [
            sys.executable,
            "-m",
            "pytest",
            *tests,
            "-p",
            Path(__file__).stem,
            "-p",
            "no:cacheprovider",
            "--continue-on-collection-errors",
            "-q",
            "--no-header",
            "--tb=no",
            "-rN",
            *(["-n", str(workers)] if workers > 1 else []),
        ]
        subprocess.run(command, cwd=root, env=env, check=False)
    rows = [
        json.loads(line)
        for path in sorted(records.glob("*.jsonl"))
        for line in path.read_text().splitlines()
    ]
    return [
        (row["file"], row["line"], row["argument"], row["expected"]) for row in rows
    ]


def kept_records(*, records: list[Edit], root: Path) -> tuple[list[Edit], Counter[str]]:
    """Return the records whose function lies in a `.py` file under `root`.

    Every other record is counted by why it is dropped, so that a run which
    reports violations and rewrites nothing says why.
    """
    kept: list[Edit] = []
    dropped: Counter[str] = Counter()
    for record in records:
        file = record[0]
        if file.startswith("<") or not Path(file).exists():
            dropped["no source file"] += 1
        elif not file.endswith(".py"):
            dropped["not a .py file"] += 1
        elif not Path(file).resolve().is_relative_to(root):
            dropped["source file outside the root"] += 1
        else:
            kept.append(record)
    return kept, dropped


# Declarations -----------------------------------------------------------------


@dataclass(frozen=True)
class _Chunk:
    """A piece of Python source: a file, a notebook cell or a Markdown fence."""

    key: tuple[str, int]
    text: str


def _chunks(path: Path) -> list[_Chunk]:
    if path.suffix == ".py":
        return [_Chunk((str(path), 0), path.read_text())]
    if path.suffix == ".ipynb":
        cells = json.loads(path.read_text())["cells"]
        return [
            _Chunk((str(path), index), "".join(cell["source"]))
            for index, cell in enumerate(cells)
            if cell["cell_type"] == "code"
        ]
    if path.suffix == ".md":
        return [
            _Chunk((str(path), match.start(1)), match.group(1))
            for match in re.finditer(
                r"^```(?:python|py)[^\n]*\n(.*?)^```",
                path.read_text(),
                re.MULTILINE | re.DOTALL,
            )
        ]
    return []


def _parse(chunk: _Chunk) -> ast.Module | None:
    try:
        return ast.parse(chunk.text)
    except SyntaxError:
        return None


def _callee(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def _kind(*, node: ast.expr, grids: dict[str, str]) -> str | None:
    """Return 'discrete', 'continuous' or None for a grid expression."""
    if isinstance(node, ast.Name):
        return grids.get(node.id)
    if isinstance(node, ast.Call):
        name = _callee(node)
        if name in _DISCRETE_GRIDS:
            return "discrete"
        if name in _CONTINUOUS_GRIDS:
            return "continuous"
        if name == "Phased":
            simulate = next(
                (k.value for k in node.keywords if k.arg == "simulate"), None
            )
            return None if simulate is None else _kind(node=simulate, grids=grids)
    return None


def _dict_items(*, call: ast.Call, keyword: str) -> list[tuple[str, ast.expr]]:
    value = next((k.value for k in call.keywords if k.arg == keyword), None)
    if not isinstance(value, ast.Dict):
        return []
    return [
        (key.value, item)
        for key, item in zip(value.keys, value.values, strict=True)
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    ]


def declared_edits(paths: list[Path]) -> tuple[list[Edit], list[str]]:
    """Return the edits the declarations of each file call for, and conflicts."""
    edits: list[Edit] = []
    conflicts: list[str] = []
    for path in paths:
        chunks = [(chunk, tree) for chunk in _chunks(path) if (tree := _parse(chunk))]
        defs: dict[str, list[tuple[_Chunk, ast.FunctionDef]]] = defaultdict(list)
        grids: dict[str, str] = {}
        for chunk, tree in chunks:
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    defs[node.name].append((chunk, node))
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and (kind := _kind(node=node.value, grids=grids))
                ):
                    grids[node.targets[0].id] = kind
        expected: dict[tuple[tuple[str, int], int, str], set[Alias]] = defaultdict(set)
        calls = [
            node
            for _, tree in chunks
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and (_callee(node).endswith("Regime") or _callee(node) == "Model")
        ]
        # A model-level name declared with different roles by two models of one
        # file cannot be attributed to a regime here; the built models decide it.
        declared_by_models: dict[str, set[Alias]] = defaultdict(set)
        for call in calls:
            if _callee(call) == "Model":
                for name, alias in _roles(call=call, grids=grids).items():
                    declared_by_models[name].add(alias)
        model_roles = {
            name: next(iter(aliases))
            for name, aliases in declared_by_models.items()
            if len(aliases) == 1
        }
        for call in calls:
            roles = {**model_roles, **_roles(call=call, grids=grids)}
            for reader in _readers(call=call, defs=defs):
                chunk, node = reader
                arguments = [
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                ]
                for argument in arguments:
                    if argument.arg in roles:
                        expected[(chunk.key, _first_line(node), argument.arg)].add(
                            roles[argument.arg]
                        )
        for (key, line, argument), aliases in expected.items():
            if len(aliases) > 1:
                conflicts.append(f"{key[0]}:{line} {argument}: {sorted(aliases)}")
                continue
            edits.append((f"{key[0]}#{key[1]}", line, argument, aliases.pop()))
    return edits, conflicts


def _embedded(tree: ast.Module) -> list[ast.Module]:
    """Return the modules written inside string literals (subprocess scripts).

    An f-string counts with each placeholder read as `0`.
    """
    texts = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ] + [
        "".join(
            part.value if isinstance(part, ast.Constant) else "0"
            for part in node.values
        )
        for node in ast.walk(tree)
        if isinstance(node, ast.JoinedStr)
    ]
    modules = []
    for text in texts:
        if "def " not in text:
            continue
        try:
            module = ast.parse(textwrap.dedent(text))
        except SyntaxError:
            continue
        modules += [module, *_embedded(module)]
    return modules


def _built_kind(
    *, node: ast.expr, grids: dict[str, str], builders: dict[str, str]
) -> str | None:
    if isinstance(node, ast.Call) and _callee(node) in builders:
        return builders[_callee(node)]
    return _kind(node=node, grids=grids)


def report(paths: list[Path]) -> list[str]:
    """List arguments whose names a file declares as states or actions, unaliased.

    Each file is read with its notebook cells, Markdown fences and the scripts
    written in its string literals. An argument named like a state or action
    that some `Regime(...)` or `Model(...)` of the file declares is reported
    when its annotation is not a role alias ("missing"), or is a role alias
    that no declaration of the file gives the name ("wrong").
    """
    findings: list[str] = []
    for path in paths:
        trees = [tree for chunk in _chunks(path) if (tree := _parse(chunk))]
        trees += [module for tree in trees for module in _embedded(tree)]
        # A local function annotated to return a grid builds one of its kind.
        builders = {
            node.name: kind
            for tree in trees
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.returns is not None
            and (kind := _kind(node=ast.Call(func=node.returns), grids={}))
        }

        grids: dict[str, str] = {}
        # Dicts bound to a name, for `states=<name>`.
        bound: dict[str, list[ast.Dict]] = defaultdict(list)
        for tree in trees:
            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                ):
                    continue
                if kind := _built_kind(node=node.value, grids=grids, builders=builders):
                    grids[node.targets[0].id] = kind
                bound[node.targets[0].id] += [
                    d for d in ast.walk(node.value) if isinstance(d, ast.Dict)
                ]
        allowed: dict[str, set[Alias]] = defaultdict(set)
        for tree in trees:
            for call in ast.walk(tree):
                if not isinstance(call, ast.Call) or not (
                    _callee(call).endswith("Regime") or _callee(call) == "Model"
                ):
                    continue
                for keyword, role in (("states", "State"), ("actions", "Action")):
                    value = next(
                        (k.value for k in call.keywords if k.arg == keyword), None
                    )
                    dicts = (
                        bound.get(value.id, [])
                        if isinstance(value, ast.Name)
                        else [value]
                        if isinstance(value, ast.Dict)
                        else []
                    )
                    items = [
                        (key.value, item)
                        for d in dicts
                        for key, item in zip(d.keys, d.values, strict=True)
                        if isinstance(key, ast.Constant) and isinstance(key.value, str)
                    ]
                    for name, value in items:
                        kind = _built_kind(node=value, grids=grids, builders=builders)
                        kinds = [kind] if kind else ["continuous", "discrete"]
                        allowed[name] |= {f"{k.capitalize()}{role}" for k in kinds}
        for tree in trees:
            for node in ast.walk(tree):
                if not isinstance(
                    node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
                ):
                    continue
                for argument in _arguments(node):
                    if argument.arg not in allowed:
                        continue
                    spelled = (
                        ""
                        if argument.annotation is None
                        else ast.unparse(argument.annotation).rpartition(".")[2]
                    )
                    if spelled in allowed[argument.arg]:
                        continue
                    verdict = "wrong" if spelled in ROLE_ALIASES else "missing"
                    function = getattr(node, "name", "<lambda>")
                    findings.append(
                        f"{path}: {verdict} {function}({argument.arg}: "
                        f"{spelled or '<none>'}) expected one of "
                        f"{sorted(allowed[argument.arg])}"
                    )
    return findings


def _roles(*, call: ast.Call, grids: dict[str, str]) -> dict[str, Alias]:
    roles = {}
    for keyword, role in (("states", "State"), ("actions", "Action")):
        for name, value in _dict_items(call=call, keyword=keyword):
            kind = _kind(node=value, grids=grids)
            if kind is not None:
                roles[name] = f"{kind.capitalize()}{role}"
    return roles


def _readers(
    *, call: ast.Call, defs: dict[str, list[tuple[_Chunk, ast.FunctionDef]]]
) -> Iterator[tuple[_Chunk, ast.FunctionDef]]:
    for keyword in ("functions", "constraints", "state_transitions", "states"):
        for _, value in _dict_items(call=call, keyword=keyword):
            for node in ast.walk(value):
                if isinstance(node, ast.Name) and len(defs.get(node.id, ())) == 1:
                    yield defs[node.id][0]


def _first_line(node: ast.FunctionDef) -> int:
    return min([node.lineno, *(d.lineno for d in node.decorator_list)])


# Rewriting --------------------------------------------------------------------


def _rewrite_text(*, text: str, edits: list[tuple[int, str, Alias]]) -> tuple[str, int]:
    """Apply `(first line, argument, alias)` edits to one source text."""
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def position(*, line: int, column: int) -> int:
        return offsets[line - 1] + len(
            lines[line - 1].encode()[:column].decode(errors="ignore")
        )

    wanted = {(line, argument): alias for line, argument, alias in edits}
    replacements: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        first = _first_line(node)
        for argument in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ):
            alias = wanted.get((first, argument.arg))
            if alias is None:
                continue
            annotation = argument.annotation
            if annotation is None:
                end = position(line=argument.end_lineno, column=argument.end_col_offset)
                replacements.append((end, end, f": {alias}"))
            elif ast.unparse(annotation) != alias:
                replacements.append(
                    (
                        position(line=annotation.lineno, column=annotation.col_offset),
                        position(
                            line=annotation.end_lineno, column=annotation.end_col_offset
                        ),
                        alias,
                    )
                )
    for start, end, new in sorted(replacements, reverse=True):
        text = text[:start] + new + text[end:]
    if replacements:
        text = _with_imports(
            text=text, aliases={alias for _, _, alias in edits if alias in ROLE_ALIASES}
        )
    return text, len(replacements)


def _with_imports(*, text: str, aliases: set[Alias]) -> str:
    tree = ast.parse(text)
    imported = {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    missing = sorted(aliases - imported)
    if not missing:
        return text
    lines = text.splitlines(keepends=True)
    existing = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "lcm.typing"
        ),
        None,
    )
    if existing is not None:
        names = sorted({*(a.name for a in existing.names), *missing})
        statement = (
            "from lcm.typing import (\n"
            + "".join(f"    {name},\n" for name in names)
            + ")\n"
        )
        return (
            "".join(lines[: existing.lineno - 1])
            + statement
            + "".join(lines[existing.end_lineno :])
        )
    imports = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)]
    at = imports[-1].end_lineno if imports else _after_docstring(tree)
    statement = f"from lcm.typing import {', '.join(missing)}\n"
    return "".join(lines[:at]) + statement + "".join(lines[at:])


def _after_docstring(tree: ast.Module) -> int:
    first = tree.body[0] if tree.body else None
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return first.end_lineno or 0
    return 0


def harmonize(*, text: str, skip: frozenset[str] = frozenset()) -> tuple[str, int]:
    """Give every reader and producer of a role-annotated name the same alias.

    The function graph requires one annotation per name. A name that is a state
    or action in one regime may be a derived value in another, where a shared
    reader keeps the role alias; there its producer has to return that alias
    and its other readers have to read it. Within one source text, a name read
    with exactly one role alias has its `FloatND` and `IntND` readers and the
    return of its producers (a function of that name, or one declared under
    that key in `functions=`) set to the alias. A name in `skip`, one the built
    models read under different aliases, is left alone.
    """
    tree = ast.parse(text)
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    aliases: dict[str, set[str]] = defaultdict(set)
    for node in functions:
        for argument in _arguments(node):
            if argument.annotation is not None:
                spelled = ast.unparse(argument.annotation)
                if spelled in ROLE_ALIASES:
                    aliases[argument.arg].add(spelled)
    single = {
        name: found.pop()
        for name, found in aliases.items()
        if len(found) == 1 and name not in skip
    }
    producers = {node.name: node.name for node in functions if node.name in single}
    declared = (
        keyword.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "functions" and isinstance(keyword.value, ast.Dict)
    )
    for node in declared:
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(key, ast.Constant)
                    and key.value in single
                    and isinstance(value, ast.Name)
                ):
                    producers[value.id] = key.value
    # A carried state's solve side, `Phased(solve=<imputation>, ...)` under
    # `states=`, produces the state's value where the state has no grid.
    carried = (
        (key.value, value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "states" and isinstance(keyword.value, ast.Dict)
        for key, value in zip(keyword.value.keys, keyword.value.values, strict=True)
        if isinstance(key, ast.Constant) and key.value in single
    )
    for state, value in carried:
        if isinstance(value, ast.Call) and _callee(node=value) == "Phased":
            solve = next((k.value for k in value.keywords if k.arg == "solve"), None)
            if isinstance(solve, ast.Name):
                producers[solve.id] = state
    # A reader typed `float` or `int` may be called with a plain number, so only
    # array-typed readers take the alias; a producer of the name returns it.
    targets: list[tuple[ast.expr, str]] = [
        (argument.annotation, single[argument.arg])
        for node in functions
        for argument in _arguments(node)
        if argument.arg in single
        and argument.annotation is not None
        and ast.unparse(argument.annotation) in {"FloatND", "IntND"}
    ]
    targets += [
        (node.returns, single[producers[node.name]])
        for node in functions
        if node.name in producers and node.returns is not None
    ]
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def position(*, line: int, column: int) -> int:
        return offsets[line - 1] + len(
            lines[line - 1].encode()[:column].decode(errors="ignore")
        )

    replacements = sorted(
        (
            (
                position(line=annotation.lineno, column=annotation.col_offset),
                position(line=annotation.end_lineno, column=annotation.end_col_offset),
                alias,
            )
            for annotation, alias in targets
            if ast.unparse(annotation) in _PLAIN_ANNOTATIONS
        ),
        reverse=True,
    )
    for start, end, alias in replacements:
        text = text[:start] + alias + text[end:]
    return text, len(replacements)


def _arguments(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
) -> list[ast.arg]:
    return [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]


def apply(*, edits: list[Edit], dry_run: bool) -> Counter[str]:
    """Write the edits; return the count of rewritten arguments per file."""
    by_unit: dict[tuple[str, int], set[tuple[int, str, Alias]]] = defaultdict(set)
    for unit, line, argument, alias in edits:
        file, _, part = unit.partition("#")
        by_unit[(file, int(part or 0))].add((line, argument, alias))
    counts: Counter[str] = Counter()
    notebooks: dict[str, dict] = {}
    markdown: dict[str, str] = {}
    # Later fences first, so an edit never shifts the offset of one still to come.
    for (file, part), unit_edits in sorted(
        by_unit.items(), key=lambda item: (item[0][0], -item[0][1])
    ):
        path = Path(file)
        if path.suffix == ".py":
            text, n = _rewrite_text(text=path.read_text(), edits=sorted(unit_edits))
            if n and not dry_run:
                path.write_text(text)
        elif path.suffix == ".ipynb":
            notebook = notebooks.setdefault(file, json.loads(path.read_text()))
            cell = notebook["cells"][part]
            text, n = _rewrite_text(
                text="".join(cell["source"]), edits=sorted(unit_edits)
            )
            cell["source"] = text.splitlines(keepends=True)
        else:
            content = markdown.setdefault(file, path.read_text())
            end = content.index("```", part)
            text, n = _rewrite_text(text=content[part:end], edits=sorted(unit_edits))
            markdown[file] = content[:part] + text + content[end:]
        counts[file] += n
    if not dry_run:
        for file, notebook in notebooks.items():
            Path(file).write_text(
                json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
            )
        for file, content in markdown.items():
            Path(file).write_text(content)
    return counts


def main() -> None:
    """Parse the command line, collect the edits and apply them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path())
    parser.add_argument(
        "--tests", nargs="*", default=[], help="pytest targets whose models to build"
    )
    parser.add_argument(
        "--paths", nargs="*", default=[], help="files or directories to read"
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="files never to rewrite, such as tests of the refusal itself",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--thorough",
        action="store_true",
        help="go on past a model that passes, to reach a test's later models",
    )
    parser.add_argument(
        "--seconds",
        type=int,
        default=_SECONDS_PER_TEST,
        help="seconds after which a test is cut off",
    )
    parser.add_argument(
        "--records",
        type=Path,
        default=None,
        help="directory for what the built models report; required with --tests",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--report",
        action="store_true",
        help="only list unaliased or wrongly aliased arguments; rewrite nothing",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    files = sorted(
        {
            file
            for entry in args.paths
            for file in (
                [root / entry]
                if (root / entry).is_file()
                else (root / entry).rglob("*")
            )
            if file.suffix in {".py", ".ipynb", ".md"}
            and "_build" not in file.parts
            and ".pixi" not in file.parts
        }
    )
    if args.report:
        findings = report(files)
        print("\n".join(findings))
        sys.exit(1 if findings else 0)
    built = (
        built_edits(
            root=root,
            tests=args.tests,
            workers=args.workers,
            records=args.records,
            thorough=args.thorough,
            seconds=args.seconds,
        )
        if args.records is not None
        else []
    )
    recorded = len(built)
    built, dropped = kept_records(records=built, root=root)
    declared, conflicts = declared_edits(files)
    by_argument: dict[tuple[str, int, str], set[Alias]] = defaultdict(set)
    for file, line, argument, alias in (*built, *declared):
        by_argument[(file.partition("#")[0], line, argument)].add(alias)
    unsatisfiable = {key for key, aliases in by_argument.items() if len(aliases) > 1}
    excluded = {(root / entry).resolve() for entry in args.exclude}
    edits = [
        edit
        for edit in (*built, *declared)
        if (edit[0].partition("#")[0], edit[1], edit[2]) not in unsatisfiable
        and Path(edit[0].partition("#")[0]).resolve() not in excluded
    ]
    counts = apply(edits=edits, dry_run=args.dry_run)
    harmonized: Counter[str] = Counter()
    if not args.dry_run:
        for file in counts:
            path = Path(file)
            if path.suffix == ".py":
                text, harmonized[file] = harmonize(
                    text=path.read_text(),
                    skip=frozenset(
                        argument for unit, _, argument in unsatisfiable if unit == file
                    ),
                )
                path.write_text(text)
    print(f"{sum(harmonized.values()):6d}  readers and producers harmonized")
    per_directory: Counter[str] = Counter()
    for file, n in counts.items():
        relative = Path(file).resolve().relative_to(root)
        per_directory[str(relative.parent)] += n
    for directory, n in sorted(per_directory.items()):
        print(f"{n:6d}  {directory}")
    print(f"{sum(counts.values()):6d}  total arguments rewritten")
    for key in sorted(unsatisfiable):
        print(
            "needs two functions or a hand decision: "
            f"{key[0]}:{key[1]} {key[2]} {sorted(by_argument[key])}"
        )
    for line in conflicts:
        print(f"needs two functions or a hand decision (declarations): {line}")
    print(f"{recorded:6d}  violations recorded by built models")
    for reason, n in sorted(dropped.items()):
        print(f"{n:6d}  records dropped: {reason}")
    if recorded and not sum(counts.values()):
        print("Built models reported violations, and nothing was rewritten.")
        sys.exit(1)


if __name__ == "__main__":
    main()
