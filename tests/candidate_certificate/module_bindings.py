"""Resolve module-level names by every binding form, so no form is skipped.

A certificate tool that reads a table out of a source by matching one statement
shape (a plain `NAME = ...`) reads nothing, or the wrong value, when the same name
is bound another way: annotated, augmented, inside an `if` or `try`, a second
time, by an import, by a `def`, or through `global` in a function. These helpers
find every statement that binds a name at module scope, through the compiler's
own symbol tables, and refuse every shape but the one a tool can read.
"""

import ast
import builtins
import symtable
from collections.abc import Iterator, Mapping

# Names the import system binds in every module's namespace.
_MODULE_ATTRIBUTES = frozenset(
    {
        "__builtins__",
        "__cached__",
        "__doc__",
        "__file__",
        "__loader__",
        "__name__",
        "__package__",
        "__spec__",
    }
)


def _plain_bindings(*, statement: ast.stmt, in_class: bool) -> frozenset[str] | None:
    """Names a simple statement binds in its scope, or None to ask the compiler.

    Only statements with no walrus and no `global` anywhere inside are simple. In
    a class body a method's own body cannot bind a class name, so only its
    decorators and defaults are searched.
    """
    searched: tuple[ast.AST, ...] = (statement,)
    if in_class and isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
        searched = (
            *statement.decorator_list,
            *statement.args.defaults,
            *(default for default in statement.args.kw_defaults if default),
        )
    names: frozenset[str] | None = None
    if not any(
        isinstance(node, ast.NamedExpr | ast.Global)
        for part in searched
        for node in ast.walk(part)
    ):
        match statement:
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                names = frozenset(
                    alias.asname or alias.name.split(".")[0] for alias in aliases
                )
            case (
                ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
                | ast.AnnAssign(target=ast.Name(id=name))
                | ast.AugAssign(target=ast.Name(id=name))
            ):
                names = frozenset({name})
            case ast.Assign(targets=targets) if all(
                isinstance(target, ast.Name) for target in targets
            ):
                names = frozenset(
                    target.id for target in targets if isinstance(target, ast.Name)
                )
            case ast.Expr() | ast.Pass():
                names = frozenset()
    return names


def binding_statements(
    *, tree: ast.Module, in_class: bool = False
) -> dict[str, tuple[ast.stmt, ...]]:
    """Map each name bound at module scope to the top-level statements binding it.

    A statement binds a name when the symbol table of that statement alone marks
    the name assigned, imported or declared global at module scope. This covers
    nested blocks, walrus targets, match captures, `except ... as`, `del`, and a
    `global` declaration in a function or class body. With `in_class`, the
    statements are a class body. Imports, definitions and
    plain assignments with neither a walrus nor a `global` inside are read
    directly, which is what the symbol table would report for them.
    """
    found: dict[str, list[ast.stmt]] = {}
    for statement in tree.body:
        names = _plain_bindings(statement=statement, in_class=in_class)
        if names is None:
            table = symtable.symtable(
                ast.unparse(ast.Module(body=[statement], type_ignores=[])),
                "<binding>",
                "exec",
            )
            names = frozenset(
                symbol.get_name()
                for symbol in table.get_symbols()
                if symbol.is_assigned()
                or symbol.is_imported()
                or symbol.is_declared_global()
            )
        for name in names:
            found.setdefault(name, []).append(statement)
    return {name: tuple(statements) for name, statements in found.items()}


def wildcard_imports(tree: ast.Module) -> tuple[ast.ImportFrom, ...]:
    """Return every `from ... import *`, which can bind any name unseen."""
    return tuple(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and any(alias.name == "*" for alias in node.names)
    )


def binding_form(*, statement: ast.stmt, name: str, with_line: bool = True) -> str:
    """Name the form in which one top-level statement binds `name`.

    Without `with_line` the message does not move when the source above it does.
    """
    match statement:
        case ast.Assign(targets=[ast.Name(id=target)]) if target == name:
            form = "assignment"
        case ast.Assign():
            form = "unpacking or chained assignment"
        case ast.AnnAssign(target=ast.Name(id=target), value=value) if (
            target == name and value is not None
        ):
            form = "annotated assignment"
        case ast.AnnAssign():
            form = "bare or nested annotation"
        case ast.AugAssign():
            form = "augmented assignment"
        case ast.Import() | ast.ImportFrom():
            form = "import"
        case ast.FunctionDef(name=defined) | ast.AsyncFunctionDef(name=defined) if (
            defined == name
        ):
            form = "function definition"
        case ast.ClassDef(name=defined) if defined == name:
            form = "class definition"
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            form = f"global declaration or walrus inside {statement.name}"
        case ast.Delete():
            form = "deletion"
        case ast.TypeAlias():
            form = "type alias"
        case _:
            form = f"conditional or nested binding ({type(statement).__name__})"
    return f"{form} at line {statement.lineno}" if with_line else form


def _walrus_binds(*, node: ast.AST, name: str) -> bool:
    return any(
        isinstance(child, ast.NamedExpr) and child.target.id == name
        for child in ast.walk(node)
    )


def single_assignment(
    *, tree: ast.Module, name: str, path: str, allow_annotation: bool = False
) -> ast.expr:
    """Return the value of the one plain module-level `name = <value>`.

    With `allow_annotation`, the one binding may instead be `name: T = <value>`.

    Raises:
        ValueError: when the name is unbound, bound by any other form, bound more
            than once, or the module has a wildcard import.

    """
    if wildcard_imports(tree):
        raise ValueError(f"{path}: a wildcard import can rebind `{name}`")
    statements = binding_statements(tree=tree).get(name, ())
    if not statements:
        raise ValueError(f"{path}: `{name}` is not bound")
    statement = statements[0]
    accepted = (
        {"assignment", "annotated assignment"} if allow_annotation else {"assignment"}
    )
    if (
        len(statements) != 1
        or not isinstance(statement, ast.Assign | ast.AnnAssign)
        or statement.value is None
        or binding_form(statement=statement, name=name).split(" at ")[0] not in accepted
        or _walrus_binds(node=statement.value, name=name)
    ):
        forms = ", ".join(binding_form(statement=s, name=name) for s in statements)
        raise ValueError(
            f"{path}: `{name}` must be bound once, by a plain module-level "
            f"assignment; found {forms}"
        )
    return statement.value


def _function_tables(table: symtable.SymbolTable) -> Iterator[symtable.SymbolTable]:
    for child in table.get_children():
        if child.get_type() == symtable.SymbolTableType.FUNCTION:
            yield child
        yield from _function_tables(child)


def _is_overload(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef) and any(
        ast.unparse(decorator) in {"overload", "typing.overload"}
        for decorator in statement.decorator_list
    )


_SINGLE_FORMS = frozenset(
    {
        "assignment",
        "annotated assignment",
        "type alias",
        "import",
        "function definition",
        "class definition",
    }
)


def _same_package_imports(*, statements: tuple[ast.stmt, ...], name: str) -> bool:
    """Whether every statement is an `import package[.sub]` binding `name` alike."""
    return all(
        isinstance(statement, ast.Import)
        and all(
            alias.asname is None and alias.name.split(".")[0] == name
            for alias in statement.names
            if (alias.asname or alias.name.split(".")[0]) == name
        )
        for statement in statements
    )


def _binds_once(*, statement: ast.stmt, name: str) -> bool:
    """Whether one accepted statement binds `name` exactly once."""
    if isinstance(statement, ast.Import | ast.ImportFrom):
        spelled = [
            alias.asname or alias.name.split(".")[0] for alias in statement.names
        ]
        return spelled.count(name) == 1
    parts: tuple[ast.AST, ...] = ()
    if isinstance(statement, ast.Assign | ast.AnnAssign | ast.TypeAlias):
        parts = (statement.value,) if statement.value else ()
    elif isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
        parts = (
            *statement.decorator_list,
            *statement.args.defaults,
            *(default for default in statement.args.kw_defaults if default),
        )
    elif isinstance(statement, ast.ClassDef):
        parts = (*statement.decorator_list, *statement.bases)
    return not any(_walrus_binds(node=part, name=name) for part in parts)


def _one_binding(*, statements: tuple[ast.stmt, ...], name: str) -> bool:
    """Whether the statements bind `name` to exactly one object.

    Accepted: one import, `def`, `class` or plain assignment; `@overload` stubs
    followed by their one implementation; several `import package[.sub]` that all
    bind the same top-level package.
    """
    *stubs, last = statements
    overloads = not stubs or (
        all(_is_overload(stub) for stub in stubs)
        and isinstance(last, ast.FunctionDef | ast.AsyncFunctionDef)
        and last.name == name
    )
    return _same_package_imports(statements=statements, name=name) or (
        overloads
        and binding_form(statement=last, name=name, with_line=False) in _SINGLE_FORMS
        and _binds_once(statement=last, name=name)
    )


def free_name_binding_errors(
    *,
    tree: ast.Module,
    path: str,
    expected: Mapping[str, str] | None = None,
    functions: frozenset[str] | None = None,
    text: str | None = None,
) -> list[str]:
    """Check that every module name a function reads resolves to one binding.

    For each function scope in the module (or only the top-level functions and
    methods named in `functions`, with every scope nested in them), every name it
    reads from module scope must be either a builtin that the module never binds,
    or bound by exactly one module-level import, definition or plain assignment.
    A `global` declaration of such a name, anywhere, is refused, as is a wildcard
    import. With `expected`, each name read must also be listed there with the
    exact binding it resolves to: `"builtin"`, or the unparsed binding statement.
    `text` is the source `tree` was parsed from; without it the tree is unparsed,
    so a mutated tree is read as written.
    """
    errors: list[str] = []
    if wildcard_imports(tree):
        return [
            (
                f"{path}: a wildcard import can rebind any builtin or module name "
                "a body reads"
            )
        ]
    if text is None:
        text = ast.unparse(tree)
        reparsed = ast.parse(text)
    else:
        reparsed = tree
    bindings = binding_statements(tree=reparsed)
    top = symtable.symtable(text, path, "exec")
    selected = _selected_scopes(top=top, tree=reparsed, functions=functions)
    reads: dict[str, set[str]] = {}
    for table in selected:
        for symbol in table.get_symbols():
            if symbol.is_declared_global():
                errors.append(
                    f"{path}: `global {symbol.get_name()}` in {table.get_name()} "
                    "can rebind a module name"
                )
            if symbol.is_global() and symbol.is_referenced():
                reads.setdefault(symbol.get_name(), set()).add(table.get_name())
            if (
                symbol.is_free()
                and symbol.is_referenced()
                and table.get_type() == symtable.SymbolTableType.FUNCTION
                and symbol.get_name() != "__class__"
                and not _bound_in_enclosing_function(
                    table=table, name=symbol.get_name(), selected=selected
                )
            ):
                errors.append(
                    f"{path}: {table.get_name()} reads `{symbol.get_name()}` from a "
                    "type-parameter or class scope"
                )
    for name in sorted(reads):
        readers = ", ".join(sorted(reads[name]))
        statements = bindings.get(name, ())
        if not statements:
            if not (hasattr(builtins, name) or name in _MODULE_ATTRIBUTES):
                errors.append(f"{path}: `{name}` read by {readers} is never bound")
            resolved = "builtin"
        elif hasattr(builtins, name):
            forms = ", ".join(
                binding_form(statement=s, name=name, with_line=False)
                for s in statements
            )
            errors.append(
                f"{path}: builtin `{name}` read by {readers} is shadowed by {forms}"
            )
            continue
        elif not _one_binding(statements=statements, name=name):
            forms = ", ".join(
                binding_form(statement=s, name=name, with_line=False)
                for s in statements
            )
            errors.append(
                f"{path}: `{name}` read by {readers} must be bound once; found {forms}"
            )
            continue
        else:
            resolved = _binding_identity(statement=statements[-1], name=name)
        if expected is not None and expected.get(name) != resolved:
            errors.append(
                f"{path}: `{name}` read by {readers} resolves to {resolved!r}, "
                f"recorded {expected.get(name)!r}"
            )
    return errors


def _binding_identity(*, statement: ast.stmt, name: str) -> str:
    """Spell the one binding of `name`: the import alias, `def`, `class` or `=`."""
    if isinstance(statement, ast.Import | ast.ImportFrom):
        alias = next(
            alias
            for alias in statement.names
            if (alias.asname or alias.name.split(".")[0]) == name
        )
        spelled = ast.unparse(
            ast.ImportFrom(
                module=statement.module, names=[alias], level=statement.level
            )
            if isinstance(statement, ast.ImportFrom)
            else ast.Import(names=[alias])
        )
    elif isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
        spelled = f"def {name}"
    elif isinstance(statement, ast.ClassDef):
        spelled = f"class {name}"
    else:
        spelled = f"{name} = ..."
    return spelled


def _bound_in_enclosing_function(
    *,
    table: symtable.SymbolTable,
    name: str,
    selected: tuple[symtable.SymbolTable, ...],
) -> bool:
    """Whether a free name is a closure over a function nested in a selected scope."""
    return any(
        other is not table
        and other.get_type() == symtable.SymbolTableType.FUNCTION
        and name in other.get_identifiers()
        and other.lookup(name).is_local()
        for other in selected
    )


def _selected_scopes(
    *,
    top: symtable.SymbolTable,
    tree: ast.Module,
    functions: frozenset[str] | None,
) -> tuple[symtable.SymbolTable, ...]:
    """Every function scope, or those of the named top-level functions and methods."""
    if functions is None:
        return tuple(_function_tables(top))
    lines: dict[str, int] = {}
    for statement in tree.body:
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            lines[statement.name] = statement.lineno
        elif isinstance(statement, ast.ClassDef):
            for item in statement.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    lines[f"{statement.name}.{item.name}"] = item.lineno
    missing = sorted(functions - set(lines))
    if missing:
        raise ValueError(f"no top-level function or method named {missing}")
    wanted = {(name.rsplit(".", 1)[-1], lines[name]) for name in functions}
    roots = [
        table
        for table in _function_tables(top)
        if (table.get_name(), table.get_lineno()) in wanted
    ]
    if len(roots) != len(wanted):
        raise ValueError(f"cannot resolve the scopes of {sorted(functions)}")
    return tuple(scope for root in roots for scope in (root, *_function_tables(root)))
