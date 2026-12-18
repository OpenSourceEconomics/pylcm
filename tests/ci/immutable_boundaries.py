"""Check that no mutable or abstract container crosses a boundary in the engine.

Inside `src/_lcm` and `src/lcm` a value that crosses a function, class or module
boundary is a `tuple`, `frozenset` or `frozendict`; a mutable container may live
only inside one function body. The rules:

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
- `IMM005`: a `TypedDict` definition, a dict at runtime, also one that derives
  from another `TypedDict` class of the same module; its fields are not
  reported;
- `IMM006`: a `# noqa` naming an `IMM` code that its line does not report;
- `IMM007`: a `typing.cast` whose target names `frozendict`, `tuple` or
  `frozenset` anywhere in it, applied to a dict, list or set display or
  comprehension or a mutable constructor call: always wrong;
- `IMM008`: any other `typing.cast` whose target names one of those three; it
  needs `# noqa: IMM008 - <why the value is immutable>`;
- `IMM009`: `self.x = <mutable container>` without an annotation in a method,
  where `self` is the method's first parameter (not in a `staticmethod`, not in
  a function nested in the method);
- `IMM010`: a module-level `ContextVar(...)` bound without an annotation and
  without a subscript; `X: ContextVar[T] = ContextVar(...)` and
  `ContextVar[T](...)` are checked by `IMM001` instead;
- `IMM011`: a class or dataclass attribute (class body or `self.x: T`) whose
  annotation names a writable NumPy array type;
- `IMM012`: a function decorated with `functools.cache`, `lru_cache` or
  `cached_property` whose return annotation names a writable NumPy array type.

In `src/_lcm`, the engine, and `src/lcm`, the public package whose `Model` the
user holds and the engine reads, no object changes after construction, so that
correctness can be read from signatures; a value changes by being returned
anew. Four more rules apply in both packages:

- `IMM013`: an attribute set or deleted after construction: an assignment,
  augmented or annotated assignment, `del`, loop, comprehension or `with` target
  that is an attribute of any object (`self.x = ...`, `obj.x += 1`), and a call of
  `setattr`, `delattr`, `X.__setattr__` or `X.__delattr__` (including
  `object.__setattr__` and `super().__setattr__`);
- `IMM014`: a `global` or `nonlocal` statement, which rebinds a name of an
  enclosing scope (a counter in a closure included);
- `IMM015`: `X.set(...)` on a module-level `ContextVar` of the same module,
  state carried past the signatures of the functions that read it;
- `IMM016`: a `functools.cached_property`, which writes its instance on first
  read, a write after construction that `IMM013` does not see; the value is
  computed in the constructor instead.

`IMM009` and `IMM010` stay: they look at what a value is, these at when it
changes; in-place mutation of a container held by an object is not repeated
here, since `IMM001`, `IMM003` and `IMM009` already refuse the container.

`IMM013` does not report, by rule, writes that are construction or are not
engine state:

- in `__init__`, `__post_init__`, `__new__` and `__setstate__` of a class, and
  in a method named `_init_...` that a constructor of its class calls and that
  nothing else in the module calls (a constructor split into helpers; a call
  of that name from a module-level function or from a method that is no
  constructor of a class defining it voids the exemption, and a module-level
  `_init_...` function is never exempt, since its callers are out of sight),
  writes to the first parameter, the object being built;
- in any function, writes to a local that a statement of the function body
  itself (not one nested in an `if`, loop, `with` or `try`) bound to a
  `__new__` call (a classmethod or pytree constructor building a fresh
  instance), to a `copy` call (a copy nobody else holds yet), or to a function
  or class the body itself defines (markers on a callable a factory returns),
  in the statements after that one and before any other binding of the name:
  a copy made on one branch only, a write before the copy and a write after
  the name is rebound are reported;
- writes to a dunder attribute (`__signature__`, `__name__`, `__cause__`,
  ...): Python's own metadata protocol on a callable, class or exception;
- `x.flags.writeable = False`, which only freezes a NumPy array;
- the bodies of module-level functions the module registers as JAX pytree
  callbacks: JAX fixes their signatures and they rebuild an instance;
- the class `SharedCache` in `src/lcm/_solver_api/shared_cache.py`
  (`SANCTIONED_CACHE_MODULE`), the one sanctioned holder of a process-wide
  cache: a cache shared across solves must remember what it built, and it does
  so by replacing a frozen snapshot of its entries under a lock, never by
  changing one; a class of that name anywhere else is checked.

These last two exempt `IMM013` only: `IMM014` to `IMM016` apply in them as
everywhere else.

Tests are in neither package and are not checked. A function nested in a
constructor is not a constructor. `IMM015` sees only context variables of the
module that sets them; every engine one is set where it is defined.

A writable NumPy array type is `ndarray`, `NDArray`, `HostArray`, one of the
`_lcm.typing` aliases that admit a host array (`WRITABLE_ARRAY_NAMES`, a fixed
list that a test compares with that module), or a `type` alias of the checked
file built on any of these. `ReadOnlyHostArray`, `ReadOnlyRowHostArray` and
`ReadOnlyBoolHostArray` are never writable; jaxtyping wrappers count through their
first argument; JAX arrays never count. Parameters and ordinary returns typed as
arrays are not reported.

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
yields, and as the outermost type of a parameter of a module-level function the
same module registers as a JAX pytree callback (`register_pytree_node` or
`register_pytree_with_keys`, the function itself or a `functools.partial` of
it), whose children JAX hands over as any iterable; `Iterator`, `Generator`
and their async forms are one-shot streams and are never refused. Their
arguments are checked like any other. One alias may name `Mapping`: the runtime
definition of `CheckedFrozenDict` in `_lcm.typing`, which beartype reads as a
`frozendict` with checked entries and ty as `frozendict[K, V]`, recognised by
where it stands as `precise_annotations` describes; a copy elsewhere is checked.
Names resolve through the module-level imports.

An annotation is read the way `precise_annotations` reads it: a string is
parsed as the type it spells, `Annotated` and jaxtyping dtypes contribute only
their first argument, `Literal` and `type[...]` contribute nothing. `*args`,
`**kwargs` and local variables are not boundaries. `IMM001` does not look at
NumPy arrays; `IMM011` and `IMM012` do.

The public modules of `src/lcm` (no part of the path below `src/lcm` starts
with an underscore, `__init__.py` aside) take what users write, and freeze it
where it enters. There, and only there, three positions are exempt:

- a parameter of a public callable, which may name any container: a function
  at module level or a method of a public class, whose name is public or a
  dunder, in a public class nested only in public classes;
- an init field of a public dataclass (a decorator whose name ends in
  `dataclass`), which may name the abstract containers but no mutable one, and
  a writable array type (`IMM011`): the field is a constructor parameter, typed
  as what the caller passes, and its class freezes the value;
- a public `type` alias at module level, which may name the abstract containers
  but no mutable one: the vocabulary of those parameters and fields.

These positions concern annotations only: a public module gets no exemption
from `IMM013` to `IMM016`.

In the last two, `Set` counts as `collections.abc.Set`, an abstract container,
since ruff refuses `typing.Set`.

Returns, other attributes, module variables and every private function or
class of those modules are checked as in the engine, and so is every module of
`src/lcm` whose path has an underscore part.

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
from tests.ci.source_paths import (
    REPOSITORY_ROOT,
    SourcePathError,
    expand_source_paths,
    repository_parts,
    usage_error,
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
_PYTREE_REGISTRATIONS = frozenset({"register_pytree_node", "register_pytree_with_keys"})
_ABSTRACT = frozenset({"AbstractSet", "Collection", "Iterable", "Mapping", "Sequence"})
_REFUSED = _MUTABLE | _ABSTRACT
# Where the abstract containers are allowed, `Set` is `collections.abc.Set`:
# ruff (UP006, UP035) already refuses `typing.Set`.
_ABSTRACT_ALLOWED = _ABSTRACT | {"Set"}
_NO_ARGUMENTS_READ = frozenset({"type", "Type"})
_IMMUTABLE = frozenset({"FrozenSet", "Tuple", "frozendict", "frozenset", "tuple"})
_TYPING_MODULES = frozenset({"typing", "typing_extensions"})
_SUMMARY_OPTION = "--summary"
# Methods that construct their receiver, which may set its attributes.
_CONSTRUCTORS = frozenset({"__init__", "__new__", "__post_init__", "__setstate__"})
_ATTRIBUTE_WRITERS = frozenset({"__delattr__", "__setattr__", "delattr", "setattr"})
_SANCTIONED_CACHE = "SharedCache"
# A helper that `__init__` or `__post_init__` delegates construction to.
_CONSTRUCTOR_HELPER = "_init_"
# Calls that return an object nobody else holds yet.
_FRESH_CALLS = frozenset({"__new__", "copy"})
# How `super().__setattr__` names the receiver among the fresh objects.
_SUPER = "super()"

type _Scope = Literal["module", "class", "function"]

_ARRAY_TYPES = frozenset({"HostArray", "NDArray", "ndarray"})
_READ_ONLY_ARRAYS = frozenset(
    {"ReadOnlyBoolHostArray", "ReadOnlyHostArray", "ReadOnlyRowHostArray"}
)
# The aliases in `_lcm.typing` that admit a writable host array, a fixed list that
# a test compares with that module. Only `HostArraySource` does, the input of
# `read_only_host_array`: every engine tree alias admits only `ReadOnlyHostArray`.
WRITABLE_ARRAY_NAMES = _ARRAY_TYPES | {"HostArraySource"}
_CACHES = frozenset({"cache", "cached_property", "lru_cache"})
# A stored function is not a stored array, whatever it returns.
_ARRAY_OPAQUE = _NO_ARGUMENTS_READ | {"Callable"}


# Only these additional imports affect boundary checks. Keep their resolution
# in source order with the typing imports so a later import can replace either.
_BOUNDARY_EXPORTS = frozenset(
    {
        ("_lcm.typing", "HostArray"),
        ("_lcm.typing", "HostArraySource"),
        ("contextvars", "ContextVar"),
        ("copy", "copy"),
        ("dataclasses", "dataclass"),
        ("dataclasses", "field"),
        ("dataclasses", "InitVar"),
        ("functools", "cache"),
        ("functools", "cached_property"),
        ("functools", "lru_cache"),
        ("functools", "partial"),
        ("jax.tree_util", "register_pytree_node"),
        ("jax.tree_util", "register_pytree_with_keys"),
        ("numpy", "ndarray"),
        ("numpy.typing", "NDArray"),
        ("weakref", "WeakKeyDictionary"),
        ("weakref", "WeakSet"),
        ("weakref", "WeakValueDictionary"),
    }
)


def writable_array_names(
    *, source: SourceText, known: frozenset[str] = _ARRAY_TYPES
) -> frozenset[str]:
    """Return `known` and every `type` alias in `source` built on one of them.

    `ReadOnlyHostArray`, `ReadOnlyRowHostArray` and `ReadOnlyBoolHostArray` are
    never writable, whatever they are built on.
    """
    tree = ast.parse(source)
    return _array_names(
        tree=tree,
        names=_imported_names(tree=tree, path=None, extra_exports=_BOUNDARY_EXPORTS),
        known=known,
    )


def _array_names(
    *, tree: ast.Module, names: _Names, known: frozenset[str]
) -> frozenset[str]:
    aliases = tuple(
        (
            node.name.id,
            frozenset(_heads(node=node.value, names=names, opaque=_ARRAY_OPAQUE)),
        )
        for node in ast.walk(tree)
        if isinstance(node, ast.TypeAlias) and node.name.id not in _READ_ONLY_ARRAYS
    )
    found = known
    # ponytail: one pass per alias depth, quadratic in the alias count of a file.
    while grown := frozenset(
        name for name, heads in aliases if heads & found and name not in found
    ):
        found |= grown
    return found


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


def find_boundary_violations(
    *, paths: Iterable[Path], repository_root: Path = REPOSITORY_ROOT
) -> tuple[BoundaryViolation, ...]:
    """Return the violations in the `.py` files among `paths`.

    Findings keep the order of `paths`, and within a file are sorted by line,
    column and code.
    """
    violations: list[BoundaryViolation] = []
    root = repository_root.resolve()
    for path in paths:
        if path.suffix != ".py":
            continue
        source = path.read_text(encoding="utf-8")
        parts = repository_parts(path=path, repository_root=root)
        violations.extend(
            BoundaryViolation(
                path=path,
                line=finding.line,
                column=finding.column,
                code=finding.code,
                message=finding.message,
            )
            for finding in _findings_for_source(
                source=source,
                path=path,
                public=is_public_module(Path(*parts)),
                rebinding=checks_rebinding(path),
                shared_cache=parts == SANCTIONED_CACHE_MODULE,
            )
        )
    return tuple(violations)


def is_public_module(path: Path) -> bool:
    """Return whether the repository-relative path names a public module.

    That is a module below `src/lcm` none of whose path parts below `src/lcm`
    starts with an underscore; `__init__.py` is the package's own module.
    """
    if path.parts[:2] != ("src", "lcm"):
        return False
    below = path.parts[2:]
    if below and below[-1] == "__init__.py":
        below = below[:-1]
    return all(not part.startswith("_") for part in below)


def _is_public_name(name: str) -> bool:
    return not name.startswith("_") or (name.startswith("__") and name.endswith("__"))


def main(
    *,
    paths: Iterable[Path],
    summary: bool,
) -> int:
    """Print every violation, or with `summary` the counts; return the exit status.

    A directory is walked for `.py` files; an argument naming none exits 2.
    """
    try:
        sources = expand_source_paths(paths=paths, suffixes=frozenset({".py"}))
    except SourcePathError as error:
        return usage_error(error)
    violations = find_boundary_violations(paths=sources)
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


def _findings_for_source(
    *,
    source: SourceText,
    path: Path,
    public: bool,
    rebinding: bool,
    shared_cache: bool,
) -> list[_Finding]:
    comments = _comments(source=source)
    tree = ast.parse(source)
    names = _imported_names(tree=tree, path=path, extra_exports=_BOUNDARY_EXPORTS)
    raw = (
        *_raw_findings(tree=tree, names=names, public=public),
        *(
            _rebinding(
                statements=tree.body,
                names=names,
                callbacks=_pytree_callbacks(tree=tree, names=names),
                context_variables=_module_context_variables(tree=tree, names=names),
                helpers=_constructor_helpers(tree),
                shared_cache=shared_cache,
            )
            if rebinding
            else ()
        ),
    )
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


def _raw_findings(
    *, tree: ast.Module, names: _Names, public: bool
) -> Iterator[_Finding]:
    yield from _module_state(statements=tree.body, names=names)
    yield from _scope(
        statements=tree.body,
        names=names,
        kind="module",
        arrays=_array_names(tree=tree, names=names, known=WRITABLE_ARRAY_NAMES),
        typed_dicts=_typed_dict_classes(tree=tree, names=names),
        receiver=None,
        callbacks=_pytree_callbacks(tree=tree, names=names),
        public=public,
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_typing_cast(node=node.func, names=names):
            yield from _cast(node=node, names=names)


def _pytree_callbacks(*, tree: ast.Module, names: _Names) -> frozenset[str]:
    """Name the functions this module registers as JAX pytree callbacks.

    A callback is any argument after the registered class of a call to
    `register_pytree_node` or `register_pytree_with_keys`, given by name or as
    `functools.partial` of a name.
    """
    registered: set[str] = set()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and _head_name(node=node.func, names=names) in _PYTREE_REGISTRATIONS
        ):
            continue
        for argument in (*node.args[1:], *(keyword.value for keyword in node.keywords)):
            callback = (
                argument.args[0]
                if isinstance(argument, ast.Call)
                and _head_name(node=argument.func, names=names) == "partial"
                and argument.args
                else argument
            )
            if isinstance(callback, ast.Name):
                registered.add(callback.id)
    return frozenset(registered)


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


def _heads(
    *, node: ast.expr, names: _Names, opaque: frozenset[str] = _NO_ARGUMENTS_READ
) -> Iterator[str]:
    """Yield the name of every type head in a type expression, strings parsed.

    The arguments of a head in `opaque` are not read.
    """
    if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
        head = _head_name(node=_unspecialized(node), names=names)
        if head is not None:
            yield head
        if head in opaque:
            return
    for child, _ in _type_children(node=node, line_offset=0, names=names):
        yield from _heads(node=child, names=names, opaque=opaque)


def _scope(
    *,
    statements: list[ast.stmt],
    names: _Names,
    kind: _Scope,
    arrays: frozenset[str],
    typed_dicts: frozenset[str],
    receiver: str | None,
    callbacks: frozenset[str] = frozenset(),
    public: bool = False,
    fields: bool = False,
) -> Iterator[_Finding]:
    """Walk one module, class or function body.

    `kind` names the scope, `arrays` the names of writable array types,
    `receiver` the first parameter of the method whose body this is,
    `callbacks` the module-level functions registered as JAX pytree callbacks,
    `public` whether the scope is a public module of `src/lcm` or a public class
    in one, and `fields` whether it is the body of such a public dataclass.
    """
    for statement in statements:
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            yield from _function(
                node=statement,
                names=names,
                arrays=arrays,
                typed_dicts=typed_dicts,
                method=kind == "class",
                pytree_callback=kind == "module" and statement.name in callbacks,
                public=public and _is_public_name(statement.name),
            )
        elif isinstance(statement, ast.ClassDef):
            yield from _class(
                node=statement,
                names=names,
                arrays=arrays,
                typed_dicts=typed_dicts,
                public=public and _is_public_name(statement.name),
            )
        elif isinstance(statement, ast.TypeAlias):
            yield from _type_params(params=statement.type_params, names=names)
            yield from _alias(
                node=statement,
                value=statement.value,
                names=names,
                abstract=public
                and kind == "module"
                and _is_public_name(statement.name.id),
            )
        elif isinstance(statement, ast.AnnAssign):
            yield from _annotated_assignment(
                node=statement,
                names=names,
                kind=kind,
                arrays=arrays,
                field=fields and _is_init_field(node=statement, names=names),
            )
        elif isinstance(statement, ast.Assign):
            yield from _assignment(node=statement, names=names, kind=kind)
            yield from _instance_attributes(
                node=statement, names=names, receiver=receiver
            )
        else:
            for block in _blocks(statement):
                yield from _scope(
                    statements=block,
                    names=names,
                    kind=kind,
                    arrays=arrays,
                    typed_dicts=typed_dicts,
                    receiver=receiver,
                    callbacks=callbacks,
                    public=public,
                    fields=fields,
                )


def _is_init_field(*, node: ast.AnnAssign, names: _Names) -> bool:
    """Return whether a class-body annotation is a public dataclass init field."""
    if not (isinstance(node.target, ast.Name) and _is_public_name(node.target.id)):
        return False
    if _head_name(
        node=node.annotation.value
        if isinstance(node.annotation, ast.Subscript)
        else node.annotation,
        names=names,
    ) in {"ClassVar", "InitVar"}:
        return False
    value = node.value
    return not (
        isinstance(value, ast.Call)
        and _call_head(node=value, names=names) == "field"
        and any(
            keyword.arg == "init"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is False
            for keyword in value.keywords
        )
    )


def _instance_attributes(
    *, node: ast.Assign, names: _Names, receiver: str | None
) -> Iterator[_Finding]:
    if receiver is None or not _is_mutable_value(node=node.value, names=names):
        return
    for target in node.targets:
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == receiver
        ):
            yield _Finding(
                line=target.lineno,
                column=target.col_offset + 1,
                code="IMM009",
                message=f"instance attribute `{target.attr}` bound to a mutable "
                "container",
            )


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
    *,
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    names: _Names,
    arrays: frozenset[str],
    typed_dicts: frozenset[str],
    method: bool,
    pytree_callback: bool = False,
    public: bool = False,
) -> Iterator[_Finding]:
    """Check a function.

    `method` says whether a class body defines it, `pytree_callback` whether its
    module registers it as a JAX pytree callback, whose parameters may then be an
    outermost `Iterable`, and `public` whether it is a public callable of a
    public module of `src/lcm`, whose parameters are not checked.
    """
    yield from _type_params(params=node.type_params, names=names)
    arguments = node.args
    decorators = frozenset(
        _head_name(
            node=decorator.func if isinstance(decorator, ast.Call) else decorator,
            names=names,
        )
        for decorator in node.decorator_list
    )
    if decorators & _CACHES and node.returns is not None:
        writable = _writable_arrays(node=node.returns, names=names, arrays=arrays)
        if writable:
            yield _Finding(
                line=node.lineno,
                column=node.col_offset + 1,
                code="IMM012",
                message=f"cached function returns a writable array: {writable}; "
                "return a `ReadOnlyHostArray`",
            )
    positional = (*arguments.posonlyargs, *arguments.args)
    receiver = (
        positional[0].arg
        if method and positional and "staticmethod" not in decorators
        else None
    )
    for argument in (
        ()
        if public
        else (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
    ):
        yield from _annotation(
            node=argument.annotation,
            names=names,
            what=f"param `{argument.arg}`",
            outer_iterable=pytree_callback,
        )
    yield from _annotation(
        node=node.returns, names=names, what="return", outer_iterable=True
    )
    yield from _scope(
        statements=node.body,
        names=names,
        kind="function",
        arrays=arrays,
        typed_dicts=typed_dicts,
        receiver=receiver,
    )


def _writable_arrays(*, node: ast.expr, names: _Names, arrays: frozenset[str]) -> str:
    """Return the writable array types in a type expression as "`a`, `b`", or ""."""
    found = dict.fromkeys(
        head
        for head in _heads(node=node, names=names, opaque=_ARRAY_OPAQUE)
        if head in arrays
    )
    return ", ".join(f"`{name}`" for name in found)


def _class(
    *,
    node: ast.ClassDef,
    names: _Names,
    arrays: frozenset[str],
    typed_dicts: frozenset[str],
    public: bool,
) -> Iterator[_Finding]:
    """Check a class; `public` says whether it is public in a public module.

    `typed_dicts` names the classes of the module that are a `TypedDict`.
    """
    if node.name in typed_dicts:
        yield _typed_dict(node=node)
        return
    yield from _type_params(params=node.type_params, names=names)
    dataclass = any(
        (
            _head_name(
                node=decorator.func if isinstance(decorator, ast.Call) else decorator,
                names=names,
            )
            or ""
        ).endswith("dataclass")
        for decorator in node.decorator_list
    )
    yield from _scope(
        statements=node.body,
        names=names,
        kind="class",
        arrays=arrays,
        typed_dicts=typed_dicts,
        receiver=None,
        public=public,
        fields=public and dataclass,
    )


def _typed_dict_classes(*, tree: ast.Module, names: _Names) -> frozenset[str]:
    """Name the classes of `tree` that are a `TypedDict`, through local bases too."""
    classes = tuple(
        (node.name, tuple(_unspecialized(base) for base in node.bases))
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
    )
    found = frozenset(
        target.id
        for statement in _own_statements(tree.body)
        if isinstance(statement, ast.Assign)
        and _call_head(node=statement.value, names=names) == "TypedDict"
        for target in statement.targets
        if isinstance(target, ast.Name)
    )
    # ponytail: one pass per inheritance depth, quadratic in the class count.
    while grown := frozenset(
        name
        for name, bases in classes
        if name not in found
        and any(
            _head_name(node=base, names=names) == "TypedDict"
            or (isinstance(base, ast.Name) and base.id in found)
            for base in bases
        )
    ):
        found |= grown
    return found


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
    *,
    node: ast.AnnAssign,
    names: _Names,
    kind: _Scope,
    arrays: frozenset[str],
    field: bool = False,
) -> Iterator[_Finding]:
    """Check an annotated assignment.

    `field` marks a public dataclass init field, which may name the abstract
    containers and a writable array type.
    """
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
        abstract=field,
    )
    if (attribute or kind == "class") and not field:
        writable = _writable_arrays(node=node.annotation, names=names, arrays=arrays)
        if writable:
            yield _Finding(
                line=node.annotation.lineno,
                column=node.annotation.col_offset + 1,
                code="IMM011",
                message=f"attribute `{_target_name(node.target)}` stores a writable "
                f"array: {writable}; use `ReadOnlyHostArray`",
            )
    if kind == "class" and node.value is not None:
        yield from _class_default(value=node.value, names=names)


def _assignment(*, node: ast.Assign, names: _Names, kind: _Scope) -> Iterator[_Finding]:
    (target, *others) = node.targets
    value = node.value
    if (
        kind == "module"
        and isinstance(value, ast.Call)
        and _call_head(node=value, names=names) == "ContextVar"
    ):
        yield from _context_variable(call=value, target=target, names=names)
    elif _call_head(node=node.value, names=names) == "TypedDict":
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


def _context_variable(
    *, call: ast.Call, target: ast.expr, names: _Names
) -> Iterator[_Finding]:
    """Check the value type of a module `ContextVar` that has no annotation."""
    name = _target_name(target)
    if isinstance(call.func, ast.Subscript):
        yield from _annotation(
            node=call.func,
            names=names,
            what=f"context variable `{name}`",
            outer_iterable=False,
        )
    else:
        yield _Finding(
            line=call.lineno,
            column=call.col_offset + 1,
            code="IMM010",
            message=f"context variable `{name}` has no value type; annotate it as "
            "`ContextVar[T]`",
        )


def _alias(
    *, node: ast.stmt, value: ast.expr, names: _Names, abstract: bool = False
) -> Iterator[_Finding]:
    """Check an alias; `abstract` allows the abstract containers."""
    if node is names.sanctioned:
        return
    heads = _refused_heads(
        node=value, names=names, outer_iterable=False, abstract=abstract
    )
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
                and any(
                    not (isinstance(target, ast.Name) and target.id == "__all__")
                    for target in targets
                )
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
    *,
    node: ast.expr | None,
    names: _Names,
    what: str,
    outer_iterable: bool,
    abstract: bool = False,
) -> Iterator[_Finding]:
    """Check one annotation; `abstract` allows the abstract containers."""
    if node is None:
        return
    heads = _refused_heads(
        node=node, names=names, outer_iterable=outer_iterable, abstract=abstract
    )
    if heads:
        yield _Finding(
            line=node.lineno,
            column=node.col_offset + 1,
            code="IMM001",
            message=f"{what} names a mutable or abstract container: {heads}",
        )


def _refused_heads(
    *, node: ast.expr, names: _Names, outer_iterable: bool, abstract: bool = False
) -> str:
    """Return the refused containers in a type expression as "`a`, `b`", or "".

    With `abstract`, only the mutable containers are refused.
    """
    found = tuple(
        dict.fromkeys(
            head
            for head in _refused(node=node, names=names, top=outer_iterable)
            if not (abstract and head in _ABSTRACT_ALLOWED)
        )
    )
    return ", ".join(f"`{name}`" for name in found)


def _refused(*, node: ast.expr, names: _Names, top: bool) -> Iterator[str]:
    """Yield each refused container in `node`; `top` allows an outermost `Iterable`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        for child, _ in _type_children(node=node, line_offset=0, names=names):
            yield from _refused(node=child, names=names, top=top)
        return
    head = _head_name(node=_unspecialized(node), names=names)
    if head in _REFUSED and not (top and head == "Iterable"):
        yield head
    if head in _NO_ARGUMENTS_READ:
        return
    for child, _ in _type_children(node=node, line_offset=0, names=names):
        yield from _refused(node=child, names=names, top=False)


def _unspecialized(node: ast.expr) -> ast.expr:
    """Return the constructor or base class without its type arguments."""
    return node.value if isinstance(node, ast.Subscript) else node


def _builds_mutable(*, factory: ast.expr, names: _Names) -> bool:
    if isinstance(factory, ast.Lambda):
        return _is_mutable_value(node=factory.body, names=names)
    return _head_name(node=_unspecialized(factory), names=names) in _MUTABLE


def _is_mutable_value(*, node: ast.expr, names: _Names) -> bool:
    """Return whether `node` builds a mutable container."""
    if isinstance(
        node, ast.Dict | ast.List | ast.Set | ast.DictComp | ast.ListComp | ast.SetComp
    ):
        return True
    return _call_head(node=node, names=names) in _MUTABLE


def _call_head(*, node: ast.expr | None, names: _Names) -> str | None:
    if isinstance(node, ast.Call):
        return _head_name(node=_unspecialized(node.func), names=names)
    return None


def checks_rebinding(path: Path) -> bool:
    """Return whether `path` is below `src/_lcm` or `src/lcm`, which are checked."""
    parts = path.parts
    return any(
        parts[index : index + 2] in (("src", "_lcm"), ("src", "lcm"))
        for index in range(len(parts) - 2)
    )


# The module whose `SharedCache` class may replace its own attributes (`IMM013`).
SANCTIONED_CACHE_MODULE = ("src", "lcm", "_solver_api", "shared_cache.py")


def _rebinding(
    *,
    statements: list[ast.stmt],
    names: _Names,
    callbacks: frozenset[str],
    context_variables: frozenset[str],
    helpers: frozenset[tuple[str, str]],
    shared_cache: bool,
) -> Iterator[_Finding]:
    """Report state rebound after construction in one module."""
    for statement in statements:
        yield from _rebinding_in(
            node=statement,
            names=names,
            fresh=frozenset(),
            context_variables=context_variables,
            callbacks=callbacks,
            helpers=helpers,
            shared_cache=shared_cache,
            owner=None,
            writes_exempt=False,
        )


def _rebinding_in(
    *,
    node: ast.AST,
    names: _Names,
    fresh: frozenset[str],
    context_variables: frozenset[str],
    callbacks: frozenset[str],
    helpers: frozenset[tuple[str, str]],
    shared_cache: bool,
    owner: ast.ClassDef | None,
    writes_exempt: bool,
) -> Iterator[_Finding]:
    """Walk `node`; `fresh` names the objects the enclosing function is building.

    `owner` is the class whose body directly holds `node`, so that a method
    knows it is one; `callbacks` empties once the walk leaves module level;
    `helpers` names the constructor helpers of the module by class;
    `writes_exempt` says whether `node` is inside a pytree callback or the
    sanctioned `SharedCache`, where `IMM013` alone does not apply.
    """
    if isinstance(node, ast.ClassDef):
        for child in node.body:
            yield from _rebinding_in(
                node=child,
                names=names,
                fresh=frozenset(),
                context_variables=context_variables,
                callbacks=frozenset(),
                helpers=helpers,
                shared_cache=False,
                owner=node,
                writes_exempt=writes_exempt
                or (shared_cache and node.name == _SANCTIONED_CACHE),
            )
        for child in (*node.decorator_list, *node.bases, *node.keywords):
            yield from _rebinding_in(
                node=child,
                names=names,
                fresh=fresh,
                context_variables=context_variables,
                callbacks=frozenset(),
                helpers=helpers,
                shared_cache=False,
                owner=None,
                writes_exempt=writes_exempt,
            )
        return
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        yield from _cached_properties(node=node, names=names)
        # Defaults and decorators execute in the defining scope. Only the body
        # can use the constructor or registered callback exemption.
        for expression in (
            *node.decorator_list,
            *node.args.defaults,
            *(value for value in node.args.kw_defaults if value is not None),
        ):
            yield from _rebinding_in(
                node=expression,
                names=names,
                fresh=fresh,
                context_variables=context_variables,
                callbacks=frozenset(),
                helpers=helpers,
                shared_cache=False,
                owner=None,
                writes_exempt=writes_exempt,
            )
        statements = _fresh_per_statement(
            node=node,
            names=names,
            constructs=owner is not None
            and (node.name in _CONSTRUCTORS or (owner.name, node.name) in helpers),
        )
        for child, fresh_here in statements:
            yield from _rebinding_in(
                node=child,
                names=names,
                fresh=fresh_here,
                context_variables=context_variables,
                callbacks=frozenset(),
                helpers=helpers,
                shared_cache=False,
                owner=None,
                writes_exempt=writes_exempt
                or (owner is None and node.name in callbacks),
            )
        return
    for finding in _rebinding_here(
        node=node, names=names, fresh=fresh, context_variables=context_variables
    ):
        if not (writes_exempt and finding.code == "IMM013"):
            yield finding
    for child in ast.iter_child_nodes(node):
        yield from _rebinding_in(
            node=child,
            names=names,
            fresh=frozenset() if isinstance(node, ast.Lambda) else fresh,
            context_variables=context_variables,
            callbacks=callbacks,
            helpers=helpers,
            shared_cache=False,
            owner=None,
            writes_exempt=writes_exempt,
        )


def _fresh_per_statement(
    *, node: ast.FunctionDef | ast.AsyncFunctionDef, names: _Names, constructs: bool
) -> Iterator[tuple[ast.stmt, frozenset[str]]]:
    """Pair each statement of a function body with the objects fresh in it.

    The receiver of a method that `constructs` it is fresh from the start. A
    local is fresh in the statements after one of the body itself binds it to a
    `__new__` or `copy` call, or defines it, until a statement binds the name
    again at any depth; that statement no longer sees it as fresh.
    """
    parameters = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
    fresh = (
        frozenset({parameters[0].arg, _SUPER})
        if constructs and parameters
        else frozenset()
    )
    for statement in node.body:
        live = fresh - _bound_in(statement)
        yield statement, live
        fresh = live | frozenset(_constructed_names(statement=statement, names=names))


def _bound_in(statement: ast.stmt) -> frozenset[str]:
    """Return the names `statement` binds in its own scope, at any depth."""
    if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return frozenset({statement.name})
    return frozenset(_scope_names(statement))


def _scope_names(node: ast.AST) -> Iterator[str]:
    """Yield the names `node` binds in the enclosing scope (walrus included)."""
    if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
        yield node.id
    elif isinstance(node, ast.alias):
        yield (node.asname or node.name).partition(".")[0]
    elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        yield node.name
        return
    elif isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar):
        if node.name is not None:
            yield node.name
    elif isinstance(node, ast.Lambda):
        return
    for child in ast.iter_child_nodes(node):
        yield from _scope_names(child)


def _constructor_helpers(module: ast.Module) -> frozenset[tuple[str, str]]:
    """Name each `(class, _init_... method)` that only constructors call.

    A helper is a method of its class whose name starts with `_init_`, called
    at least once from a constructor of that class. Every call
    `<x>._init_...(...)` of its name anywhere in the module, a module-level
    function or another class included, is inside a constructor of a class
    that defines a method of that name.
    """
    calls = tuple(_helper_calls(node=module, owner=None, method=None))
    return frozenset(
        (owner.name, callee)
        for owner, method, callee in calls
        if owner is not None
        and method in _CONSTRUCTORS
        and callee in _method_names(owner)
        and all(
            other is not None
            and caller in _CONSTRUCTORS
            and callee in _method_names(other)
            for other, caller, name in calls
            if name == callee
        )
    )


def _helper_calls(
    *, node: ast.AST, owner: ast.ClassDef | None, method: str | None
) -> Iterator[tuple[ast.ClassDef | None, str | None, str]]:
    """Yield each `_init_...` call with the class and method it is inside.

    The method is the one the class body defines directly; a function nested
    in it counts as that method, and a class nested anywhere starts afresh.
    """
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            yield from _helper_calls(node=child, owner=child, method=None)
            continue
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef) and node is owner:
            yield from _helper_calls(node=child, owner=owner, method=child.name)
            continue
        if (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr.startswith(_CONSTRUCTOR_HELPER)
        ):
            yield owner, method, child.func.attr
        yield from _helper_calls(node=child, owner=owner, method=method)


def _method_names(owner: ast.ClassDef) -> frozenset[str]:
    return frozenset(
        statement.name
        for statement in owner.body
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef)
    )


def _cached_properties(
    *, node: ast.FunctionDef | ast.AsyncFunctionDef, names: _Names
) -> Iterator[_Finding]:
    """Report a `cached_property`, which writes the instance on first read."""
    for decorator in node.decorator_list:
        if _head_name(node=decorator, names=names) == "cached_property":
            yield _Finding(
                line=decorator.lineno,
                column=decorator.col_offset + 1,
                code="IMM016",
                message=f"`cached_property` `{node.name}` writes its instance after "
                "construction; compute the value in the constructor",
            )


def _own_statements(statements: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield the statements of one function body, nested blocks included."""
    for statement in statements:
        yield statement
        if not isinstance(
            statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        ):
            for block in _blocks(statement):
                yield from _own_statements(block)


def _constructed_names(*, statement: ast.stmt, names: _Names) -> Iterator[str]:
    if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        yield statement.name
    elif (
        isinstance(statement, ast.Assign | ast.AnnAssign)
        and isinstance(statement.value, ast.Call)
        and _head_name(node=statement.value.func, names=names) in _FRESH_CALLS
    ):
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else (statement.target,)
        )
        yield from (target.id for target in targets if isinstance(target, ast.Name))


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _rebinding_here(
    *,
    node: ast.AST,
    names: _Names,
    fresh: frozenset[str],
    context_variables: frozenset[str],
) -> Iterator[_Finding]:
    """Report what `node` itself rebinds, without its children."""
    if isinstance(node, ast.Global | ast.Nonlocal):
        keyword = "global" if isinstance(node, ast.Global) else "nonlocal"
        yield _Finding(
            line=node.lineno,
            column=node.col_offset + 1,
            code="IMM014",
            message=f"`{keyword} {', '.join(node.names)}` rebinds state outside its "
            "scope; return the value instead",
        )
        return
    for target in _assigned(node):
        for attribute in _attribute_targets(target):
            if not _is_exempt_write(attribute=attribute, node=node, fresh=fresh):
                yield _attribute_finding(
                    node=attribute, attribute=attribute.attr, owner=attribute.value
                )
    if isinstance(node, ast.Call):
        yield from _call_rebinding(
            node=node, names=names, fresh=fresh, context_variables=context_variables
        )


def _assigned(node: ast.AST) -> tuple[ast.expr, ...]:
    if isinstance(node, ast.Assign | ast.Delete):
        return tuple(node.targets)
    if isinstance(node, ast.AugAssign):
        return (node.target,)
    if isinstance(node, ast.AnnAssign):
        return (node.target,) if node.value is not None else ()
    if isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
        return (node.target,)
    if isinstance(node, ast.With | ast.AsyncWith):
        return tuple(
            item.optional_vars for item in node.items if item.optional_vars is not None
        )
    return ()


def _attribute_targets(target: ast.expr) -> Iterator[ast.Attribute]:
    if isinstance(target, ast.Attribute):
        yield target
    elif isinstance(target, ast.Tuple | ast.List):
        for element in target.elts:
            yield from _attribute_targets(element)
    elif isinstance(target, ast.Starred):
        yield from _attribute_targets(target.value)


def _is_exempt_write(
    *, attribute: ast.Attribute, node: ast.AST, fresh: frozenset[str]
) -> bool:
    """A write to a fresh object, a dunder, or one that makes an array read-only."""
    if _is_dunder(attribute.attr) or (
        isinstance(attribute.value, ast.Name) and attribute.value.id in fresh
    ):
        return True
    return (
        attribute.attr == "writeable"
        and isinstance(attribute.value, ast.Attribute)
        and attribute.value.attr == "flags"
        and isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and node.value.value is False
    )


def _call_rebinding(
    *,
    node: ast.Call,
    names: _Names,
    fresh: frozenset[str],
    context_variables: frozenset[str],
) -> Iterator[_Finding]:
    """Report `setattr`, `__setattr__`, `__delattr__` and a context variable's `set`."""
    function = node.func
    if (
        isinstance(function, ast.Attribute)
        and function.attr == "set"
        and isinstance(function.value, ast.Name)
        and function.value.id in context_variables
    ):
        yield _Finding(
            line=node.lineno,
            column=node.col_offset + 1,
            code="IMM015",
            message=f"context variable `{function.value.id}` carries run state; pass "
            "the value as an argument",
        )
        return
    head = _head_name(node=function, names=names)
    if head not in _ATTRIBUTE_WRITERS:
        return
    # Bound dunder methods take the attribute first. In the unbound form
    # (object.__setattr__) the first argument is the receiver instead.
    if isinstance(function, ast.Attribute) and (
        (head == "__setattr__" and len(node.args) == 2)
        or (head == "__delattr__" and len(node.args) == 1)
    ):
        owner: ast.expr | None = function.value
        attribute = node.args[0]
    else:
        owner = node.args[0] if node.args else None
        attribute = node.args[1] if len(node.args) > 1 else None
    name = (
        attribute.value
        if isinstance(attribute, ast.Constant) and isinstance(attribute.value, str)
        else "?"
    )
    if _is_dunder(name) or (owner is not None and ast.unparse(owner) in fresh):
        return
    yield _attribute_finding(node=node, attribute=name, owner=owner)


def _attribute_finding(
    *, node: ast.expr, attribute: str, owner: ast.expr | None
) -> _Finding:
    spelled = "?" if owner is None else ast.unparse(owner)
    return _Finding(
        line=node.lineno,
        column=node.col_offset + 1,
        code="IMM013",
        message=f"attribute `{attribute}` of `{spelled}` changed after construction; "
        "return a new value instead",
    )


def _module_context_variables(*, tree: ast.Module, names: _Names) -> frozenset[str]:
    """Name the module-level variables bound to a `ContextVar`."""
    return frozenset(
        target.id
        for statement in _own_statements(tree.body)
        if isinstance(statement, ast.Assign | ast.AnnAssign)
        and statement.value is not None
        and (
            _call_head(node=statement.value, names=names)
            if isinstance(statement.value, ast.Call)
            else _head_name(node=statement.value, names=names)
        )
        == "ContextVar"
        for target in (
            statement.targets
            if isinstance(statement, ast.Assign)
            else (statement.target,)
        )
        if isinstance(target, ast.Name)
    )


def _target_name(target: ast.expr) -> str | None:
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return None


if __name__ == "__main__":
    _arguments = sys.argv[1:]
    _unknown = [
        argument
        for argument in _arguments
        if argument.startswith("--") and argument != _SUMMARY_OPTION
    ]
    if _unknown:
        sys.stderr.write(f"{_unknown[-1]}: unknown option\n")
        raise SystemExit(2)
    raise SystemExit(
        main(
            paths=[
                Path(argument)
                for argument in _arguments
                if not argument.startswith("--")
            ],
            summary=_SUMMARY_OPTION in _arguments,
        )
    )
