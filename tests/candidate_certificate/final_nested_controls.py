"""Construct the overload declaration controls of `NBEGMQuery.read_choices`."""

import ast
import copy
from pathlib import Path
from types import ModuleType

try:
    from nested_helper_selection import select_nbegm_query_read_choices
except ModuleNotFoundError:
    from tests.candidate_certificate.nested_helper_selection import (
        select_nbegm_query_read_choices,
    )

OVERLOAD_MUTATIONS = (
    "missing_stub",
    "extra_stub",
    "reordered_stubs",
    "changed_stub",
    "runtime_decorator",
    "extra_method_binding",
    "extra_class_binding",
    "overload_alias",
    "overload_rebinding",
)

_EXTRA_CLASS_BINDING = (
    "final nested dependency: expected 'NBEGMQuery' to be bound only by its "
    "definition; found class definition, assignment"
)


def primary_diagnostic(*, name: str) -> str:
    """Return the diagnostic one overload control must raise."""
    if name == "final_nested:overload:extra_class_binding":
        # A second module binding of the class is refused where the class is
        # selected, before the overload declarations are compared.
        return _EXTRA_CLASS_BINDING
    return (
        "final nested dependency: NBEGMQuery.read_choices overload declarations changed"
    )


def _alter_overload(*, tree: ast.Module, mutation: str, checker: ModuleType) -> None:
    """Change exactly the reviewed stub, binding or runtime decoration."""
    runtime = select_nbegm_query_read_choices(tree=tree, checker=checker)
    cls = checker._class_definition(tree=tree, name="NBEGMQuery")
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "read_choices"
    ]
    if mutation == "missing_stub":
        cls.body.remove(methods[0])
    elif mutation == "extra_stub":
        cls.body.insert(cls.body.index(methods[0]), copy.deepcopy(methods[0]))
    elif mutation == "reordered_stubs":
        first, second = cls.body.index(methods[0]), cls.body.index(methods[1])
        cls.body[first], cls.body[second] = cls.body[second], cls.body[first]
    elif mutation == "changed_stub":
        methods[0].returns = ast.Name(id="changed_annotation", ctx=ast.Load())
    elif mutation == "runtime_decorator":
        runtime.decorator_list.append(ast.Name(id="property", ctx=ast.Load()))
    elif mutation == "extra_method_binding":
        cls.body.extend(ast.parse("read_choices = None").body)
    elif mutation == "extra_class_binding":
        tree.body.extend(ast.parse("NBEGMQuery = None").body)
    elif mutation == "overload_alias":
        aliases = [
            alias
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "typing"
            for alias in node.names
            if alias.name == "overload"
        ]
        if len(aliases) != 1:
            raise ValueError("The canonical typing overload import is not unique")
        aliases[0].asname = "changed_overload"
    elif mutation == "overload_rebinding":
        tree.body.extend(ast.parse("overload = None").body)
    else:
        raise ValueError(f"Unknown exact overload mutation {mutation!r}")


def final_nested_mutation_specs(
    *, repo_root: Path, checker: ModuleType
) -> dict[str, dict[str, str]]:
    """Construct one declaration attack per overload mutation."""
    specifications = {}
    source = "src/_lcm/egm/nbegm_query.py"
    original = (repo_root / source).read_text(encoding="utf-8")
    for mutation in OVERLOAD_MUTATIONS:
        tree = ast.parse(original, filename=source)
        _alter_overload(tree=tree, mutation=mutation, checker=checker)
        try:
            select_nbegm_query_read_choices(tree=tree, checker=checker)
        except ValueError:
            pass
        else:
            raise ValueError(
                f"Nested overload mutation was not constructed: {mutation}"
            )
        specifications[f"final_nested:overload:{mutation}"] = {
            "path": source,
            "source": ast.unparse(tree) + "\n",
        }
    return specifications
