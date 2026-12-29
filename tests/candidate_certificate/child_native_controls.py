"""Construct the overload declaration controls of `refine_segment_envelope`."""

import ast
import copy
from pathlib import Path
from types import ModuleType

try:
    from child_native_selection import select_refine_segment_envelope
except ModuleNotFoundError:
    from tests.candidate_certificate.child_native_selection import (
        select_refine_segment_envelope,
    )

OVERLOAD_MUTATIONS = (
    "missing_stub",
    "extra_stub",
    "reordered_stubs",
    "changed_stub",
    "runtime_decorator",
    "extra_function_binding",
    "overload_alias",
    "overload_rebinding",
    "overload_import_removed",
)


DIAGNOSTIC = (
    "child native dependency: refine_segment_envelope overload declarations changed"
)


def _alter_overload(*, tree: ast.Module, mutation: str, checker: ModuleType) -> None:
    """Change one explicit ordered stub, name binding or runtime decoration."""
    runtime = select_refine_segment_envelope(tree=tree, checker=checker)
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "refine_segment_envelope"
    ]
    if mutation == "missing_stub":
        tree.body.remove(functions[0])
    elif mutation == "extra_stub":
        tree.body.insert(tree.body.index(functions[0]), copy.deepcopy(functions[0]))
    elif mutation == "reordered_stubs":
        first, second = tree.body.index(functions[0]), tree.body.index(functions[1])
        tree.body[first], tree.body[second] = tree.body[second], tree.body[first]
    elif mutation == "changed_stub":
        functions[0].returns = ast.Name(id="changed_annotation", ctx=ast.Load())
    elif mutation == "runtime_decorator":
        runtime.decorator_list.append(ast.Name(id="property", ctx=ast.Load()))
    elif mutation == "extra_function_binding":
        tree.body.extend(ast.parse("refine_segment_envelope = None").body)
    elif mutation == "overload_rebinding":
        tree.body.extend(ast.parse("overload = None").body)
    else:
        _alter_overload_import(tree=tree, mutation=mutation)


def _alter_overload_import(*, tree: ast.Module, mutation: str) -> None:
    """Alter only the genuine unique typing declaration used by every stub."""
    imports = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "typing"
    ]
    aliases = [
        (node, alias)
        for node in imports
        for alias in node.names
        if alias.name == "overload"
    ]
    if len(aliases) != 1:
        raise ValueError("The exact typing overload declaration is not unique")
    node, alias = aliases[0]
    if mutation == "overload_alias":
        alias.asname = "changed_overload"
    elif mutation == "overload_import_removed":
        node.names.remove(alias)
        if not node.names:
            tree.body.remove(node)
    else:
        raise ValueError(f"Unknown native overload mutation {mutation!r}")


def child_native_mutation_specs(
    *, repo_root: Path, checker: ModuleType
) -> dict[str, dict[str, str]]:
    """Construct one declaration attack per overload mutation."""
    specifications = {}
    source = "src/_lcm/egm/upper_envelope/segment_envelope.py"
    original = (repo_root / source).read_text(encoding="utf-8")
    for mutation in OVERLOAD_MUTATIONS:
        tree = ast.parse(original, filename=source)
        _alter_overload(tree=tree, mutation=mutation, checker=checker)
        try:
            select_refine_segment_envelope(tree=tree, checker=checker)
        except ValueError:
            pass
        else:
            raise ValueError(
                f"Native overload mutation was not constructed: {mutation}"
            )
        specifications[f"child_native:overload:{mutation}"] = {
            "path": source,
            "source": ast.unparse(tree) + "\n",
        }
    return specifications
