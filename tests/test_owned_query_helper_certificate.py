"""The overload declarations of `get_floor_source` are checked by the certificate."""

import ast
import copy
from pathlib import Path
from shutil import copyfile

import pytest

from tests.candidate_certificate import direct_flow


@pytest.mark.parametrize("mutation", ["signature", "stub", "identity", "duplicate"])
def test_floor_source_overloads_add_specific_diagnostic(
    *, mutation: str, tmp_path: Path
) -> None:
    """Authenticate overload declarations beside their one runtime implementation."""
    root = Path(__file__).parents[1]
    relative = "src/_lcm/constraints/dynamic_bound.py"
    tree = ast.parse((root / relative).read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_floor_source"
    ]
    assert len(functions) == 3
    if mutation == "signature":
        functions[0].returns = ast.Constant(value=None)
    elif mutation == "stub":
        functions[0].body = [ast.Return(value=ast.Name(id="function", ctx=ast.Load()))]
    elif mutation == "identity":
        imports = [
            node
            for node in tree.body
            if isinstance(node, ast.ImportFrom)
            and any(alias.name == "overload" for alias in node.names)
        ]
        assert len(imports) == 1
        assert imports[0].module == "typing"
        imports[0].module = "untrusted_typing"
    else:
        assert mutation == "duplicate"
        tree.body.append(copy.deepcopy(functions[-1]))
    mutated_source = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    diagnostic = (
        "borrowing bound authority: get_floor_source overload declarations changed"
    )
    sources = direct_flow.verify_direct_candidate_flow(repo_root=root)[
        "certified_corridor_sources"
    ]
    assert relative in sources
    for source in sources:
        destination = tmp_path / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(root / source, destination)
    baseline = direct_flow.verify_direct_candidate_flow(repo_root=tmp_path)
    assert diagnostic not in baseline["errors"], baseline["errors"]
    (tmp_path / relative).write_text(mutated_source, encoding="utf-8")
    mutated = direct_flow.verify_direct_candidate_flow(repo_root=tmp_path)
    assert diagnostic in mutated["errors"], mutated["errors"]
