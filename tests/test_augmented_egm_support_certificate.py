"""Keep the augmented savings support's nominal fields and keyed registration."""

import ast
from pathlib import Path

_STEP = "src/_lcm/egm/one_asset_egm_step.py"


def test_augmented_support_has_exact_nominal_fields_and_keyed_registration() -> None:
    """Floor, activity and construction identity retain their associated keys."""
    source = (Path(__file__).parents[1] / _STEP).read_text(encoding="utf-8")
    tree = ast.parse(source)
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_EGMSavingsSupport"
    ]
    assert len(classes) == 1
    support = classes[0]
    assert [ast.unparse(base) for base in support.bases] == ["NamedTuple"]
    assert not support.decorator_list
    assert [
        (ast.unparse(node.target), ast.unparse(node.annotation))
        for node in support.body
        if isinstance(node, ast.AnnAssign)
    ] == [("floor", "ScalarFloat"), ("active", "Bool1D"), ("candidate_id", "Int1D")]
    registrations = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "jax.tree_util.register_pytree_with_keys"
        and node.value.args
        and ast.unparse(node.value.args[0]) == "_EGMSavingsSupport"
    ]
    assert len(registrations) == 1
    assert [ast.unparse(arg) for arg in registrations[0].args] == [
        "_EGMSavingsSupport",
        "_flatten_egm_savings_support_with_keys",
        "_unflatten_egm_savings_support",
        "_flatten_egm_savings_support",
    ]
    assert not registrations[0].keywords
