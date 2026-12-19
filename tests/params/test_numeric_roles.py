"""A parameter annotation resolves to a numeric role, or keeps the value's kind."""

import pytest

from _lcm.params.numeric_roles import NumericRole, callable_param_roles


# An annotation naming a name that the module does not define.
def _reads_an_undefined_name(value: UndefinedAnnotationName) -> float:  # noqa: F821  # ty: ignore[unresolved-reference]
    return value


# A string annotation stays a forward reference and fails only when evaluated.
def _reads_a_broken_annotation(value: "int[0]") -> float:  # noqa: UP037  # ty: ignore[invalid-type-form]
    return value


def test_an_annotation_naming_an_undefined_name_keeps_the_value_kind() -> None:
    """An annotation that does not resolve types nothing."""
    assert callable_param_roles(_reads_an_undefined_name) == frozendict(
        {"value": NumericRole.AS_GIVEN}
    )


def test_an_annotation_failing_to_evaluate_raises() -> None:
    """An annotation that resolves but fails to evaluate is a user error."""
    with pytest.raises(TypeError):
        callable_param_roles(_reads_a_broken_annotation)
