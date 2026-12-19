"""Compiler-live paths describe actual dynamic leaves, including repeated aliases."""

from typing import Never, TypedDict

import jax
import jax.numpy as jnp
import pytest

from _lcm.execution.compiler_inputs import compiler_input_paths
from _lcm.typing import ArgumentTree
from lcm.exceptions import ExecutionPlanningError


class _Payload(TypedDict):
    pair: tuple[jax.Array, jax.Array]
    unused: jax.Array


def _nested_operation(
    *, payload: _Payload, offset: jax.Array, first: bool
) -> jax.Array:
    pair = payload["pair"]
    return pair[0] + pair[1] + offset if first else payload["unused"]


def _arguments() -> frozendict[str, ArgumentTree]:
    aliased = jnp.arange(8, dtype=jnp.int32)
    return frozendict(
        {
            "payload": frozendict({"pair": (aliased, aliased), "unused": jnp.ones(16)}),
            "offset": jnp.asarray(3, dtype=jnp.int32),
        }
    )


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("keep_unused", [False, True])
def test_real_compiler_paths_follow_static_selection_and_keep_unused(
    *, first: bool, keep_unused: bool
) -> None:
    """A static branch changes actual operands while two live alias paths stay two."""
    arguments = _arguments()
    compiled = (
        jax.jit(_nested_operation, static_argnames=("first",), keep_unused=keep_unused)
        .lower(**arguments, first=first)
        .compile()
    )
    paths = compiler_input_paths(compiled=compiled, arguments=arguments)
    pair_paths = {
        (
            jax.tree_util.DictKey("payload"),
            jax.tree_util.DictKey("pair"),
            jax.tree_util.SequenceKey(index),
        )
        for index in (0, 1)
    }
    first_paths = pair_paths | {(jax.tree_util.DictKey("offset"),)}
    other_path = (jax.tree_util.DictKey("payload"), jax.tree_util.DictKey("unused"))
    expected = (
        first_paths | {other_path}
        if keep_unused
        else (first_paths if first else {other_path})
    )
    assert isinstance(paths, frozenset)
    assert paths == expected
    assert all(isinstance(path[0], jax.tree_util.DictKey) for path in paths)


@pytest.mark.parametrize("mismatch", ["missing", "extra_static", "mapping_for_tuple"])
def test_mismatched_dynamic_tree_is_refused(*, mismatch: str) -> None:
    """A shifted locator cannot silently charge a different input tree."""
    arguments = _arguments()
    compiled = (
        jax.jit(_nested_operation, static_argnames=("first",))
        .lower(**arguments, first=True)
        .compile()
    )
    altered = dict(arguments)
    if mismatch == "missing":
        del altered["offset"]
    elif mismatch == "extra_static":
        altered["first"] = True
    else:
        payload = altered["payload"]
        assert isinstance(payload, frozendict)
        pair = payload["pair"]
        assert isinstance(pair, tuple)
        altered["payload"] = payload | {
            "pair": frozendict({"first": pair[0], "second": pair[1]})
        }
    with pytest.raises(ExecutionPlanningError):
        compiler_input_paths(compiled=compiled, arguments=frozendict(altered))


def _shape_only(*, reference: jax.Array) -> jax.Array:
    return jnp.full_like(reference, 7)


def test_shape_only_signature_has_no_actual_input_path() -> None:
    """The original budget bug's dead reference is absent despite its public input."""
    arguments = frozendict({"reference": jnp.arange(32, dtype=jnp.int32)})
    compiled = jax.jit(_shape_only).lower(**arguments).compile()
    analysis = compiled.memory_analysis()
    assert analysis is not None
    assert analysis.argument_size_in_bytes == 0
    assert compiler_input_paths(compiled=compiled, arguments=arguments) == frozenset()


def test_unavailable_compiler_input_metadata_is_refused(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unavailable public compiler report grants no argument exclusions."""
    arguments = frozendict({"reference": jnp.arange(4, dtype=jnp.int32)})
    compiled = jax.jit(_shape_only).lower(**arguments).compile()
    original = RuntimeError("compiler metadata unavailable")

    def unavailable(_compiled: jax.stages.Compiled) -> Never:
        raise original

    monkeypatch.setattr(jax.stages.Compiled, "input_shardings", property(unavailable))
    with pytest.raises(ExecutionPlanningError, match="unavailable") as error:
        compiler_input_paths(compiled=compiled, arguments=arguments)
    assert error.value.__cause__ is original


def test_matching_tree_with_invalid_sharding_metadata_is_refused(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matching tree alone cannot authorize an unrecognized leaf's exclusion."""
    arguments = frozendict({"reference": jnp.arange(4, dtype=jnp.int32)})
    compiled = jax.jit(_shape_only).lower(**arguments).compile()
    malformed = ((), {"reference": jax.ShapeDtypeStruct((4,), jnp.int32)})
    monkeypatch.setattr(
        jax.stages.Compiled, "input_shardings", property(lambda _compiled: malformed)
    )
    with pytest.raises(ExecutionPlanningError, match="unsupported residency metadata"):
        compiler_input_paths(compiled=compiled, arguments=arguments)
