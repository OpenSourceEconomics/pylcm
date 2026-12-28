"""Class regressions for bounded callable capture; no native Model or DP solve."""

import pytest
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable
import functools
import json
from types import ModuleType
from typing import TypedDict, Unpack
from _lcm_regime_finder.callable_identity import (
    CaptureIncomplete,
    capture_callable,
    capture_session,
    primitive_operation,
)
from _lcm_regime_finder.model_snapshot import normalize, source_function

_REPR_DIRECTION = 1


class NormalizeOptions(TypedDict, total=False):
    depth: int
    seen: frozenset[int]


@dataclass(frozen=True)
class ReprDependentCategory:
    value: int

    def __repr__(self) -> str:
        return str(_REPR_DIRECTION * self.value)


def independent_helper(history: int) -> int:
    return history + 1


def custom_where(condition: bool, left: int, right: int) -> int:
    return left


def local_callback(history: int) -> int:
    return independent_helper(history)


def factory(cutoff: int) -> Callable[[int, int], int]:
    def callback(history: int, age: int) -> int:
        return history if age < cutoff else 0

    return callback


def _get_numpy() -> ModuleType:
    try:
        import numpy
    except ImportError:
        pytest.skip("NumPy is optional; no environment change requested")
    return numpy


def test_known_primitive_stops_before_library_implementation_graph() -> None:
    meta = source_function(_get_numpy().where)
    assert (meta["kind"]) == ("primitive")
    assert (meta["canonical"]) == ("numpy.where")
    assert (meta["resolution"]) == ("actual_object_identity")
    assert (meta["call_targets"]) == ({})
    assert (meta["referenced_functions"]) == ({})
    assert ("bound_self") not in (meta)
    assert ("source") not in (meta)


def test_naked_primitive_has_no_invented_named_input_contract() -> None:
    meta = source_function(_get_numpy().logical_and)
    assert meta["variadic"]
    assert (meta["arguments"]) == ([])


def test_callsite_rule_survives_terminal_capture() -> None:
    import ast

    choose = _get_numpy().where

    def callback(history: int, age: int) -> int:
        return choose(age < 2, history, 0)

    meta = source_function(callback)
    assert (primitive_operation(meta, ast.Name(id="choose"))) == ("select")


def test_identical_name_does_not_authenticate_an_unrelated_callable() -> None:
    meta = source_function(custom_where)
    assert (meta["kind"]) == ("callable")
    assert ("canonical") not in (meta)


def test_repeated_capture_shares_record_within_one_frozen_transaction() -> None:
    count = 10000
    record = normalize(
        {
            "callbacks": [local_callback] * count,
            "production_domain": {"n_points": 10**18},
        }
    )
    callbacks = record["callbacks"]
    assert (len(callbacks)) == (count)
    assert all(value is callbacks[0] for value in callbacks)
    assert (record["production_domain"]["n_points"]) == (10**18)


def test_capture_cache_does_not_survive_the_transaction() -> None:
    fn = functools.partial(independent_helper, history=1)
    first = source_function(fn)
    fn.keywords["history"] = 2
    second = source_function(fn)
    assert (first["binding_sha256"]) != (second["binding_sha256"])
    assert (first["partial_bindings"]["history"]) == (1)
    assert (second["partial_bindings"]["history"]) == (2)


def test_normalizer_is_part_of_the_capture_cache_key() -> None:
    fn = functools.partial(independent_helper, history=1)

    def labelled(
        value: object,  # noqa: PAN001 - normalize captures any Python value
        **kwargs: Unpack[NormalizeOptions],
    ) -> dict[str, object]:  # noqa: PAN001 - normalize returns any captured value
        return {"normalizer": "labelled", "value": normalize(value, **kwargs)}

    with capture_session():
        first = capture_callable(fn, normalize)
        second = capture_callable(fn, labelled)
    assert (first["binding_sha256"]) != (second["binding_sha256"])
    assert (first["partial_bindings"]) != (second["partial_bindings"])


def test_depth_does_not_truncate_or_duplicate_callable_identity() -> None:
    fn = factory(2)
    with capture_session():
        deep = source_function(fn, depth=800)
        full = source_function(fn, depth=0)
    assert (deep) is (full)
    assert (full["binding_sha256"]) is not None
    assert ("source") in (full)
    assert (full["capture_status"]) == ("COMPLETE")


def test_set_identity_uses_captured_values_not_process_representation() -> None:
    global _REPR_DIRECTION
    values = {ReprDependentCategory(1), ReprDependentCategory(2)}
    try:
        _REPR_DIRECTION = 1
        first = normalize(values)
        _REPR_DIRECTION = -1
        second = normalize(values)
    finally:
        _REPR_DIRECTION = 1
    assert (first) == (second)
    assert ([x["fields"]["value"] for x in first]) == ([1, 2])
    assert (json.dumps(first, sort_keys=True)) == (json.dumps(second, sort_keys=True))


def test_executable_mapping_identity_in_nested_capture() -> None:
    """Canonical JSON must retain insertion order inside captured Python values."""

    def identity(values: dict[str, int]) -> str:
        nested = (values,)

        def read() -> dict[str, int]:
            return nested[0]

        return source_function(read)["identity_sha256"]

    assert identity({"a": 1, "b": 2}) != identity({"b": 2, "a": 1})


def test_partial_keyword_order_in_source_identity() -> None:
    """Reversing the keyword table can change an ordinary Python call."""

    def read(**values: int) -> dict[str, int]:
        return values

    forward = source_function(functools.partial(read, a=1, b=2))
    reverse = source_function(functools.partial(read, b=2, a=1))
    assert forward["identity_sha256"] != reverse["identity_sha256"]


def test_mapping_order_does_not_change_incomplete_capture() -> None:
    from _lcm_regime_finder.callable_identity import CaptureSession
    from _lcm_regime_finder.facts import Record

    def captured(*refs: str) -> Record:
        session = CaptureSession()
        for ref in refs:
            session.records[ref] = {"capture_status": "INCOMPLETE", "capture_ref": ref}
        session.records["owner"] = {
            "capture_status": "COMPLETE",
            "capture_ref": "owner",
            "bindings": [
                {"kind": "callable-reference", "capture_ref": ref} for ref in ("a", "b")
            ],
        }
        session.finish()
        return session.records["owner"]

    assert captured("a", "b") == captured("b", "a")


def _zero_with_input(*, x: float) -> float:
    return 0.0


class _ReadInput(functools.partial[float]):
    def __call__(self, *, x: float) -> float:
        return x


@pytest.mark.parametrize("nested", [False, True])
def test_partial_subclass_cannot_prove_constant_source(*, nested: bool) -> None:
    from _lcm_regime_finder.semantic_check import SourceProof

    callback = _ReadInput(_zero_with_input)

    def helper(*, x: float) -> float:
        return callback(x=x)

    target = helper if nested else callback
    assert (target(x=-2.0), target(x=3.0)) == (-2.0, 3.0)
    record = source_function(target)
    proof = SourceProof(
        {"utility": {"original": record}}, callable_records=record["callable_records"]
    ).callback("utility")
    assert not proof.proved
    assert record["capture_status"] == "INCOMPLETE"
    assert record["obligations"]


def test_exact_partial_keeps_its_constant_source_proof() -> None:
    from _lcm_regime_finder.semantic_check import SourceProof

    record = source_function(functools.partial(_zero_with_input))
    proof = SourceProof(
        {"utility": {"original": record}}, callable_records=record["callable_records"]
    ).callback("utility")
    assert record["capture_status"] == "COMPLETE"
    assert proof.proved and not proof.reads and proof.value == 0.0


@pytest.mark.parametrize("again", ["file_digest", "finish"])
def test_a_relinked_source_file_is_not_a_changed_one(
    *, tmp_path: Path, again: str
) -> None:
    """A new link to a file moves its status time and keeps its content."""
    source = tmp_path / "module.py"
    source.write_text("x = 1\n")
    with capture_session() as session:
        digest = session.file_digest(str(source))
        (tmp_path / "link.py").hardlink_to(source)
        if again == "file_digest":
            assert session.file_digest(str(source)) == digest
    assert session.obligations == []


@pytest.mark.parametrize("again", ["file_digest", "finish"])
def test_a_rewritten_source_file_is_a_changed_one(
    *, tmp_path: Path, again: str
) -> None:
    """Different content of the same size is refused."""
    source = tmp_path / "module.py"
    source.write_text("x = 1\n")
    with capture_session() as session:
        session.file_digest(str(source))
        source.write_text("x = 2\n")
        if again == "file_digest":
            with pytest.raises(CaptureIncomplete, match="changed during capture"):
                session.file_digest(str(source))
    assert any("changed during capture" in entry for entry in session.obligations)
