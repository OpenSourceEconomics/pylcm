"""A public capture's archive records are read only at their declared types."""

import re

import numpy as np
import pytest

from _lcm.solution import public_period_replay
from _lcm.utils.containers import freeze_json
from lcm.period_capture import CapturedPeriodReplay, PeriodCaptureRecord

_SHARDING = {
    "kind": "named",
    "device_ids": [0, 1],
    "partition_spec": ["cell", ["a", "b"], None],
    "mesh_axis_names": ["cell"],
    "mesh_axis_sizes": [2],
    "memory_kind": "device",
}
_LEAF = {
    "tree_path": "['next_regime_to_V_arr']['work']",
    "shape": [3],
    "dtype": "float64",
    "weak_type": False,
    "committed": True,
    "sharding": _SHARDING,
}
_TRANSFER = {
    "kind": "reshard",
    "target": "target",
    "source": "source",
    "stored_sharding": _SHARDING,
    "source_sharding": _SHARDING,
    "expected_shape": [3],
    "expected_dtype": "float64",
}
_CORE = {
    "name": "main",
    "lowered_out_shardings": [_SHARDING],
    "compiled_input_shardings": [["x", _SHARDING]],
    "compiled_output_shardings": [["out", _SHARDING]],
    "input_transfer_plan": [_TRANSFER],
    "donated_arguments": [],
    "variant": "non_donating",
}
_LAYOUTS = {
    "route": "package.Kernel",
    "device_ids": [0, 1],
    "leaves": [_LEAF],
    "cores": {"main": _CORE, "unused": None},
}
_ADMISSION = {
    "budget_bytes": 1024,
    "resident_bytes": 64,
    "reservation_bytes": 128,
    "peak_bytes": 128,
}
_CALL_POLICY = {"log_level": "warning", "runtime_checks": False}
_METADATA = {
    "regime": "work",
    "period": 0,
    "layouts": _LAYOUTS,
    "widths": {"main": {"cell": 2}},
    "admission": {"main": _ADMISSION},
    "optimized_hlo": {"main": {"fingerprint": "abc"}},
    "retain_replay": False,
    "call_policy": _CALL_POLICY,
}

_RECORDS = {
    "_parse_sharding": _SHARDING,
    "_parse_leaf": _LEAF,
    "_parse_transfer": _TRANSFER,
    "_parse_core": _CORE,
    "_parse_layouts": _LAYOUTS,
    "_parse_admission": _ADMISSION,
    "_parse_call_policy": _CALL_POLICY,
    "_parse_capture_metadata": _METADATA,
}

_KEY_CASES = [
    pytest.param(validator, key, id=f"{validator}-{key}")
    for validator, record in _RECORDS.items()
    for key in record
]


@pytest.mark.parametrize("validator", _RECORDS)
def test_record_validator_accepts_a_well_formed_record(validator: str) -> None:
    """A record carrying every entry at its declared type is read."""
    parsed = getattr(public_period_replay, validator)(freeze_json(_RECORDS[validator]))
    assert not isinstance(parsed, public_period_replay._Malformed)


@pytest.mark.parametrize(("validator", "key"), _KEY_CASES)
def test_record_validator_names_a_missing_key(*, validator: str, key: str) -> None:
    """A record lacking an entry is refused, naming that entry."""
    record = {name: value for name, value in _RECORDS[validator].items() if name != key}

    with pytest.raises(ValueError, match=re.escape(repr(key))):
        getattr(public_period_replay, validator)(freeze_json(record))


def test_layouts_validator_names_a_key_missing_from_a_nested_leaf() -> None:
    """A layout block is refused when one of its leaves lacks an entry."""
    leaf = {name: value for name, value in _LEAF.items() if name != "dtype"}

    with pytest.raises(ValueError, match="'dtype'"):
        public_period_replay._parse_layouts(freeze_json({**_LAYOUTS, "leaves": [leaf]}))


def test_call_policy_validator_names_an_unknown_key() -> None:
    """A call policy carrying an entry beyond its schema is refused, naming it."""
    with pytest.raises(ValueError, match="'unknown'"):
        public_period_replay._parse_call_policy(
            freeze_json({**_CALL_POLICY, "unknown": 1})
        )


def test_captured_replay_keeps_a_read_only_copy_of_a_numpy_value() -> None:
    """A write to the producer's array cannot reach the record, nor one to its own."""
    produced = np.asarray([1.0, 2.0])
    replay = CapturedPeriodReplay(
        value=produced,
        reference_matches=None,
        optimized_hlo_matches=True,
        in_context_seconds=None,
        replay_seconds=0.0,
        capture=PeriodCaptureRecord(
            metadata=frozendict({}), reference=None, in_context_seconds=None
        ),
    )
    produced[0] = 5.0

    value = replay.value
    assert isinstance(value, np.ndarray)
    np.testing.assert_array_equal(value, [1.0, 2.0])
    assert produced.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        value[0] = 3.0


def test_capture_record_keeps_a_read_only_copy_of_its_reference() -> None:
    """A write to the loader's array cannot reach the record, nor one to its own."""
    loaded = np.asarray([1.0, 2.0])
    record = PeriodCaptureRecord(
        metadata=frozendict({}), reference=loaded, in_context_seconds=1.0
    )
    loaded[0] = 5.0

    reference = record.reference
    assert reference is not None
    np.testing.assert_array_equal(reference, [1.0, 2.0])
    assert loaded.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        reference[0] = 3.0
