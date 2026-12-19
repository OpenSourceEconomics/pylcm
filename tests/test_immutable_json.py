"""Public JSON snapshots detach from every accepted sequence."""

from collections import UserList

from _lcm.utils.containers import freeze_json


def test_freeze_json_snapshots_nested_sequences() -> None:
    numbers = UserList([1, 2])
    snapshot = freeze_json({"rows": [{"values": numbers}]})
    numbers.append(3)
    assert snapshot == {"rows": ({"values": (1, 2)},)}
