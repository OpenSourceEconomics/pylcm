from dataclasses import dataclass

import numpy as np
import pytest
from beartype import beartype
from beartype.door import is_bearable
from beartype.roar import BeartypeCallHintParamViolation

from _lcm.typing import ReadOnlyHostArray


@beartype
@dataclass(frozen=True, kw_only=True)
class _Stored:
    values: ReadOnlyHostArray


def _read_only(values: np.ndarray) -> np.ndarray:
    values.flags.writeable = False
    return values


def test_read_only_host_array_admits_only_read_only_arrays() -> None:
    """`ReadOnlyHostArray` admits a read-only NumPy array and refuses a writable one."""
    assert (
        is_bearable(_read_only(np.arange(3.0)), ReadOnlyHostArray),
        is_bearable(np.arange(3.0), ReadOnlyHostArray),
    ) == (True, False)


def test_frozen_dataclass_field_refuses_a_writable_array() -> None:
    """A field typed `ReadOnlyHostArray` refuses a writable array at construction."""
    _Stored(values=_read_only(np.arange(3.0)))

    with pytest.raises(BeartypeCallHintParamViolation):
        _Stored(values=np.arange(3.0))
