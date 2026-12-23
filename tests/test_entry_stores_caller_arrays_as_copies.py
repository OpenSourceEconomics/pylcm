"""The entry layer keeps a caller's later writes out of what it stores."""

from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from beartype import beartype
from beartype.roar import BeartypeCallHintParamViolation

from _lcm.params.mapping_leaf import MappingLeaf
from _lcm.params.sequence_leaf import SequenceLeaf
from lcm import CompositeState, JointTransition, TimeVarying
from lcm.exceptions import RegimeInitializationError
from lcm.model import _read_only_host_inputs, _read_only_host_leaves
from lcm.typing import FloatND, ReadOnlyHostArray, read_only_host_array


def _read_only_view(base: np.ndarray) -> np.ndarray:
    view = base.view()
    view.flags.writeable = False
    return view


def _probabilities() -> FloatND:
    return jnp.asarray([0.5, 0.5])


def _next_wealth(draw: FloatND) -> FloatND:
    return draw


def test_read_only_view_of_a_writable_array_is_copied() -> None:
    """A caller's later write through the view's base does not reach the result."""
    base = np.array([1.0, 2.0])
    stored = read_only_host_array(value=_read_only_view(base))
    base[1] = 7.0
    assert (stored.tolist(), stored.flags.writeable) == ([1.0, 2.0], False)


@beartype
@dataclass(frozen=True)
class _Table:
    """A caller's own frozen object that stores a read-only array."""

    values: ReadOnlyHostArray[np.float64]


def test_public_read_only_array_supports_arithmetic() -> None:
    """A stored array keeps its element type and can be computed with."""
    table = _Table(read_only_host_array(value=np.array([1.0, 2.0])))
    assert (table.values + table.values).tolist() == [2.0, 4.0]


@pytest.mark.parametrize(
    "values",
    [np.ones(2), read_only_host_array(value=np.ones(2), dtype=np.int64)],
    ids=["writable", "other-element-type"],
)
def test_public_read_only_array_type_refuses(values: np.ndarray) -> None:
    """The type refuses a writable array and one with another element type."""
    with pytest.raises(BeartypeCallHintParamViolation):
        _Table(values)


def test_time_varying_values_ignore_a_later_write_to_the_callers_array() -> None:
    """A read-only view passed to `TimeVarying` is detached from its base."""
    base = np.array([1, 2], dtype=np.float32)
    record = TimeVarying(values=_read_only_view(base), periods=(0, 1))
    base[1] = 7
    assert np.asarray(record.values).tolist() == [1.0, 2.0]


def test_composite_state_start_codes_are_a_frozendict_of_their_own() -> None:
    """A later change to the caller's mapping does not reach the declaration."""
    raw = {"a": (0,), "b": (0,)}
    state = CompositeState(members=("a", "b"), start_codes=raw)
    raw["b"] = (1,)
    assert (type(state.start_codes), state.start_codes["b"]) == (frozendict, (0,))


@pytest.mark.parametrize("writable", [True, False], ids=["writable", "read-only-view"])
def test_joint_transition_stores_a_literal_numpy_support_as_its_own_copy(
    *, writable: bool
) -> None:
    """A NumPy support is accepted, and the caller's later write does not reach it."""
    base = np.array([1, 2], dtype=np.float32)
    joint = JointTransition(
        support_size=2,
        support=base if writable else _read_only_view(base),
        probabilities=_probabilities,
        outputs={"wealth": _next_wealth},
    )
    base[1] = 8
    support = joint.support
    assert isinstance(support, np.ndarray)
    assert (support.tolist(), support.flags.writeable, base.flags.writeable) == (
        [1.0, 2.0],
        False,
        True,
    )


def test_simulate_inputs_ignore_a_later_write_to_the_callers_array() -> None:
    """Each caller NumPy input is stored as a read-only copy of its own."""
    wealth = np.array([1.0, 2.0])
    stored = _read_only_host_inputs(inputs={"wealth": wealth})
    wealth[1] = 7.0
    assert stored["wealth"] is not wealth
    assert (stored["wealth"].tolist(), stored["wealth"].flags.writeable) == (
        [1.0, 2.0],
        False,
    )


def test_one_caller_array_in_two_slots_stays_one_shared_copy() -> None:
    """Slots that held one array still share one leaf after copying."""
    shared = np.array([1.0, 2.0])
    first, second = _read_only_host_leaves((shared, shared))
    assert first is second
    assert first is not shared


@pytest.mark.parametrize("export", [False, True], ids=["locked-owner", "buffer"])
def test_period_values_ignore_a_write_through_a_sibling(*, export: bool) -> None:
    """A view created before write protection can still change its owner's data."""
    owner = np.array([3, 5], dtype=np.float32)
    writer = owner.view()
    owner.flags.writeable = False
    values = np.frombuffer(memoryview(owner), dtype=owner.dtype) if export else owner
    record = TimeVarying(values=values, periods=(0, 1))
    writer[0] = 9
    np.testing.assert_array_equal(record.values, [3, 5])


def test_period_values_own_their_array_header() -> None:
    """The array header belongs to the declaration even for immutable bytes."""
    source = np.frombuffer(bytes([1, 2]), dtype=np.uint8)
    record = TimeVarying(values=source, periods=(0, 1))
    assert record.values is not source


def test_empty_array_keeps_the_callers_write_flag() -> None:
    """An empty input has independent metadata despite having no data bytes."""
    source = np.empty((2, 0), dtype=np.float32)
    record = TimeVarying(values=source, periods=(0, 1))
    assert (source.flags.writeable, np.asarray(record.values).flags.writeable) == (
        True,
        False,
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _Nodes:
    wealth: np.ndarray
    unit: str = field(default="EUR", metadata={"static": True})


class _NamedNodes(NamedTuple):
    wealth: np.ndarray


def _node_wealth(draw: _Nodes | _NamedNodes) -> FloatND:
    return jnp.asarray(draw.wealth)


@pytest.mark.parametrize("record", [_Nodes, _NamedNodes])
def test_joint_support_owns_the_nodes_of_a_named_record(
    record: type[_Nodes | _NamedNodes],
) -> None:
    """A later write cannot change a named support or remove its field names."""
    owner = np.array([3, 5], dtype=np.float32)
    writer = owner.view()
    owner.flags.writeable = False
    joint = JointTransition(
        support_size=2,
        support=record(wealth=owner),
        probabilities=_probabilities,
        outputs={"wealth": _node_wealth},
    )
    writer[1] = 9
    assert isinstance(joint.support, record)
    assert (joint.support.wealth.tolist(), joint.support.wealth.flags.writeable) == (
        [3.0, 5.0],
        False,
    )


@jax.tree_util.register_dataclass
@dataclass
class _MutableNodes:
    wealth: np.ndarray


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _MutableLabel:
    wealth: np.ndarray
    labels: list[str] = field(metadata={"static": True})


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _ReplacesArray:
    wealth: np.ndarray

    def tree_flatten(self) -> tuple[tuple[np.ndarray], None]:
        return (self.wealth,), None

    # keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node_class
    @classmethod
    def tree_unflatten(
        cls, _metadata: None, children: tuple[np.ndarray], /
    ) -> _ReplacesArray:
        return cls(wealth=children[0].copy())


@pytest.mark.parametrize(
    "support",
    [
        _MutableNodes(wealth=np.arange(2)),
        _MutableLabel(wealth=np.arange(2), labels=["EUR"]),
        _ReplacesArray(wealth=np.arange(2)),
    ],
)
def test_joint_support_refuses_records_that_cannot_keep_a_frozen_snapshot(
    support: _MutableNodes | _MutableLabel | _ReplacesArray,
) -> None:
    with pytest.raises(RegimeInitializationError, match="frozen"):
        JointTransition(
            support_size=2,
            support=support,
            probabilities=_probabilities,
            outputs={"wealth": _node_wealth},
        )


def test_joint_support_owns_arrays_in_parameter_wrappers() -> None:
    owner = np.array([3, 5], dtype=np.float32)
    support = SequenceLeaf(data=(MappingLeaf(data=frozendict(wealth=owner)),))
    joint = JointTransition(
        support_size=2,
        support=support,
        probabilities=_probabilities,
        outputs={"wealth": _next_wealth},
    )
    owner[1] = 9
    assert isinstance(joint.support, SequenceLeaf)
    (mapping,) = joint.support.data
    assert isinstance(mapping, MappingLeaf)
    wealth = mapping.data["wealth"]
    assert isinstance(wealth, np.ndarray)
    assert (wealth.tolist(), wealth.flags.writeable) == ([3.0, 5.0], False)
