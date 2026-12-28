"""A continuation payload answers value and marginal queries about itself.

A parent asks its target's reader what the continuation is worth at a query and
how it changes there, instead of interpolating the target's rows itself.
"""

import ast
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae

from _lcm.continuation import ContinuationPayload
from _lcm.egm.carry import _EGM_CARRY_FIELDS, EGMCarry
from lcm.solver_api import (
    EGM_CONTINUATION,
    EGM_ENDOGENOUS_COORDINATE,
    ContinuationArtifact,
    ContinuationCapabilities,
    ContinuationReader,
)
from tests.conftest import DECIMAL_PRECISION


def _carry() -> EGMCarry:
    """A one-row carry whose value is `2 * R` with constant marginal `2`."""
    grid = jnp.asarray([0.0, 1.0, 2.0, 3.0])
    return EGMCarry(
        endog_grid=grid,
        value=2.0 * grid,
        marginal_utility=jnp.full_like(grid, 2.0),
        taste_shock_scale=jnp.asarray(0.0),
    )


def test_an_egm_carry_is_a_continuation_reader() -> None:
    """The shipped continuation payload satisfies the public protocol."""
    assert isinstance(_carry(), ContinuationReader)


def test_a_carry_reports_value_and_a_marginal_in_its_own_coordinate() -> None:
    """The carry publishes a value everywhere and a marginal in resources."""
    assert _carry().capabilities == ContinuationCapabilities(
        value=True,
        marginal_states=frozenset({EGM_ENDOGENOUS_COORDINATE}),
        exact_candidate_identity=False,
        discontinuities=False,
    )


def test_a_carry_with_breakpoints_reports_discontinuity_information() -> None:
    """A payload carrying boundary locations says so in its capabilities."""
    carry = _carry()
    with_breaks = EGMCarry(
        endog_grid=carry.endog_grid,
        value=carry.value,
        marginal_utility=carry.marginal_utility,
        taste_shock_scale=carry.taste_shock_scale,
        breakpoints=jnp.asarray([1.5]),
    )

    assert with_breaks.capabilities.discontinuities


def test_value_at_interpolates_the_carrys_value_row() -> None:
    """The reader returns the row's value at an off-node query."""
    got = np.asarray(_carry().value_at(query=jnp.asarray(1.5)))

    aaae(got, 3.0, decimal=DECIMAL_PRECISION)


def test_marginal_at_returns_the_marginal_in_the_endogenous_coordinate() -> None:
    """The marginal at a query is the marginal row read at that query."""
    got = np.asarray(
        _carry().marginal_at(query=jnp.asarray(1.5), state=EGM_ENDOGENOUS_COORDINATE)
    )

    aaae(got, 2.0, decimal=DECIMAL_PRECISION)


def test_marginal_at_refuses_a_state_the_carry_does_not_carry() -> None:
    """A marginal in a state the payload never tabulated is refused."""
    with pytest.raises(ValueError, match="housing"):
        _carry().marginal_at(query=jnp.asarray(1.5), state="housing")


def test_leaves_addresses_every_published_row_by_its_field_path() -> None:
    """`leaves()` is the addressable content of the payload."""
    assert set(_carry().leaves()) == {
        ("endog_grid",),
        ("value",),
        ("marginal_utility",),
        ("taste_shock_scale",),
    }


def test_a_leaf_is_the_array_the_field_holds() -> None:
    """Addressing a leaf yields the payload's own array, not a copy of it."""
    carry = _carry()

    assert carry.leaves()[("value",)] is carry.value


def test_the_continuation_payload_alias_still_names_the_artifact_protocol() -> None:
    """A rolled continuation channel is identified by its versioned key alone.

    The reader protocol is a property of the payload, not of the channel that
    stores it.
    """
    assert ContinuationPayload.__value__ is ContinuationArtifact


def test_a_carry_is_still_an_opaque_keyed_artifact() -> None:
    """The payload the engine rolls is identified by its versioned key."""
    assert _carry().artifact_key is EGM_CONTINUATION


# Local names that hold something other than a published carry in the modules
# the probe reads, even though they carry a field name in common:
# `preferences.marginal_utility` is a function,
# `self.marginal_utility` in `_lcm/solution/nnbegm.py` is a utility-DAG
# callable, `step.value` and `solved.value` in `_lcm/solution/egm.py` are a step
# result and its solved points, and
# `keeper_output`/`keeper_result`/`adjuster_result`/`result` are readouts of a
# reduction, and `valuation`/`nb_result` in `_lcm/solution/egm.py` are query
# results, not a carry. Excluding by base name rather than allowing by it
# means an attribute read on any *other* name is presumed a carry read, so a
# new carry-holding local the probe has never seen still trips it.
_NON_CARRY_BASES = frozenset(
    {
        "step",
        "solved",
        "preferences",
        "keeper_output",
        "result",
        "keeper_result",
        "adjuster_result",
        "valuation",
        "nb_result",
        "self",
    }
)
# `adjuster_carry` is exempt on top of that: the outer lift writes a new carry
# from it rather than reading a published one.
_EXEMPT_CARRY_LIFT = "adjuster_carry"


def test_no_shipped_consumer_reads_a_carry_field_by_attribute() -> None:
    """The six modules that read a published carry read it through its reader."""
    root = Path(__file__).parents[2] / "src" / "_lcm"
    modules = (
        root / "egm" / "continuation.py",
        root / "egm" / "nested_published_policy.py",
        root / "egm" / "outer_envelope.py",
        root / "solution" / "egm.py",
        root / "solution" / "negm.py",
        root / "solution" / "nnbegm.py",
    )
    offenders = [
        f"{path.name}:{node.lineno}"
        for path in modules
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Attribute)
        and node.attr in _EGM_CARRY_FIELDS
        and isinstance(node.value, ast.Name)
        and node.value.id not in _NON_CARRY_BASES
        and node.value.id != _EXEMPT_CARRY_LIFT
    ]

    assert offenders == []
