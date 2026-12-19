"""RT3: native JAX regression tests. NOT RUN by the reviewer.

Run in the declared Python >=3.15 / JAX >=0.11.1 project environment. This is a
unit regression for a legitimate stateless/scalar gate call. The additional
public Model.simulate acceptance cases are specified in TEST-STRATEGY.md; this
unit test is not represented as a completed public-model regression campaign.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.simulation.gated_routing import population_call, split_population_call_args
from lcm._solver_api.shared_cache import SharedCache
from lcm.typing import BoolND, FloatND


def scalar_gate(*, threshold: FloatND) -> BoolND:
    return threshold > 0


def state_gate(*, x: FloatND, threshold: FloatND) -> BoolND:
    return x > threshold


def empty_projection() -> frozendict[str, FloatND]:
    return frozendict()


@pytest.mark.parametrize("n", [1, 3, 5, 9])
@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_stateless_gate_keeps_population_extent(*, n: int, width: int) -> None:
    calls = SharedCache()
    call = population_call(
        func=scalar_gate, calls=calls, axis_size=n, agent_width=width
    )
    for threshold, expected in [(1.0, True), (-1.0, False)]:
        out = call(frozendict(), frozendict({"threshold": jnp.asarray(threshold)}))
        assert isinstance(out, jax.Array)
        assert out.shape == (n,)
        np.testing.assert_array_equal(np.asarray(out), np.full(n, expected))
    assert call is population_call(
        func=scalar_gate, calls=calls, axis_size=n, agent_width=width
    )


@pytest.mark.parametrize("n", [1, 3, 5, 9])
@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_stateful_remainders_match_literal_rows(*, n: int, width: int) -> None:
    xs = jnp.arange(n, dtype=jnp.float32)
    call = population_call(
        func=state_gate, calls=SharedCache(), axis_size=n, agent_width=width
    )
    out = call(frozendict({"x": xs}), frozendict({"threshold": jnp.asarray(1.5)}))
    np.testing.assert_array_equal(np.asarray(out), np.arange(n) > 1.5)


@pytest.mark.parametrize("n", [1, 3, 5])
def test_empty_stateless_projection_is_a_legal_pytree(n: int) -> None:
    call = population_call(
        func=empty_projection, calls=SharedCache(), axis_size=n, agent_width=2
    )
    assert jax.tree.leaves(call(frozendict(), frozendict())) == []


def test_gate_receives_frozen_positional_arguments() -> None:
    agents, shared = split_population_call_args(
        func=state_gate,
        batched_kwargs=frozendict({"x": jnp.arange(3)}),
        static_kwargs=frozendict({"threshold": jnp.asarray(1.0)}),
    )
    assert isinstance(agents, frozendict)
    assert isinstance(shared, frozendict)
    assert set(agents) == {"x"}
    assert set(shared) == {"threshold"}
