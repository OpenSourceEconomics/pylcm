"""Compiler sharing must distinguish the roles of runtime parameters."""

from typing import Never

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.bellman_compiler.frontend.lower import lower
from _lcm.bellman_compiler.ir import params
from _lcm.bellman_compiler.ir.params import FlatParamsView
from _lcm.bellman_compiler.rules.pipeline import run_graph_rules
from _lcm.bellman_compiler.rules.plan.target_mixing import shared_table_id
from _lcm.bellman_compiler.solver.adapter import _Kernel
from _lcm.bellman_compiler.solver.program import _shapes
from lcm import (
    ExecutionConfig,
    InitialNodes,
    Model,
    Periods,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import ModelInitializationError
from lcm.grids import LinSpacedGrid
from lcm.solvers import FactoredGridSearch
from lcm.typing import ContinuousState, FloatND, ScalarFloat, ScalarInt


@categorical(ordered=False)
class RegimeIds:
    source: ScalarInt
    alpha: ScalarInt
    omega: ScalarInt


def source_utility(x: ContinuousState) -> FloatND:
    return 0.0 * x


def _p(pa: ScalarFloat) -> ScalarFloat:
    return pa


def _q(pb: ScalarFloat) -> ScalarFloat:
    return pb


def next_alpha(
    *, x: ContinuousState, p: ScalarFloat, q: ScalarFloat
) -> ContinuousState:
    return p * x + q


def next_omega(
    *, x: ContinuousState, p: ScalarFloat, q: ScalarFloat
) -> ContinuousState:
    return q * x + p


def alpha_utility(x: ContinuousState) -> FloatND:
    return x


def omega_utility(x: ContinuousState) -> FloatND:
    return 2.0 * x


def discount_factor() -> FloatND:
    return jnp.asarray(1.0)


def half() -> FloatND:
    return jnp.asarray(0.5)


def _public_model(*, same_law: bool, reverse_transport: bool) -> Model:
    x = LinSpacedGrid(start=0.0, stop=10.0, n_points=11)
    source = Regime(
        states={"x": LinSpacedGrid(start=2.0, stop=3.0, n_points=2)},
        functions={
            "utility": source_utility,
            "p": _p,
            "q": _q,
            "discount_factor": discount_factor,
        },
        state_transitions={
            "x": {"alpha": next_alpha, "omega": next_alpha if same_law else next_omega}
        },
        solver=FactoredGridSearch(),
    )
    items = [
        ("source", source),
        ("alpha", Regime(states={"x": x}, functions={"utility": alpha_utility})),
        ("omega", Regime(states={"x": x}, functions={"utility": omega_utility})),
    ]
    if reverse_transport:
        items.reverse()
    return Model(
        n_periods=2,
        regimes=dict(items),
        regime_id_class=RegimeIds,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={
            "source": Transition(
                targets={
                    "alpha": Periods(values=(0,)),
                    "omega": Periods(values=(0,)),
                },
                law={
                    "alpha": StochasticTransition(func=half),
                    "omega": StochasticTransition(func=half),
                },
            )
        },
        enable_jit=False,
        durable_identity=False,
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )


@pytest.mark.parametrize("same_law", [True, False])
@pytest.mark.parametrize("reverse_transport", [True, False])
def test_shared_draw_keys_preserve_runtime_parameter_binding(
    *, same_law: bool, reverse_transport: bool
) -> None:
    """At x=2, p*x+q gives 5 and q*x+p gives 7 even with identical abstract inputs."""
    model = _public_model(same_law=same_law, reverse_transport=reverse_transport)
    supplied = {"source": {"p": {"pa": 1.0}, "q": {"pb": 3.0}}}
    flat = model._process_params(supplied, runtime_checks=False)
    kernel = model._regimes["source"].solution.period_kernels[0]
    assert isinstance(kernel, _Kernel)
    lazy = kernel.lazy
    context = lazy._context(_shapes(flat))
    ir = lower(ctx=context, periods=lazy.periods, targets=lazy.targets)
    run_graph_rules(ir=ir, enabled=frozenset({"shared_draws"}), flat=context.flat)
    weights = {
        factor.block: factor
        for factor in ir.factors
        if factor.kind == "weight" and factor.interp
    }
    first, second = weights["alpha"], weights["omega"]
    assert first.fn is not None
    assert second.fn is not None
    with params.runtime(flat):
        values = frozendict({"x": jnp.asarray(2.0)})
        period = jnp.asarray(0, jnp.int32)
        actual = (
            first.fn(values=values, period=period),
            second.fn(values=values, period=period),
        )
    np.testing.assert_array_equal(np.asarray(actual), (5.0, 5.0 if same_law else 7.0))
    assert (
        shared_table_id(ir=ir, factor=first) == shared_table_id(ir=ir, factor=second)
    ) is same_law
    solved = model.solve(params=supplied, log_level="off")
    # Terminal values are alpha and twice omega, with equal probability.
    np.testing.assert_allclose(
        solved.values[0]["source"], [[7.5], [9.0]] if same_law else [[9.5], [13.0]]
    )


def _failing_runtime(flat_params: FlatParamsView) -> Never:
    del flat_params
    raise RuntimeError("factor sentinel")


def test_a_factor_that_fails_to_trace_raises_instead_of_staying_unshared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A factor whose build-time trace fails is reported, not solved unshared."""
    model = _public_model(same_law=True, reverse_transport=False)
    supplied = {"source": {"p": {"pa": 1.0}, "q": {"pb": 3.0}}}
    flat = model._process_params(supplied, runtime_checks=False)
    kernel = model._regimes["source"].solution.period_kernels[0]
    assert isinstance(kernel, _Kernel)
    lazy = kernel.lazy
    context = lazy._context(_shapes(flat))
    ir = lower(ctx=context, periods=lazy.periods, targets=lazy.targets)
    monkeypatch.setattr(params, "runtime", _failing_runtime)

    with pytest.raises(ModelInitializationError, match="factor sentinel") as info:
        run_graph_rules(ir=ir, enabled=frozenset({"shared_draws"}), flat=context.flat)
    assert isinstance(info.value.__cause__, RuntimeError)
