"""Compiler sharing must distinguish the roles of runtime parameters."""

import contextvars
from collections.abc import Hashable, Iterator
from dataclasses import dataclass, replace
from typing import Never

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.bellman_compiler.backend import codegen
from _lcm.bellman_compiler.backend.planner import BellmanPlan
from _lcm.bellman_compiler.frontend.context import ModelContext
from _lcm.bellman_compiler.frontend.lower import lower
from _lcm.bellman_compiler.ir import params as ir_params
from _lcm.bellman_compiler.ir.graph import (
    BellmanIR,
    FactorFunction,
    Period,
    VarName,
    VarValues,
)
from _lcm.bellman_compiler.ir.params import ParamAddress, Params
from _lcm.bellman_compiler.primitives import build
from _lcm.bellman_compiler.rules.base import ALL_RULES
from _lcm.bellman_compiler.rules.pipeline import run_graph_rules
from _lcm.bellman_compiler.rules.plan.target_mixing import shared_table_id
from _lcm.bellman_compiler.solver import admission
from _lcm.bellman_compiler.solver.adapter import _Kernel
from _lcm.bellman_compiler.solver.admission import PlanOptions
from _lcm.bellman_compiler.solver.program import LazyGroupProgram, _shapes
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
from lcm.typing import (
    ContinuousState,
    FloatND,
    RegimeName,
    ScalarFloat,
    ScalarInt,
)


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
    flat = model._process_params(params=supplied, runtime_checks=False)
    kernel = model._regimes["source"].solution.period_kernels[0]
    assert isinstance(kernel, _Kernel)
    lazy = kernel.lazy
    context = lazy._context(_shapes(flat))
    lowered = lower(ctx=context, periods=lazy.periods, targets=lazy.targets)
    ir, _ = run_graph_rules(
        ir=lowered, enabled=frozenset({"shared_draws"}), flat=context.flat
    )
    weights = {
        factor.block: factor
        for factor in ir.factors
        if factor.kind == "weight" and factor.interp
    }
    first, second = weights["alpha"], weights["omega"]
    assert first.fn is not None
    assert second.fn is not None
    values = frozendict({"x": jnp.asarray(2.0)})
    period = jnp.asarray(0, jnp.int32)
    params = Params(flat=flat)
    actual = (
        first.fn(values=values, period=period, params=params),
        second.fn(values=values, period=period, params=params),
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


@dataclass(frozen=True)
class _Evaluations:
    """A factor evaluated twice under one parameter vector, one value at a time."""

    fn: FactorFunction
    params: Params

    def __iter__(self) -> Iterator[float]:
        values = frozendict({"x": jnp.asarray(2.0)})
        for _ in range(2):
            yield float(
                np.asarray(
                    self.fn(
                        values=values,
                        period=jnp.asarray(0, jnp.int32),
                        params=self.params,
                    )
                )
            )


def test_interleaved_evaluations_read_the_parameters_each_was_handed() -> None:
    """Two evaluations in progress at once never see each other's parameters.

    The parameters are an argument of the factor's function, so nothing ambient
    carries them from one evaluation into another that runs between its steps.
    """
    assert not [
        name
        for name, value in vars(ir_params).items()
        if isinstance(value, contextvars.ContextVar)
    ]
    model = _public_model(same_law=True, reverse_transport=False)
    context, lazy = _lowered_source()
    ir = lower(ctx=context, periods=lazy.periods, targets=lazy.targets)
    (weight,) = (
        f.fn
        for f in ir.factors
        if f.kind == "weight" and f.interp and f.block == "alpha"
    )
    assert weight is not None
    flats = [
        model._process_params(
            params={"source": {"p": {"pa": pa}, "q": {"pb": 3.0}}}, runtime_checks=False
        )
        for pa in (1.0, 10.0)
    ]
    low, high = (iter(_Evaluations(fn=weight, params=Params(flat=f))) for f in flats)
    # x=2: p*x+q is 5 under pa=1 and 23 under pa=10
    assert [next(low), next(high), next(low), next(high)] == [5.0, 23.0, 5.0, 23.0]


def test_a_factor_declares_the_parameters_it_reads() -> None:
    """A factor's declared addresses are what a call reads: no other read succeeds."""
    context, lazy = _lowered_source()
    ir = lower(ctx=context, periods=lazy.periods, targets=lazy.targets)
    flat = Params(flat=context.flat)
    values = frozendict({"x": jnp.asarray(2.0)})
    period = jnp.asarray(0, jnp.int32)
    weights = [f.fn for f in ir.factors if f.kind == "weight" and f.fn is not None]
    assert weights
    assert any(fn.addresses for fn in weights)
    for fn in weights:
        declared = Params(
            flat=frozendict(),
            replaced=frozendict(
                {a: flat.get(regime=a[0], key=a[1]) for a in fn.addresses}
            ),
        )
        np.testing.assert_array_equal(
            np.asarray(fn(values=values, period=period, params=declared)),
            np.asarray(fn(values=values, period=period, params=flat)),
        )
        for dropped in fn.addresses:
            partial = Params(
                flat=frozendict(),
                replaced=frozendict(
                    {k: v for k, v in declared.replaced.items() if k != dropped}
                ),
            )
            with pytest.raises(KeyError):
                fn(values=values, period=period, params=partial)


@dataclass(frozen=True)
class _FailingFactor:
    """A factor function whose evaluation fails."""

    addresses: tuple[ParamAddress, ...] = ()

    def __call__(self, *, values: VarValues, period: Period, params: Params) -> Never:
        del values, period, params
        raise RuntimeError("factor sentinel")


def test_a_factor_that_fails_to_trace_raises_instead_of_staying_unshared() -> None:
    """A factor whose build-time trace fails is reported, not solved unshared."""
    model = _public_model(same_law=True, reverse_transport=False)
    supplied = {"source": {"p": {"pa": 1.0}, "q": {"pb": 3.0}}}
    flat = model._process_params(params=supplied, runtime_checks=False)
    kernel = model._regimes["source"].solution.period_kernels[0]
    assert isinstance(kernel, _Kernel)
    lazy = kernel.lazy
    context = lazy._context(_shapes(flat))
    ir = lower(ctx=context, periods=lazy.periods, targets=lazy.targets)
    ir = replace(
        ir,
        factors=tuple(
            replace(f, fn=_FailingFactor()) if f.kind == "weight" and f.interp else f
            for f in ir.factors
        ),
    )

    with pytest.raises(ModelInitializationError, match="factor sentinel") as info:
        run_graph_rules(ir=ir, enabled=frozenset({"shared_draws"}), flat=context.flat)
    assert isinstance(info.value.__cause__, RuntimeError)


def _lowered_source() -> tuple[ModelContext, LazyGroupProgram]:
    """Return the shared-draws model's source context and its group program."""
    model = _public_model(same_law=True, reverse_transport=False)
    supplied = {"source": {"p": {"pa": 1.0}, "q": {"pb": 3.0}}}
    flat = model._process_params(params=supplied, runtime_checks=False)
    kernel = model._regimes["source"].solution.period_kernels[0]
    assert isinstance(kernel, _Kernel)
    lazy = kernel.lazy
    return lazy._context(_shapes(flat)), lazy


@dataclass(frozen=True, kw_only=True)
class _IRContent:
    """What a graph rule may rewrite in an IR; a factor's function by identity."""

    variables: frozenset[VarName]
    axis_order: tuple[VarName, ...]
    blocks: frozendict[RegimeName, tuple[VarName, ...]]
    exact_scopes: frozendict[str, tuple[VarName, ...]]
    declared_scopes: frozendict[str, tuple[VarName, ...]]
    scope_mode: str | None
    factors: tuple[
        tuple[
            str,
            tuple[VarName, ...],
            VarName | None,
            tuple[VarName, ...],
            Hashable | None,
            int,
            int,
        ],
        ...,
    ]


def _ir_content(ir: BellmanIR) -> _IRContent:
    """Return what a graph rule may rewrite in an IR."""
    return _IRContent(
        variables=frozenset(ir.vars),
        axis_order=ir.axis_order,
        blocks=ir.blocks,
        exact_scopes=ir.exact_scopes,
        declared_scopes=ir.declared_scopes,
        scope_mode=ir.hooks.scope_mode if ir.hooks is not None else None,
        factors=tuple(
            (f.id, f.scope, f.out_var, f.read_axes, f.key, id(f.fn), len(f.coords))
            for f in ir.factors
        ),
    )


def test_the_graph_rules_leave_the_ir_they_were_given_unchanged() -> None:
    """Renaming draws, narrowing scopes and splitting utility build a new IR."""
    context, lazy = _lowered_source()
    ir = lower(ctx=context, periods=lazy.periods, targets=lazy.targets)
    given = _ir_content(ir)
    run_graph_rules(ir=ir, enabled=frozenset(ALL_RULES), flat=context.flat)
    assert _ir_content(ir) == given


def test_measuring_a_plans_workspace_leaves_every_candidate_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A candidate's memory estimate is fixed when it is built.

    Measuring the chunk workspace of one candidate gives a new plan that reads it; the
    candidates, which share their IR, estimate what they estimated before.
    """
    # one point per chunk, so every table is evaluated, and estimated, in chunks
    monkeypatch.setattr(codegen, "EVAL_CHUNK", 1)
    monkeypatch.setattr(build, "EVAL_CHUNK", 1)
    context, lazy = _lowered_source()
    plans, _ = admission._candidates(
        ctx=context,
        regime="source",
        periods=lazy.periods,
        targets=lazy.targets,
        opts=PlanOptions(),
    )
    estimated = tuple(_estimates(plan) for plan in plans)
    measured, _ = codegen.attach_chunk_workspace(
        plan=plans[0],
        ctx=context,
        period=lazy.periods[0],
        workspaces=frozendict(),
    )
    assert tuple(_estimates(plan) for plan in plans) == estimated
    # the measured plan reads the measurement
    assert measured.chunk_workspace
    assert _estimates(measured) != estimated[0]


def _estimates(plan: BellmanPlan) -> tuple[int, tuple[int, ...]]:
    """Return a plan's peak and each step's temporary memory, by the cost model."""
    return plan.peak_bytes(), tuple(
        plan.temp_bytes(step=step, depth=0) for step in plan.steps
    )
