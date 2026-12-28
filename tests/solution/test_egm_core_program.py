"""A plain EGM period publishes one native dense core program.

The one-row kernel has no product axis to stream over and reads its continuation
from the child's carry alone, so its single program `main` is deliberately dense
and declares no target value access. The graph is the kernel's sole core
authority: the runtime call builds its arguments through the declared builder,
the builder refuses a law of motion that cannot be inverted, the value and the
carry are born in their planned placement, and a replay lowers the same program.
"""

import functools
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import jax
import numpy as np
import pytest

import lcm
from _lcm.egm.carry import EGMCarry
from _lcm.execution.core_program import (
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreProgram,
    CoreProgramGraphAware,
    ProgramScope,
    SolveBuildContext,
    core_program_graph,
    materialize_core_program,
)
from _lcm.execution.output_layout import VALUE, StateAxesLeading
from _lcm.solution import period_replay
from _lcm.solution.contract import PeriodKernel
from _lcm.solution.egm import _EGMPeriodKernel
from _lcm.solution.period_replay import replay_period
from _lcm.typing import (
    ArgumentTree,
    FlatEdgeParams,
    FlatParams,
    FlatRegimeParams,
    ParamsLeaf,
    PytreeValue,
)
from lcm.exceptions import RegimeInitializationError
from lcm.solvers import EGM
from lcm.typing import UserFunction
from tests.conftest import assert_agrees_to_ulp
from tests.solution._nbegm_direct_oracle import OracleContext, ride_along_kernel
from tests.solution.test_egm_solver import _SAVINGS_GRID, _model, _params

_REGIME = "saving"
_PERIOD = 1
_LOGGER = logging.getLogger(__name__)


def _kernel() -> tuple[_EGMPeriodKernel, OracleContext]:
    """The EGM kernel of the middle active period and the inputs the solve gave it."""
    kernel, context = ride_along_kernel(
        model=_model(solver=EGM(savings_grid=_SAVINGS_GRID)),
        params=_params(),
        regime_name=_REGIME,
        period=_PERIOD,
    )
    assert isinstance(kernel, _EGMPeriodKernel)
    return kernel, context


def _build_context(context: OracleContext) -> CoreBuildContext:
    return SolveBuildContext(
        state_action_space=context["state_action_space"],
        next_regime_to_V_arr=context["next_regime_to_V_arr"],
        next_regime_to_continuation=context["next_regime_to_continuation"],
        flat_params=context["flat_params"],
        period=context["period"],
        ages=context["ages"],
    )


def test_the_graph_publishes_a_values_program_and_its_replay_alternative() -> None:
    """Only the program that also returns the consumption function serves replay."""
    kernel, _ = _kernel()
    graph = core_program_graph(kernel=kernel)

    assert {name: program.scope for name, program in graph.items()} == {
        "main": ProgramScope.VALUES_ONLY,
        "replay": ProgramScope.REPLAY,
    }
    for program in graph.values():
        assert program.disposition is CoreExecutionDisposition.PLANNED
        assert program.disposition_reason is None
        assert program.requirements.axes == ()
        assert {read.source.argument for read in program.requirements.value_reads} == {
            "next_liquid_grid",
            "next_value",
            "next_marginal",
        }


def test_main_publishes_the_value_and_a_one_row_carry() -> None:
    kernel, _ = _kernel()
    roles = core_program_graph(kernel=kernel)["main"].output_roles
    assert isinstance(roles, tuple)
    value_role, carry_roles = roles

    row = StateAxesLeading(state_names=())
    assert value_role is VALUE
    assert isinstance(carry_roles, EGMCarry)
    assert carry_roles.endog_grid == row
    assert carry_roles.value == row
    assert carry_roles.marginal_utility == row
    assert carry_roles.taste_shock_scale == StateAxesLeading(state_names=(), shape=())
    assert carry_roles.breakpoints is None
    assert carry_roles.policy is None


def test_the_runtime_call_hands_the_core_exactly_the_builders_arguments() -> None:
    kernel, context = _kernel()
    program = core_program_graph(kernel=kernel)["main"]
    materialized = materialize_core_program(
        program=program, context=_build_context(context)
    )
    received: list[Mapping[str, ArgumentTree]] = []

    def recording_core(**kwargs: ArgumentTree) -> PytreeValue:
        received.append(kwargs)
        return program.function(**kwargs)

    kernel(
        compiled_cores=frozendict({"main": recording_core}), **context, logger=_LOGGER
    )

    assert len(received) == 1
    assert set(received[0]) == set(materialized.arguments)
    for name, expected in materialized.arguments.items():
        np.testing.assert_array_equal(
            np.asarray(received[0][name]), np.asarray(expected), err_msg=name
        )


def test_the_builder_refuses_a_law_falling_in_savings() -> None:
    kernel, context = _kernel()
    flat_params = _flat_params(
        {
            regime: {
                name: (
                    jax.numpy.asarray(-1.5) if name.endswith("return_liquid") else value
                )
                for name, value in regime_params.items()
            }
            for regime, regime_params in context["flat_params"].items()
        }
    )
    assert any(name.endswith("return_liquid") for name in flat_params[_REGIME]), (
        "the fixture carries no liquid return to flip; test is inert"
    )

    with pytest.raises(RegimeInitializationError, match="falls as savings rise"):
        materialize_core_program(
            program=core_program_graph(kernel=kernel)["main"],
            context=_build_context({**context, "flat_params": flat_params}),
        )


def test_with_fixed_params_rebinds_the_program_and_its_builder() -> None:
    kernel, context = _kernel()
    program = core_program_graph(kernel=kernel)["main"]
    fixed = frozendict({_REGIME: frozendict({"crra": jax.numpy.asarray(2.0)})})

    bound = kernel.with_fixed_params(fixed_flat_params=fixed)
    bound_program = core_program_graph(kernel=bound)["main"]

    function = bound_program.function
    assert isinstance(function, functools.partial)
    assert isinstance(program.function, functools.partial)
    assert function.func is program.function.func
    assert (
        function.keywords["_member_axis_core"]
        is program.function.keywords["_member_axis_core"]
    )
    assert function.keywords["crra"] == 2.0
    assert bound_program.argument_builder is not program.argument_builder
    free_arguments = materialize_core_program(
        program=bound_program,
        context=_build_context(
            {
                **context,
                "flat_params": _flat_params(
                    {
                        regime: {
                            name: value
                            for name, value in regime_params.items()
                            if name != "crra"
                        }
                        for regime, regime_params in context["flat_params"].items()
                    }
                ),
            }
        ),
    ).arguments
    assert "crra" not in free_arguments
    assert kernel.with_fixed_params(fixed_flat_params=frozendict({})) is kernel


def _flat_params(
    tree: Mapping[str, Mapping[str, ParamsLeaf | FlatRegimeParams]],
) -> FlatParams:
    """Freeze edited per-namespace params into the engine's read-only layout."""
    frozen: dict[str, FlatRegimeParams | FlatEdgeParams] = {}
    for namespace, params in tree.items():
        if namespace == "edges":
            edges: dict[str, FlatRegimeParams] = {}
            for name, value in params.items():
                assert isinstance(value, frozendict)
                edges[name] = value
            frozen[namespace] = frozendict(edges)
        else:
            leaves: dict[str, ParamsLeaf] = {}
            for name, value in params.items():
                assert not isinstance(value, frozendict)
                leaves[name] = value
            frozen[namespace] = frozendict(leaves)
    return frozendict(frozen)


def test_a_replay_lowers_the_program_the_solve_ran(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LCM_CAPTURE_PERIOD", f"{_REGIME}@{_PERIOD}")
    monkeypatch.setenv("LCM_CAPTURE_DIR", str(tmp_path))
    solution = _model(solver=EGM(savings_grid=_SAVINGS_GRID)).solve(
        params=_params(), log_level="off"
    )
    dispositions: list[CoreExecutionDisposition] = []
    real_graph = period_replay.core_program_graph

    def record_graph(
        *, kernel: PeriodKernel | CoreProgramGraphAware
    ) -> frozendict[str, CoreProgram]:
        graph = real_graph(kernel=kernel)
        dispositions.extend(program.disposition for program in graph.values())
        return graph

    monkeypatch.setattr(period_replay, "core_program_graph", record_graph)
    replay = replay_period(directory=tmp_path / f"{_REGIME}@{_PERIOD}")

    assert set(dispositions) == {CoreExecutionDisposition.PLANNED}
    assert_agrees_to_ulp(
        got=np.asarray(replay.output.value),
        expected=np.asarray(solution.values[_PERIOD][_REGIME]),
        n_ulp=1,
    )


def test_the_kernel_runs_under_jit_from_its_declared_program() -> None:
    """The declared program, jitted on the builder's arguments, is the period solve."""
    kernel, context = _kernel()
    program = core_program_graph(kernel=kernel)["main"]
    materialized = materialize_core_program(
        program=program, context=_build_context(context)
    )

    value, carry = jax.jit(materialized.function)(**materialized.arguments)
    output = kernel(
        compiled_cores=frozendict({"main": materialized.function}),
        **context,
        logger=_LOGGER,
    )

    np.testing.assert_array_equal(np.asarray(value), np.asarray(output.value))
    for got, expected in zip(
        jax.tree.leaves(carry),
        jax.tree.leaves(next(iter(output.continuations.values()))),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


def _single_liquid_nbegm_graph() -> Mapping[str, CoreProgram]:
    """The graph NB-EGM builds for a regime whose only ride axis is liquid."""
    from tests.test_nbegm_constraint_validation import (  # noqa: PLC0415
        _build_smooth_model,
        _smooth_params,
    )

    declaration = cast("UserFunction", lcm.ref("liquid") >= 4.0)
    model = _build_smooth_model(constraints={"asset_test": declaration})
    kernel, _ = ride_along_kernel(
        model=model, params=_smooth_params(asset_limit=None), regime_name="alive"
    )
    return core_program_graph(kernel=kernel)


def test_a_single_liquid_nbegm_kernel_declares_its_feasibility_breakpoints() -> None:
    """The one-row kernel NB-EGM builds for a single liquid axis publishes the same
    graph, with a breakpoints row for the feasibility boundaries its carry carries."""
    graph = _single_liquid_nbegm_graph()

    assert tuple(graph) == ("main",)
    assert graph["main"].disposition_reason is None
    roles = graph["main"].output_roles
    assert isinstance(roles, tuple)
    _, carry_roles = roles
    assert isinstance(carry_roles, EGMCarry)
    assert carry_roles.breakpoints == StateAxesLeading(state_names=())
    assert carry_roles.policy is None


def test_a_single_liquid_nbegm_kernel_declares_the_rows_its_arguments_carry() -> None:
    """The dense NB-EGM route pairs carry row to argument exactly as plain EGM does."""
    program = _single_liquid_nbegm_graph()["main"]

    assert {
        (read.target.leaf_path, read.source.argument)
        for read in program.requirements.value_reads
    } == {
        (("endog_grid",), "next_liquid_grid"),
        (("value",), "next_value"),
        (("marginal_utility",), "next_marginal"),
    }
