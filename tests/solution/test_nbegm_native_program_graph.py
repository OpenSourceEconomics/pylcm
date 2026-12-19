"""A ride-along NB-EGM period publishes one native core-program graph.

The graph is the kernel's sole core authority. `main` solves the period for a
values-only retention and publishes the value array and the carry; `replay` is the
same tile-local body and additionally publishes the consumption policy and, for a
discrete ride action, the conditional branch banks. The engine dispatches exactly one
of them per solve, chosen by the result retention.
"""

import functools
from collections.abc import Callable, Mapping
from typing import TypedDict, Unpack

import jax
import numpy as np

from _lcm.egm.carry import EGMCarry
from _lcm.egm.published_policy import NBEGMGridPolicy
from _lcm.execution.core_program import (
    CoreBuildContext,
    CoreExecutionDisposition,
    ProgramScope,
    SolveBuildContext,
    core_program_graph,
    materialize_core_program,
)
from _lcm.execution.output_layout import VALUE, OutputRoleTree, StateAxesLeading
from _lcm.execution.value_transfer import ValueArtifactKind, ValueInputChannel
from _lcm.solution.nbegm import _RideAlongNBEGMPeriodKernel
from _lcm.typing import PytreeValue
from lcm import ExecutionConfig
from lcm.solver_api import SIMULATION_POLICY
from lcm.solvers import CELL_AXIS
from lcm.typing import StateName
from tests.solution._nbegm_direct_oracle import OracleContext, ride_along_kernel
from tests.test_models import (
    nbegm_jump_ride_along_toy,
    nbegm_ride_along_toy,
    nbegm_ride_discrete_toy,
)
from tests.test_models.nbegm_common import NBEGMKwargs


class _SmallSizes(TypedDict):
    n_liquid: int
    n_savings: int


class _SmoothOverrides(TypedDict, total=False):
    per_kind_discount: bool
    per_kind_crra: bool
    n_consumption: int
    liquid_max: float
    savings_max: float
    nbegm_overrides: NBEGMKwargs | None
    distributed_kind: bool
    execution_config: ExecutionConfig


_SMALL: _SmallSizes = {"n_liquid": 12, "n_savings": 16}


def _smooth_kernel(
    **overrides: Unpack[_SmoothOverrides],
) -> tuple[_RideAlongNBEGMPeriodKernel, OracleContext]:
    model = nbegm_ride_along_toy.build_model(
        variant="nbegm", n_periods=3, **_SMALL, **overrides
    )
    kernel, context = ride_along_kernel(
        model=model,
        params=nbegm_ride_along_toy.build_params(),
    )
    assert isinstance(kernel, _RideAlongNBEGMPeriodKernel)
    return kernel, context


def _discrete_kernel() -> tuple[_RideAlongNBEGMPeriodKernel, OracleContext]:
    model = nbegm_ride_discrete_toy.build_model(
        variant="nbegm", n_periods=3, n_liquid=12, n_savings=16, n_consumption=24
    )
    kernel, context = ride_along_kernel(
        model=model,
        params=nbegm_ride_discrete_toy.build_params(),
    )
    assert isinstance(kernel, _RideAlongNBEGMPeriodKernel)
    return kernel, context


def _jump_kernel() -> tuple[_RideAlongNBEGMPeriodKernel, OracleContext]:
    model = nbegm_jump_ride_along_toy.build_model(
        variant="nbegm", n_periods=4, **_SMALL
    )
    kernel, context = ride_along_kernel(
        model=model, params=nbegm_jump_ride_along_toy.build_params()
    )
    assert isinstance(kernel, _RideAlongNBEGMPeriodKernel)
    return kernel, context


def _value_state_order(kernel: _RideAlongNBEGMPeriodKernel) -> tuple[StateName, ...]:
    """The published value array's state order: ride axes with liquid at its slot."""
    spec = kernel.schedule_spec
    order = list(spec.ride_along_state_names)
    order.insert(spec.liquid_axis_pos, spec.liquid_state_name)
    return tuple(order)


def _roles(
    *, kernel: _RideAlongNBEGMPeriodKernel, name: str
) -> tuple[OutputRoleTree, ...]:
    """The named program's output-role tuple."""
    roles = core_program_graph(kernel=kernel)[name].output_roles
    assert isinstance(roles, tuple)
    return roles


def _build_context(context: OracleContext) -> CoreBuildContext:
    return SolveBuildContext(
        state_action_space=context["state_action_space"],
        next_regime_to_V_arr=context["next_regime_to_V_arr"],
        next_regime_to_continuation=context["next_regime_to_continuation"],
        flat_params=context["flat_params"],
        period=context["period"],
        ages=context["ages"],
    )


def _run(
    *, kernel: _RideAlongNBEGMPeriodKernel, context: OracleContext, name: str
) -> tuple[PytreeValue, ...]:
    program = core_program_graph(kernel=kernel)[name]
    materialized = materialize_core_program(
        program=program, context=_build_context(context)
    )
    return tuple(jax.jit(materialized.function)(**materialized.arguments))


def test_the_graph_publishes_exactly_a_values_only_main_and_a_replay_program() -> None:
    kernel, _ = _smooth_kernel()
    graph = core_program_graph(kernel=kernel)

    assert graph.keys() == {"main", "replay"}
    assert graph["main"].scope is ProgramScope.VALUES_ONLY
    assert graph["replay"].scope is ProgramScope.REPLAY
    assert graph["replay"].retained_artifact_keys == (SIMULATION_POLICY,)
    assert graph["replay"].retained_artifact_payload_types == {
        SIMULATION_POLICY: NBEGMGridPolicy
    }
    assert graph["replay"].replaces_program == "main"
    for name, program in graph.items():
        assert program.disposition is CoreExecutionDisposition.PLANNED
        assert program.disposition_reason is None
        assert program.requirements.axis_names == (CELL_AXIS,)
        # Each program declares one read per published leaf of a reachable
        # target's carry, so the transfer plan places every carry on the
        # reading regime's devices.
        reads = program.requirements.value_reads
        assert reads
        assert {read.target.kind for read in reads} == {
            ValueArtifactKind.CONTINUATION_LEAF
        }
        assert {read.source.channel for read in reads} == {
            ValueInputChannel.CONTINUATION_LEAF
        }
        assert {read.source.core_key for read in reads} == {name}
        assert len({read.target for read in reads}) == len(reads)


def _carry_role_leaves(roles: EGMCarry) -> dict[str, StateAxesLeading | None]:
    fields = {
        "endog_grid": roles.endog_grid,
        "value": roles.value,
        "marginal_utility": roles.marginal_utility,
        "taste_shock_scale": roles.taste_shock_scale,
        "breakpoints": roles.breakpoints,
        "policy": roles.policy,
    }
    leaves: dict[str, StateAxesLeading | None] = {}
    for name, value in fields.items():
        assert value is None or isinstance(value, StateAxesLeading)
        leaves[name] = value
    return leaves


def test_main_publishes_the_value_and_a_ride_axes_leading_carry() -> None:
    kernel, _ = _smooth_kernel()
    value_role, carry_roles = _roles(kernel=kernel, name="main")

    ride = StateAxesLeading(state_names=("kind",))
    assert value_role is VALUE
    assert isinstance(carry_roles, EGMCarry)
    assert _carry_role_leaves(carry_roles) == {
        "endog_grid": ride,
        "value": ride,
        "marginal_utility": ride,
        "taste_shock_scale": StateAxesLeading(state_names=(), shape=()),
        "breakpoints": None,
        "policy": ride,
    }


def test_a_jump_schedule_carries_breakpoints_and_no_policy_rows() -> None:
    kernel, _ = _jump_kernel()
    _, carry_roles = _roles(kernel=kernel, name="main")
    assert isinstance(carry_roles, EGMCarry)

    ride = StateAxesLeading(state_names=("kind",))
    assert carry_roles.breakpoints == ride
    assert carry_roles.policy is None


def test_replay_adds_the_policy_on_the_value_layout() -> None:
    kernel, _ = _smooth_kernel()

    main_roles = _roles(kernel=kernel, name="main")
    replay_roles = _roles(kernel=kernel, name="replay")
    assert replay_roles[:2] == main_roles
    assert replay_roles[2:] == (
        StateAxesLeading(state_names=_value_state_order(kernel)),
    )


def test_replay_adds_the_branch_banks_for_a_discrete_ride_action() -> None:
    kernel, _ = _discrete_kernel()
    replay_roles = _roles(kernel=kernel, name="replay")

    state_order = _value_state_order(kernel)
    bank = StateAxesLeading(state_names=state_order, n_free_leading_axes=1)
    assert replay_roles[2:] == (
        StateAxesLeading(state_names=state_order),
        bank,
        bank,
    )


def test_the_builder_omits_target_values_and_filters_the_carry() -> None:
    kernel, context = _smooth_kernel()
    materialized = materialize_core_program(
        program=core_program_graph(kernel=kernel)["main"],
        context=_build_context(context),
    )

    assert "next_regime_to_V_arr" not in materialized.arguments
    carry = materialized.arguments["next_regime_to_continuation"]
    assert isinstance(carry, Mapping)
    assert set(carry) == set(kernel.stateful_targets)


def _bindings(
    function: Callable[..., PytreeValue],
) -> tuple[Callable[..., PytreeValue], tuple[object, ...], dict[str, object]]:  # noqa: PAN001 - a partial binds values of any type
    """The callable `function` finally calls and every argument its partials bind."""
    args: tuple[object, ...] = ()  # noqa: PAN001 - a partial binds values of any type
    keywords: dict[str, object] = {}  # noqa: PAN001 - a partial binds values of any type
    while isinstance(function, functools.partial):
        args = (*function.args, *args)
        keywords = {**function.keywords, **keywords}
        function = function.func
    return function, args, keywords


def _fixed_keywords(function: Callable[..., PytreeValue]) -> dict[str, object]:  # noqa: PAN001 - a partial binds values of any type
    """The keywords `function` binds besides those of its member-axis wrapper."""
    return {
        key: value
        for key, value in _bindings(function)[2].items()
        if not key.startswith("_member_axis_")
    }


def test_with_fixed_params_rebinds_both_programs() -> None:
    kernel, _ = _smooth_kernel()
    graph = core_program_graph(kernel=kernel)
    fixed = frozendict(
        {kernel.regime_name: frozendict({"beta": jax.numpy.asarray(0.9)})}
    )

    bound = kernel.with_fixed_params(fixed_flat_params=fixed)
    bound_graph = core_program_graph(kernel=bound)

    for name, program in graph.items():
        function = bound_graph[name].function
        bound_core, bound_args, bound_keywords = _bindings(function)
        core, args, keywords = _bindings(program.function)
        assert isinstance(function, functools.partial)
        assert bound_core is core
        assert bound_args == args
        assert all(bound_keywords[key] is value for key, value in keywords.items())
        assert bound_keywords["beta"] == 0.9
    assert _fixed_keywords(bound_graph["main"].function) == _fixed_keywords(
        bound_graph["replay"].function
    )
    assert kernel.with_fixed_params(fixed_flat_params=frozendict({})) is kernel


def test_main_and_replay_publish_the_same_value_and_carry() -> None:
    kernel, context = _smooth_kernel()
    main_value, main_carry = _run(kernel=kernel, context=context, name="main")
    replay_value, replay_carry, _policy = _run(
        kernel=kernel, context=context, name="replay"
    )

    assert not np.isnan(np.asarray(main_value)).any()
    np.testing.assert_array_equal(np.asarray(main_value), np.asarray(replay_value))
    for main_leaf, replay_leaf in zip(
        jax.tree.leaves(main_carry), jax.tree.leaves(replay_carry), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(main_leaf), np.asarray(replay_leaf))
