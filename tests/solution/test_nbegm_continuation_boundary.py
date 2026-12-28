"""NB-EGM plain continuation boundaries preserve their supported return contract."""

from dataclasses import replace
from functools import partial
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

import _lcm.solution.nbegm as nbegm_consumer
from _lcm.egm import continuation as continuation_module
from _lcm.egm.carry import EGMCarry
from _lcm.egm.continuation import ContinuationPlan, _BoundContinuation
from _lcm.solution.feasibility import BoundedResult, QueryInputStatus
from _lcm.solution.nbegm import (
    _interval_rows,
    _NBEGMCellContinuation,
    _NBEGMContinuationRows,
    _NBEGMRideAlongStatics,
    _NBEGMScheduleSpec,
)
from _lcm.typing import EconFunctionArg, EconFunctionKwargs
from lcm.typing import FloatND, RegimeName, ScalarFloat, StateName


def _probabilities(
    *_args: EconFunctionArg,
    **_kwargs: EconFunctionArg,
) -> frozendict[RegimeName, FloatND]:
    return frozendict({"child": jnp.asarray(1.0)})


def _resources(*, liquid: FloatND) -> FloatND:
    return liquid


def _utility(*, consumption: FloatND) -> FloatND:
    return consumption


def _continuation(*, bounded: bool) -> _BoundContinuation:
    """Bind the actual shared aggregator to one explicit linear child read."""

    def child(
        savings: ScalarFloat,
    ) -> (
        tuple[ScalarFloat, ScalarFloat] | BoundedResult[tuple[ScalarFloat, ScalarFloat]]
    ):
        pair = (2.0 * savings + 5.0, jnp.asarray(2.0))
        if not bounded:
            return pair
        return BoundedResult(
            output=pair,
            bound_status=(),
            query_status=(
                QueryInputStatus(
                    jnp.asarray(a=True), jnp.asarray(a=False), jnp.asarray(a=False)
                ),
            ),
        )

    plan = ContinuationPlan(
        stateful_targets=("child",),
        scalar_targets=(),
        child_reads=frozendict({}),
        compute_regime_transition_probs=_probabilities,
        post_decision_name="savings",
        query_targets=("child",) if bounded else (),
    )
    return _BoundContinuation(
        plan=plan,
        regime_transition_probs=frozendict({"child": jnp.asarray(1.0)}),
        risk_aversion=None,
        child_readers=frozendict({"child": child}),
        next_regime_to_continuation=frozendict({}),
        dtype=jnp.asarray(1.0).dtype,
    )


def test_interval_readers_keep_immutable_pools() -> None:
    cell = _cell(continuation=_continuation(bounded=False))
    cell = replace(
        cell,
        statics=replace(cell.statics, continuation_reads_liquid=True, interval_width=1),
    )
    reader = cell(())
    assert isinstance(reader, nbegm_consumer._NBEGMIntervalContinuation)
    assert isinstance(reader.bind, partial)
    assert isinstance(reader.bind.keywords["base_pool"], frozendict)
    block = reader.bind(
        action_binding=frozendict({"action": jnp.asarray(1, dtype=jnp.int32)})
    )
    rows = block.interval_rows
    assert isinstance(rows, partial)
    assert isinstance(rows.keywords["combo_pool"], frozendict)
    assert rows.keywords["combo_pool"]["action"] == 1


def _cell(*, continuation: _BoundContinuation) -> _NBEGMCellContinuation:
    """Build a single plain ride cell using the actual immutable NB records."""
    statics = _NBEGMRideAlongStatics(
        sources=(),
        jump_flags_arr=jnp.asarray([], dtype=bool),
        n_jumps=0,
        publish_jump_topology=False,
        has_jump=False,
        static_jump_positions=(),
        dynamic_jumps=False,
        liquid_name="liquid",
        ride_names=(),
        state_names=("liquid",),
        continuation_reads_liquid=False,
        interval_width=0,
        branch_width=0,
        stochastic_node_width=None,
        consumption_action_name="consumption",
        utility_param_names=(),
        utility_state_names=(),
        coh_state_names=(),
        discount_param_names=(),
        discount_state_names=(),
        discount_action_names=(),
        n_intervals=1,
        n_savings=3,
        envelope_arithmetic="ordinary",
        cell_width=0,
        n_action_branches=0,
        discrete_action_names=(),
        discrete_action_codes=(),
    )
    schedule = _NBEGMScheduleSpec(
        coh_of_liquid_dag=_resources,
        coh_param_names=(),
        utility_dag=_utility,
        consumption_action_name="consumption",
        liquid_state_name="liquid",
        ride_along_state_names=(),
        liquid_axis_pos=0,
        threshold_param_names=(),
        breakpoint_kinds=(),
        equality_owners=(),
    )
    return _NBEGMCellContinuation(
        kwargs=frozendict({"liquid": jnp.asarray([1.0, 2.0, 3.0])}),
        carry=frozendict({}),
        comap_bindings=frozendict({}),
        savings_grid=jnp.asarray([1.0, 2.0, 3.0]),
        continuation_plan=continuation.plan,
        statics=statics,
        regime_name="parent",
        cliff_candidates=False,
        schedule_spec=schedule,
    )


@pytest.mark.parametrize("boundary", ["cell", "interval"])
@pytest.mark.parametrize("bounded", [False, True])
def test_nbegm_boundary_folds_installed_query_status_over_savings_rows(
    *,
    boundary: Literal["cell", "interval"],
    bounded: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep concrete rows and fold an installed child's query status over them."""
    continuation = _continuation(bounded=bounded)
    specimen = continuation(jnp.asarray(1.0))
    if bounded:
        assert isinstance(specimen, BoundedResult)
        assert specimen.query_status is not None
        np.testing.assert_array_equal(specimen.query_status, [[True, False, False]])
        np.testing.assert_array_equal(specimen.output, [7.0, 2.0])
    else:
        assert not isinstance(specimen, BoundedResult)
        np.testing.assert_array_equal(specimen, [7.0, 2.0])

    def bind_fixed_continuation(
        *,
        plan: ContinuationPlan,
        combo_pool: EconFunctionKwargs,
        next_regime_to_continuation: frozendict[RegimeName, EGMCarry],
        dtype: DTypeLike,
        stochastic_node_width: int | None,
        co_map_state_names: tuple[StateName, ...],
    ) -> _BoundContinuation:
        del (
            plan,
            combo_pool,
            next_regime_to_continuation,
            dtype,
            stochastic_node_width,
            co_map_state_names,
        )
        return continuation

    # Isolate only the factory seam: real NB consumers vmap the real aggregator,
    # which publishes the genuine registered BoundedResult and mandatory status.
    # Patch the consumer first: it imports `bind_continuation` lazily, and the
    # patch's own read resolves that import. Resolved after the provider were
    # patched, it would bind the stub, which undoing the patch then restores.
    monkeypatch.setattr(nbegm_consumer, "bind_continuation", bind_fixed_continuation)
    monkeypatch.setattr(
        continuation_module, "bind_continuation", bind_fixed_continuation
    )
    cell = _cell(continuation=continuation)
    assert isinstance(cell.param_pool, frozendict)

    def read_rows() -> _NBEGMContinuationRows:
        if boundary == "cell":
            return cell._cell_rows_for_pool(combo_pool=frozendict())
        return _interval_rows(
            (jnp.asarray(0.0),),
            combo_pool=frozendict(),
            liquid_name="liquid",
            continuation_plan=continuation.plan,
            carry=frozendict({}),
            dtype=jnp.asarray(1.0).dtype,
            stochastic_node_width=None,
            co_map_names=(),
            savings_grid=cell.savings_grid,
        )

    rows = read_rows()
    if bounded:
        assert isinstance(rows, BoundedResult)
        np.testing.assert_array_equal(rows.query_status, [[True, False, False]])
        rows = rows.output
    else:
        assert not isinstance(rows, BoundedResult)
    np.testing.assert_array_equal(rows[0], [7.0, 9.0, 11.0])
    np.testing.assert_array_equal(rows[1], [2.0, 2.0, 2.0])


@pytest.mark.parametrize("entered_extent", [2, 3])
def test_nbegm_co_map_slices_each_child_by_remaining_state_name(
    entered_extent: int,
) -> None:
    """Map a then c, leaving b intact even when all three axes have size two."""
    read = continuation_module._ChildRead(
        next_state_func=_probabilities,
        next_state_key="next_liquid",
        euler_state_func=_probabilities,
        euler_state_name="liquid",
        has_taste_shocks=False,
        resources_func=_resources,
        resources_arg_names=frozenset({"liquid"}),
        resources_param_names=frozenset(),
        age_values=jnp.arange(2, dtype=jnp.int32),
        steps_ahead=1,
        resources_is_simple=True,
        discrete_state_names=("b", "a", "c"),
        stochastic_flags=(False, False, False),
        stochastic_state_names=(),
        stochastic_node_values=(),
        process_node_funcs=(),
        weight_keys=(),
        weights_func=None,
        passive_state_names=(),
        passive_grids=(),
        row_arg_names=(),
        row_values=(),
        row_block_shape=(),
        n_outer_candidates=0,
    )
    plan = replace(
        _continuation(bounded=False).plan,
        stateful_targets=("child", "other"),
        child_reads=frozendict(
            {
                "child": read,
                "other": replace(
                    read, discrete_state_names=("c",), stochastic_flags=(False,)
                ),
            }
        ),
    )
    values = jnp.arange(entered_extent * 4.0).reshape(entered_extent, 2, 2, 1)
    child = EGMCarry(
        endog_grid=jnp.zeros_like(values),
        value=values,
        marginal_utility=jnp.ones_like(values),
        taste_shock_scale=jnp.asarray(0.0),
    )
    other = EGMCarry(
        endog_grid=jnp.zeros((2, 1)),
        value=jnp.asarray([[5.0], [6.0]]),
        marginal_utility=jnp.ones((2, 1)),
        taste_shock_scale=jnp.asarray(0.0),
    )

    def rows(
        *,
        carry: frozendict[RegimeName, EGMCarry],
        comap_bindings: EconFunctionKwargs,
    ) -> tuple[FloatND, ...]:
        del comap_bindings
        return carry["child"].value[None, :, 0], carry["other"].value

    result = nbegm_consumer._solve_nbegm_over_co_map(
        kwargs=frozendict(
            {"a": jnp.arange(2, dtype=jnp.int32), "c": jnp.arange(2, dtype=jnp.int32)}
        ),
        carry=frozendict({"child": child, "other": other}),
        continuation_plan=plan,
        co_map_names=("a", "c"),
        solve_inner=rows,
    )
    assert isinstance(result, tuple)
    expected = [
        [4 * b + 2 * a + c for b in range(entered_extent)]
        for a in range(2)
        for c in range(2)
    ]
    np.testing.assert_array_equal(result[0], expected)
    np.testing.assert_array_equal(result[1], [5, 6, 5, 6])
