import dataclasses
import functools
from collections.abc import Callable, Hashable, Mapping
from types import SimpleNamespace
from typing import Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae

from _lcm.current_iid import CurrentIIDPlan
from _lcm.engine import Regime, StateActionSpace, placed_devices_for_ids
from _lcm.execution.core_program import (
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    ResolvedCoreProgram,
)
from _lcm.execution.execution_plan import ResolvedExecution
from _lcm.execution.output_layout import VALUE, PlannedCore, resolve_output_layout
from _lcm.execution.value_transfer import (
    ResolvedValueTransfer,
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
    ValueTransferKind,
)
from _lcm.grids import Grid
from _lcm.post_decision_bound import PostDecisionBoundSpec
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.reachability import PhaseReachability
from _lcm.regime_building.max_Q_over_a import get_max_Q_over_a
from _lcm.regime_building.ndimage import map_coordinates
from _lcm.solution.backward_induction import (
    ExecutableCache,
    _apply_transfer_marks,
    _CoreCandidate,
    _count_triples_per_lowering_key,
    _drain_V_arr_shards,
    _group_cores_by_regime_period,
    _transfer_consumer_counts,
    _uncompiled,
    solve,
)
from _lcm.solution.contract import PeriodKernel, values_not_on_disk
from _lcm.solution.grid_search import (
    _GridSearchArgumentBuilder,
    _GridSearchPeriodKernel,
)
from _lcm.transition_plans import TargetTransitionPlans
from _lcm.typing import (
    FlatRegimeParams,
    MaxQOverAFunction,
    QAndFArg,
    StateOrActionName,
)
from _lcm.utils.logging import get_logger
from lcm.ages import AgeGrid
from lcm.exceptions import ExecutionPlanningError
from lcm.solver_api import ArtifactAuthority, ArtifactKey
from lcm.typing import BoolND, Float1D, FloatND, IntND, RegimeName
from tests.single_member import SELF, SELF_PARETO_WEIGHTS, with_member_axis
from tests.solution._period_lifetime import (
    observe_period_lifetimes,
    shared_view_model,
    unread_pair_model,
)


@dataclasses.dataclass(frozen=True)
class MockSolutionPhase:
    """Mock SolutionPhase with only the attributes solve() reads."""

    period_kernels: frozendict[int, PeriodKernel]
    _base_state_action_space: StateActionSpace
    grids: frozendict[StateOrActionName, Grid]
    state_names: tuple[StateOrActionName, ...]
    """Solve-phase state names, mirroring the real `SolutionPhase` property.

    Sizes the stored value function, so it must name exactly the states of the
    `StateActionSpace` this mock hands out — a mock that claims axes the space
    does not carry makes the V topology and the rank rule disagree.
    """
    current_iid_plans: frozendict[int, CurrentIIDPlan | None] = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    sharded_state_names: frozenset[StateOrActionName] = frozenset()
    """These dense fixture state axes have no declared device sharding."""
    transition_plans: TargetTransitionPlans = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    """No sharded state, so no transition law is read for a moving shard read."""
    action_partitions: int = 1
    """No regime's actions are shared over devices."""
    compute_intermediates: dict[
        int, Callable[..., Mapping[str, FloatND | Mapping[RegimeName, FloatND]]]
    ] = dataclasses.field(default_factory=dict)
    artifact_authorities: frozendict[ArtifactKey, ArtifactAuthority] = (
        dataclasses.field(default_factory=lambda: frozendict({}))
    )
    continuation_template: None = None
    continuation_spec: None = None
    post_decision_bounds: tuple[PostDecisionBoundSpec, ...] = ()
    query_input_authorities: None = None
    period_state_axes: (
        frozendict[int, frozendict[StateOrActionName, Float1D]] | None
    ) = None
    reachability: PhaseReachability = dataclasses.field(
        default_factory=lambda: _single_regime_reachability(n_periods=2)
    )
    """The solve-phase regime graph; one regime, reachable from itself."""
    submesh_device_ids: tuple[int, ...] = ()
    """No placement, so the mock regime's nodes run on every visible device."""

    def placed_devices(self) -> tuple[jax.Device, ...]:
        """Return the devices this mock regime's nodes run on."""
        return placed_devices_for_ids(submesh_device_ids=self.submesh_device_ids)

    @property
    def period_signatures(self) -> frozendict[int, tuple[str, int]]:
        """One signature per period: the mock builds a kernel per period."""
        return frozendict({period: ("mock", period) for period in self.period_kernels})

    @property
    def solver_period_group_keys(self) -> frozendict[int, Hashable]:
        """No solver-side grouping; the per-period signature decides alone."""
        return frozendict({})

    def state_action_space(
        self,
        *,
        regime_params: FlatRegimeParams,
        process_grid_resolver: ProcessGridResolver | None = None,
    ) -> StateActionSpace:
        del regime_params, process_grid_resolver
        return self._base_state_action_space


def _single_regime_reachability(*, n_periods: int) -> PhaseReachability:
    """The regime graph of a model whose only regime is `default`."""
    return PhaseReachability(
        regime_names_by_id=("default",),
        n_steps=n_periods,
        active_regimes_by_period=tuple(
            frozenset({"default"}) for _period in range(n_periods)
        ),
        candidate_targets_by_source=frozendict({"default": ("default",)}),
        targets_by_period=tuple(
            frozendict({"default": ("default",)}) for _period in range(n_periods - 1)
        ),
    )


def _grid_search_period_kernels(
    *, max_Q_over_a: dict[int, MaxQOverAFunction], regime_name: RegimeName
) -> frozendict[int, PeriodKernel]:
    """Wrap hand-written dense cores in native GridSearch program graphs.

    The regime is its own period target at every period but the last.
    """
    last_period = max(max_Q_over_a)
    return frozendict(
        {
            period: _GridSearchPeriodKernel(
                _core_programs=frozendict(
                    {
                        "main": CoreProgram(
                            name="main",
                            function=_value_only(core),
                            argument_builder=_GridSearchArgumentBuilder(
                                regime_name=regime_name,
                                target_regimes=()
                                if period == last_period
                                else (regime_name,),
                            ),
                            requirements=CoreExecutionRequirements(),
                            output_roles=VALUE,
                            disposition=CoreExecutionDisposition.DENSE,
                            disposition_reason="test_dense_fixture",
                        )
                    }
                )
            )
            for period, core in max_Q_over_a.items()
        }
    )


def _value_only(core: MaxQOverAFunction) -> Callable[..., FloatND]:
    """Publish the value alone of a reducer that also reports any feasibility."""

    @functools.wraps(core)
    def value(
        *,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        **kwargs: QAndFArg,
    ) -> FloatND:
        output = core(next_regime_to_V_arr=next_regime_to_V_arr, **kwargs)
        return cast("tuple[FloatND, BoolND]", output)[0]

    return value


class MockRegime(Regime):
    """Mock Regime with only the attributes required by solve().

    Inherits from `Regime` so `isinstance(x, Regime)` holds at
    the beartype-checked perimeter of `solve()`, but bypasses the dataclass
    `__init__` so tests can supply only the attributes `solve()` reads:
    - `solution`: a `MockSolutionPhase` with max_Q_over_a, grids, and the
      state-action space
    - `active_periods`: list of periods the regime is active
    - `simulation`: a namespace declaring no replay route, so the solve
      dispatches the values-only programs
    - `members`: the one member `"self"` of a single
    """

    def __init__(
        self,
        *,
        solution: MockSolutionPhase,
        active_periods: list[int],
    ) -> None:
        object.__setattr__(self, "solution", solution)
        object.__setattr__(self, "regime_id", 0)
        object.__setattr__(self, "active_periods", active_periods)
        object.__setattr__(self, "members", ("self",))
        object.__setattr__(
            self,
            "simulation",
            SimpleNamespace(
                egm_policy_read=None,
                external_replay_route=None,
            ),
        )


def test_memory_budget_requires_jit_before_backward_induction() -> None:
    """A device-memory budget needs compiler reports, which eager execution lacks."""
    with pytest.raises(ExecutionPlanningError, match="requires JIT compilation"):
        solve(
            program_fingerprint="test_backward_induction",
            flat_params=frozendict({}),
            ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
            regimes=frozendict({}),
            logger=get_logger(log_level="off"),
            enable_jit=False,
            execution=ResolvedExecution(
                device_ids=(0,),
                sharded_states=frozenset(),
                axis_widths=frozendict({}),
                device_memory_bytes=1,
            ),
        )


def test_drain_V_arr_shards_flattens_immutable_return_mappings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The solve barrier presents every immutable mapping leaf to JAX."""
    V_0 = jnp.asarray([1.0, 2.0])
    V_1 = jnp.asarray([3.0])
    drained: list[FloatND] = []

    def _record_drained_arrays(arrays: list[FloatND]) -> None:
        drained.extend(arrays)

    monkeypatch.setattr(
        "_lcm.solution.backward_induction.jax.block_until_ready",
        _record_drained_arrays,
    )

    _drain_V_arr_shards(
        solution=frozendict(
            {
                0: frozendict({"working": V_0}),
                1: frozendict({"retired": V_1}),
            }
        ),
    )

    assert [id(array) for array in drained] == [
        id(V_0),
        id(V_1),
    ]


def test_backward_induction() -> None:
    """`solve` runs backward induction over hand-written engine inputs.

    The inputs a model specification would normally produce -- flat params, a
    state-action space, and a per-period `Q_and_F` -- are written out literally
    here, so this doubles as a reference for what the regime-building pipeline
    has to hand `solve`.
    """
    flat_params = frozendict({"discount_factor": jnp.asarray(0.9)})

    state_action_space = StateActionSpace(
        continuous_action_names=("consumption",),
        discrete_actions=frozendict(
            {
                "labor_supply": jnp.array([0, 1]),
            }
        ),
        continuous_actions=frozendict(
            {
                "consumption": jnp.array([0, 1, 2, 3]),
            }
        ),
        states=frozendict(
            {
                # pick [0, 1, 2] such that no coordinate mapping is needed
                # lazy is like a type, it influences utility but is not affected
                # by actions
                "lazy": jnp.array([0, 1], dtype=jnp.int32),
                "wealth": jnp.array([0.0, 1.0, 2.0]),
            }
        ),
        state_and_discrete_action_names=("lazy", "labor_supply", "wealth"),
    )

    def _Q_and_F(
        *,
        consumption: FloatND,
        lazy: FloatND,
        wealth: FloatND,
        labor_supply: FloatND,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        period: IntND,  # noqa: ARG001
        age: FloatND,  # noqa: ARG001
        discount_factor: float = 0.9,
    ) -> tuple[FloatND, BoolND]:
        next_wealth = wealth + labor_supply - consumption
        next_lazy = lazy
        # Interpolate the period target's next-period V array at the next state,
        # in the single's member `"self"`.
        expected_V = map_coordinates(
            input=next_regime_to_V_arr["default"][..., 0],
            coordinates=jnp.array([next_wealth, next_lazy]),
        )

        U_arr = consumption - 0.2 * lazy * labor_supply
        F_arr = next_wealth >= 0

        Q_arr = U_arr + discount_factor * expected_V

        return Q_arr, F_arr

    def _terminal_Q_and_F(
        *,
        consumption: FloatND,
        lazy: FloatND,
        wealth: FloatND,
        labor_supply: FloatND,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],  # noqa: ARG001
        period: IntND,  # noqa: ARG001
        age: FloatND,  # noqa: ARG001
    ) -> tuple[FloatND, BoolND]:
        # The last period has no period target, so nothing is read from the
        # empty `next_regime_to_V_arr`.
        return (
            consumption - 0.2 * lazy * labor_supply,
            wealth + labor_supply - consumption >= 0,
        )

    max_Q_over_a = get_max_Q_over_a(
        Q_and_F=with_member_axis(_Q_and_F),
        action_names=("consumption", "labor_supply"),
        state_names=("lazy", "wealth"),
        batch_sizes=frozendict({"lazy": 0, "wealth": 0}),
        members=SELF,
        pareto_weights=SELF_PARETO_WEIGHTS,
    )
    terminal_max_Q_over_a = get_max_Q_over_a(
        Q_and_F=with_member_axis(_terminal_Q_and_F),
        action_names=("consumption", "labor_supply"),
        state_names=("lazy", "wealth"),
        batch_sizes=frozendict({"lazy": 0, "wealth": 0}),
        members=SELF,
        pareto_weights=SELF_PARETO_WEIGHTS,
    )

    regime = MockRegime(
        solution=MockSolutionPhase(
            period_kernels=_grid_search_period_kernels(
                max_Q_over_a={
                    0: cast("MaxQOverAFunction", max_Q_over_a),
                    1: cast("MaxQOverAFunction", terminal_max_Q_over_a),
                },
                regime_name="default",
            ),
            _base_state_action_space=state_action_space,
            grids=frozendict({}),
            state_names=("lazy", "wealth"),
        ),
        active_periods=[0, 1],
    )

    solution = solve(
        program_fingerprint="test_backward_induction",
        flat_params=frozendict({"default": flat_params}),
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regimes=frozendict({"default": regime}),
        logger=get_logger(log_level="debug"),
        enable_jit=False,
    )

    # The value functions are an immutable period -> regime -> array mapping.
    assert isinstance(solution.value_functions, frozendict)
    assert 0 in solution.value_functions
    assert 1 in solution.value_functions
    assert "default" in solution.value_functions[0]
    assert "default" in solution.value_functions[1]


def test_backward_induction_single_period_Qc_arr() -> None:
    state_action_space = StateActionSpace(
        continuous_action_names=("d",),
        discrete_actions=frozendict({}),
        continuous_actions=frozendict(
            {
                "d": jnp.arange(12.0),
            }
        ),
        states=frozendict(
            {
                "a": jnp.array([0, 1.0]),
                "b": jnp.array([2, 3.0]),
                "c": jnp.array([4, 5, 6]),
            }
        ),
        state_and_discrete_action_names=("a", "b", "c"),
    )

    def _Q_and_F(
        *,
        a: FloatND,
        c: FloatND,
        b: FloatND,
        d: FloatND,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],  # noqa: ARG001
        period: IntND,  # noqa: ARG001
        age: FloatND,  # noqa: ARG001
    ) -> tuple[FloatND, BoolND]:
        # `next_regime_to_V_arr` is part of the kernel signature; this Q ignores it.
        util = d
        feasib = d <= a + b + c
        return util, feasib

    max_Q_over_a = get_max_Q_over_a(
        Q_and_F=with_member_axis(_Q_and_F),
        action_names=("d",),
        state_names=("a", "b", "c"),
        batch_sizes=frozendict({"a": 0, "b": 0, "c": 0}),
        members=SELF,
        pareto_weights=SELF_PARETO_WEIGHTS,
    )

    expected = np.array([[[6.0, 7, 8], [7, 8, 9]], [[7, 8, 9], [8, 9, 10]]])

    # by setting max_Q_over_a to identity, we can test that the function
    # is correctly applied to the state_action_space

    regime = MockRegime(
        solution=MockSolutionPhase(
            period_kernels=_grid_search_period_kernels(
                max_Q_over_a={
                    0: cast("MaxQOverAFunction", max_Q_over_a),
                    1: cast("MaxQOverAFunction", max_Q_over_a),
                },
                regime_name="default",
            ),
            _base_state_action_space=state_action_space,
            grids=frozendict({}),
            state_names=("a", "b", "c"),
        ),
        active_periods=[0, 1],
    )

    got = solve(
        program_fingerprint="test_backward_induction",
        flat_params=frozendict({"default": frozendict({})}),
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regimes=frozendict({"default": regime}),
        logger=get_logger(log_level="debug"),
        enable_jit=False,
    )

    # `value_functions` is keyed by period, then by regime name.
    assert values_not_on_disk(got.value_functions)
    aaae(got.value_functions[0]["default"], expected[..., np.newaxis])


def _aligned_transfer() -> ResolvedValueTransfer:
    """One next-period regime-value read already in its required layout."""
    stored = jnp.arange(8, dtype=jnp.float32)
    assert jnp.isfinite(stored).all()
    return ResolvedValueTransfer(
        target=ValueArtifactAddress(
            kind=ValueArtifactKind.REGIME_VALUE, period=4, regime="retired"
        ),
        source=ValueConsumerAddress(
            source_period=3,
            source_regime="working",
            core_key="main",
            channel=ValueInputChannel.NEXT_REGIME_VALUE,
            path=("retired",),
        ),
        kind=ValueTransferKind.ALIGNED_LOCAL,
        stored_sharding=stored.sharding,
        source_sharding=stored.sharding,
        expected_shape=stored.shape,
        expected_dtype=stored.dtype,
    )


def _program(*, transfer: ResolvedValueTransfer) -> ResolvedCoreProgram:
    """One planned program whose single input is `transfer`."""
    return ResolvedCoreProgram(
        name="main",
        function=lambda: None,
        arguments=frozendict({}),
        static_kwargs=frozendict({}),
        requirements=CoreExecutionRequirements(),
        output_roles=None,
        disposition=CoreExecutionDisposition.PLANNED,
        donation_candidates=(),
        tile_widths=frozendict({}),
        specialization_key=("k",),
        input_transfer_plan=(transfer,),
    )


def _marks(*, marked: frozendict[_CoreCandidate, ResolvedCoreProgram]) -> list[bool]:
    """The reuse mark of every transfer in a marked program set, in plan order."""
    return [
        transfer.reused_by_several_consumers
        for resolved in marked.values()
        for transfer in resolved.input_transfer_plan
    ]


def _mark_reused_transfers(
    *, resolved_programs: frozendict[_CoreCandidate, ResolvedCoreProgram]
) -> frozendict[_CoreCandidate, ResolvedCoreProgram]:
    """Mark every transfer whose result more than one source core of a period reads.

    The two steps the solve loop runs over its resolved programs.
    """
    return _apply_transfer_marks(
        programs=resolved_programs,
        consumers=_transfer_consumer_counts(resolved_programs=resolved_programs),
    )


def test_two_width_candidates_of_one_core_are_one_consumer() -> None:
    """Alternative widths of one core read a transfer once, not twice."""
    program = _program(transfer=_aligned_transfer())
    triple = ("working", 3, "main")

    marked = _mark_reused_transfers(
        resolved_programs=frozendict(
            {
                (triple, frozendict({"consumption": 1})): program,
                (triple, frozendict({"consumption": 2})): program,
            }
        )
    )

    assert _marks(marked=marked) == [False, False]


def test_two_source_cores_of_one_period_share_one_transfer() -> None:
    """Two source cores of one period reading one value share the result."""
    program = _program(transfer=_aligned_transfer())
    widths = frozendict({"consumption": 1})

    marked = _mark_reused_transfers(
        resolved_programs=frozendict(
            {
                (("working", 3, "main"), widths): program,
                (("working_b", 3, "main"), widths): program,
            }
        )
    )

    assert _marks(marked=marked) == [True, True]


def _planned_core(*, name: str) -> PlannedCore:
    """One compiled core that is grouped but never called."""
    return PlannedCore(
        compiled=_never_called,
        layout=resolve_output_layout(
            core_key=name,
            value_template=jnp.arange(3.0),
            state_order=("wealth",),
            output_roles=VALUE,
        ),
        tile_widths=frozendict({}),
        name=name,
    )


def _never_called() -> jax.Array:
    raise AssertionError("A grouped core must not be called.")


def _grouped_cores() -> Mapping[tuple[str, int], Mapping[str, PlannedCore]]:
    return _group_cores_by_regime_period(
        frozendict(
            {
                ("working", 0, "main"): _planned_core(name="main"),
                ("working", 0, "aux"): _planned_core(name="aux"),
                ("retired", 0, "main"): _planned_core(name="main"),
            }
        )
    )


_WIDE = (("working", 0, "main"), frozendict({"consumption": 2}))
_NARROW = (("working", 0, "main"), frozendict({"consumption": 1}))


def test_uncompiled_uses_the_planned_representative_for_shared_keys() -> None:
    """The first planned core supplies a shared executable even after rekeying."""
    keys: frozendict[_CoreCandidate, Hashable] = frozendict(
        {_WIDE: "shared", _NARROW: "shared"}
    )
    wave = _uncompiled(keys=keys, order=(_NARROW, _WIDE), cache=ExecutableCache())
    assert wave == (("shared", _NARROW),)

    leaves, treedef = jax.tree_util.tree_flatten(wave)
    assert jax.tree_util.tree_unflatten(treedef, leaves) == wave


def _triples_per_lowering() -> frozendict[Hashable, int]:
    return _count_triples_per_lowering_key(
        lowering_keys=frozendict({_WIDE: "shared", _NARROW: "shared"})
    )


_PLANNING_MAPS = pytest.mark.parametrize(
    "build",
    [_grouped_cores, _triples_per_lowering],
    ids=["cores_by_cell", "triples_per_lowering"],
)


@_PLANNING_MAPS
def test_planning_maps_round_trip_through_jax_tree_utilities[T](
    build: Callable[[], Mapping[Hashable, T]],
) -> None:
    """A planning map flattens and rebuilds as a read-only view of the same items."""
    built = build()
    leaves, treedef = jax.tree_util.tree_flatten(built)

    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert (type(rebuilt), dict(rebuilt)) == (frozendict, dict(built))


@pytest.mark.parametrize("enable_jit", [False, True])
def test_no_commit_of_a_period_keeps_its_shared_copies_into_the_next(
    *, enable_jit: bool
) -> None:
    """A period's shared copies are gone when the next period first dispatches.

    Eager solves never delete a copy, so only the last reference ends it; the
    compiled solve deletes it at its last commit and is the control.
    """
    lifetimes = observe_period_lifetimes(
        model=shared_view_model(enable_jit=enable_jit, devices=(0,)),
        params={"discount_factor": 0.9},
    )

    assert lifetimes.copy_periods == {1}
    assert (0, 0) in lifetimes.copies_alive_at_turnover
    assert all(alive == 0 for _, alive in lifetimes.copies_alive_at_turnover)


@pytest.mark.parametrize("storage", ["host", "device"])
def test_no_device_output_outlives_an_empty_period_unless_stored_there(
    *, storage: Literal["device", "host"]
) -> None:
    """Unread outputs of the last age are held on device only by device storage.

    No snapshot of a period's outputs crosses an age with no demanded node into
    the next dispatching period.
    """
    lifetimes = observe_period_lifetimes(
        model=unread_pair_model(storage=storage, devices=(0,)),
        params={},
    )

    ((period, alive),) = lifetimes.outputs_alive_at_turnover[1:]
    assert period == 0
    assert set(alive) == (
        {(2, "first"), (2, "second")} if storage == "device" else set()
    )


def test_no_native_diagnostic_row_outlives_its_materialization() -> None:
    """Once a period's rows reach the host, none of its native rows remains."""
    lifetimes = observe_period_lifetimes(
        model=shared_view_model(enable_jit=True, devices=(0,)),
        params={"discount_factor": 0.9},
        log_level="warning",
    )

    assert lifetimes.rows_folded
    assert all(alive == 0 for _, alive in lifetimes.rows_alive_after_materialization)


def test_no_block_output_outlives_the_next_block_of_its_unit() -> None:
    """A written invariant block is gone before the unit runs its next block."""
    lifetimes = observe_period_lifetimes(
        model=shared_view_model(enable_jit=True, devices=(0,)),
        params={"discount_factor": 0.9},
    )

    assert lifetimes.blocks_alive_at_next_block
    assert all(alive == 0 for alive in lifetimes.blocks_alive_at_next_block)
