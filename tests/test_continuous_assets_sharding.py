"""Native acceptance of trailing continuous solve-state shards.

Run alone in a fresh eight-CPU process; this module never sets device topology.
The Fraction oracle below independently evaluates the finite-grid equations in
Pro's verified ACCEPTANCE-WITNESS.md (continuous-state reply, 2026-09-14).
It does not use pylcm interpolation, reductions, or the native solved arrays.
CPU tests establish semantics and ownership only, never GPU performance.
"""

import dataclasses
import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Hashable
from fractions import Fraction
from functools import cache, partial
from pathlib import Path
from typing import Literal, Never, NotRequired, Unpack, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dags.signature import rename_arguments
from numpy.typing import NDArray
from typing_extensions import TypedDict

import _lcm.simulation.runtime as simulation_runtime
import _lcm.simulation.simulate as simulation
from _lcm.execution import output_layout, scheduler, value_transfer
from _lcm.execution.core_program import (
    CoreExecutionDisposition,
    CoreProgram,
    MaterializedCoreProgram,
    ValueRead,
)
from _lcm.execution.liveness import PlannedInputLiveness
from _lcm.execution.pending_work import BeforeArrayDelete
from _lcm.execution.value_transfer import (
    ValueArtifactAddress,
    ValueInputChannel,
    ValueTransferKind,
)
from _lcm.regime_building.collective import ParetoWeights
from _lcm.regime_building.max_Q_over_a import (
    get_max_Q_over_a,
    get_streaming_max_Q_over_a,
)
from _lcm.simulation import chunk_admission
from _lcm.simulation.chunk_planning import SimulationChunkProfile
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.operand_placement import _OperandValue
from _lcm.simulation.residency import DeviceBufferFootprint
from _lcm.simulation.simulate import AgentChunkInputs
from _lcm.solution import backward_induction, period_replay
from _lcm.typing import ArgumentTree, PlacedTree, PytreeValue, ShapeDtypePytree
from _lcm.variables import from_regime
from lcm import (
    AgeGrid,
    CollectiveUtility,
    DiscreteGrid,
    ExecutionConfig,
    InvariantBlockSchedule,
    IrregSpacedGrid,
    LinSpacedGrid,
    LogSpacedGrid,
    Model,
    PiecewiseLinSpacedGrid,
    PiecewiseLogSpacedGrid,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.grids import ContinuousGrid, GridBreakpoint
from lcm.solver_api import SolutionResult
from lcm.typing import (
    ActionName,
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    FunctionName,
    ReferenceName,
    RegimeName,
    ScalarInt,
    StateName,
    UserFunction,
)
from tests.conftest import (
    ApplyValueTransferKwargs,
    ExecuteWithPendingWorkKwargs,
    assert_agrees_to_ulp,
    assert_general_values_agree,
)
from tests.simulation import test_type_grouped_simulation as grouped_simulation
from tests.single_member import SELF, SELF_PARETO_WEIGHTS, with_member_axis
from tests.solution.test_capture_padding import recorded_devices
from tests.test_continuous_assets_aca_vocabulary import (
    TAUCHEN_AND_LOG_NORMAL,
)
from tests.test_continuous_assets_aca_vocabulary import _model as _process_model
from tests.test_models.initial_nodes import initial_nodes_of

type _OutputProfiles = dict[
    int, tuple[tuple[tuple[int, ...], np.dtype, jax.sharding.Sharding | None], ...]
]
type _RecordProperty = Callable[[str, bool | int | float], None]


class _MaxQArguments(TypedDict, closed=True):
    Q_and_F: Callable[..., tuple[FloatND, BoolND]]
    batch_sizes: frozendict[StateName, int]
    action_names: tuple[ActionName, ...]
    state_names: tuple[StateName, ...]
    cell_width_keyword: str
    untiled_state_names: tuple[StateName, ...]
    members: tuple[str, ...]
    pareto_weights: ParetoWeights


class _DispatchArguments(TypedDict, closed=True):
    program: CoreProgram
    arguments: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]
    period: int
    n_agents: int
    residency: NotRequired[simulation_runtime.SimulationDispatchContext | None]


class _PrepareArguments(TypedDict, closed=True):
    program: CoreProgram
    arguments: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]
    period: int
    n_agents: int
    widths: frozendict[str, int]


class _ProfileArguments(TypedDict, closed=True):
    n_agents: int
    widths: frozendict[str, int]


class _PlacementArguments(TypedDict, closed=True):
    arguments: frozendict[str, _OperandValue]
    agent_arg_names: tuple[ReferenceName, ...]
    value_reads: tuple[ValueRead, ...]
    devices: tuple[jax.Device, ...]
    budget_bytes: NotRequired[int | None]
    live_footprint: NotRequired[DeviceBufferFootprint | None]
    argument_footprint: NotRequired[DeviceBufferFootprint | None]
    budget_devices: NotRequired[tuple[jax.Device, ...]]


class _CacheGetArguments(TypedDict, closed=True):
    transfer: value_transfer.ResolvedValueTransfer


class _CachePutArguments(TypedDict, closed=True):
    transfer: value_transfer.ResolvedValueTransfer
    array: jax.Array
    stored: jax.Array


class _CacheCommitArguments(TypedDict, closed=True):
    key: tuple[Hashable, Hashable]
    pending_outputs: tuple[jax.Array, ...]
    registry: scheduler.BufferRegistry


class _ReleaseArguments(TypedDict, closed=True):
    ledger: PlannedInputLiveness[Hashable, Hashable]
    registry: scheduler.BufferRegistry
    artifacts: tuple[Hashable, ...]
    arrays_by_artifact: frozendict[Hashable, jax.Array]
    pending_outputs: tuple[jax.Array, ...]
    closing_dispatch: Hashable
    logger: logging.Logger
    before_delete: NotRequired[BeforeArrayDelete | None]


class _TrackedCopy(TypedDict, total=False, closed=True):
    key: tuple[ValueArtifactAddress, jax.sharding.Sharding]
    cache_key: tuple[Hashable, Hashable]
    copy: jax.Array
    source: jax.Array
    expected: NDArray[np.float32 | np.float64]
    pending_ids: tuple[int, ...]
    releasing: bool


@categorical(ordered=False)
class _Three:
    low: ScalarInt
    middle: ScalarInt
    high: ScalarInt


@categorical(ordered=False)
class _RegimeId:
    r0: ScalarInt
    r1: ScalarInt
    terminal: ScalarInt


def _law(*, source: int) -> StochasticTransition:
    """Living regime `source` moves to `r0` / `r1` at age 0 and ends at age 1."""

    def probabilities(age: FloatND) -> FloatND:
        weight = 0.25 if source == 0 else 0.75
        return jnp.where(
            age < 1, jnp.array([weight, 1 - weight, 0]), jnp.array([0.0, 0.0, 1.0])
        )

    return StochasticTransition(func=probabilities)


_EDGES = {
    "r0": Transition(targets={"r0": 0, "r1": 0, "terminal": 1}, law=_law(source=0)),
    "r1": Transition(targets={"r0": 0, "r1": 0, "terminal": 1}, law=_law(source=1)),
}


def _landing(
    *,
    assets: ContinuousState,
    decision: DiscreteAction,
    pref_type: DiscreteState,
    spousal_income: DiscreteState,
) -> FloatND:
    return 15 - assets + (decision - 1) + (pref_type - spousal_income + 1) / 4


def _next_assets(landing: FloatND) -> ContinuousState:
    return landing


def _next_spousal_income(spousal_income: DiscreteState) -> DiscreteState:
    return (spousal_income + 2) % 3


def _regime(
    *,
    source: int,
    identity: bool,
    fixed_type: bool = False,
    bounds: tuple[float, float] = (-4, 19),
    household: bool = False,
) -> Regime:
    """A living regime whose savings land inside the closed asset `bounds`.

    Next-period assets mirror current assets around the middle of `bounds`, so
    every grid node on `bounds` keeps a feasible decision. A `household` has two
    members whose utilities differ in the decision.
    """
    low, high = bounds
    shift = low + high - 15

    def landing(
        *,
        assets: ContinuousState,
        decision: DiscreteAction,
        pref_type: DiscreteState,
        spousal_income: DiscreteState,
    ) -> FloatND:
        return shift + _landing(
            assets=assets,
            decision=decision,
            pref_type=pref_type,
            spousal_income=spousal_income,
        )

    def utility(
        *,
        assets: ContinuousState,
        decision: DiscreteAction,
        pref_type: DiscreteState,
        spousal_income: DiscreteState,
    ) -> FloatND:
        desired = ((pref_type + 2 * spousal_income + source) % 3) - 1
        return (
            -10
            - 20 * (decision - 1 - desired) ** 2
            - (assets + 2) ** 2 / 32
            + pref_type / 4
            - spousal_income / 8
            + source / 2
        )

    def partner(
        *,
        assets: ContinuousState,
        decision: DiscreteAction,
        pref_type: DiscreteState,
        spousal_income: DiscreteState,
    ) -> FloatND:
        own = utility(
            assets=assets,
            decision=decision,
            pref_type=pref_type,
            spousal_income=spousal_income,
        )
        return own + (decision - 1) / 8

    def feasible(landing: FloatND) -> BoolND:
        return (landing >= low) & (landing <= high)

    def next_pref_type(pref_type: DiscreteState) -> DiscreteState:
        return (pref_type + 1 + source) % 3

    return Regime(
        actions={"decision": DiscreteGrid(category_class=_Three)},
        functions={
            "utility": CollectiveUtility(
                utilities={"b": partner, "a": utility}, tie_order=("a", "b")
            )
            if household
            else utility,
            "landing": landing if shift else _landing,
        },
        constraints={"feasible": feasible},
        state_transitions={
            "assets": fixed_transition("assets") if identity else _next_assets,
            "pref_type": fixed_transition("pref_type")
            if fixed_type
            else next_pref_type,
            "spousal_income": _next_spousal_income,
        },
    )


def _model(
    *,
    devices: tuple[int, ...],
    widths: tuple[int, int] = (1, 1),
    sharded: bool = True,
    budget: int | Literal["device"] | None = 2**30,
    identity: bool = False,
    grid: ContinuousGrid | None = None,
    bounds: tuple[float, float] = (-4, 19),
    extra_shard: bool = False,
    fixed_type: bool = False,
    invariant_block_widths: dict[str, int] | None = None,
    schedule: InvariantBlockSchedule = InvariantBlockSchedule.PERIOD_MAJOR,
    household: bool = False,
    typed_terminal: bool = True,
) -> Model:
    def terminal(
        *,
        assets: ContinuousState,
        pref_type: DiscreteState,
        spousal_income: DiscreteState,
    ) -> FloatND:
        return -40 + pref_type + spousal_income / 4 - (assets - 5) ** 2 / 8

    def type_free_terminal(
        *, assets: ContinuousState, spousal_income: DiscreteState
    ) -> FloatND:
        return -40 + spousal_income / 4 - (assets - 5) ** 2 / 8

    terminal_utility = terminal if typed_terminal else type_free_terminal

    return Model(
        regimes={
            name: _regime(
                source=source,
                identity=identity,
                fixed_type=fixed_type,
                bounds=bounds,
                household=household,
            )
            for source, name in enumerate(("r0", "r1"))
        }
        | {
            "terminal": Regime(
                functions={
                    "utility": CollectiveUtility(
                        utilities={"b": terminal_utility, "a": terminal_utility},
                        tie_order=("a", "b"),
                    )
                    if household
                    else terminal_utility
                },
            ),
        },
        # Assets deliberately precedes the discrete declarations: canonical
        # storage must still be (pref_type, spousal_income, assets).
        states={
            "assets": LinSpacedGrid(start=-4, stop=19, n_points=24)
            if grid is None
            else grid,
            "pref_type": DiscreteGrid(category_class=_Three),
            "spousal_income": DiscreteGrid(category_class=_Three),
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_RegimeId,
        execution_config=ExecutionConfig(
            devices=devices,
            sharded_states=(("assets", "pref_type") if extra_shard else ("assets",))
            if sharded
            else (),
            axis_widths={
                "action_product": widths[0],
                "cell": widths[1],
                "agent": 432,
            },
            device_memory_bytes=budget,
            invariant_block_widths=invariant_block_widths or {},
            invariant_block_schedule=schedule,
        ),
        # The tests start agents in both living regimes at both living ages.
        initial_nodes={(0, 1): ("r0", "r1")},
        edges=_EDGES,
    )


_UNIT_GRIDS = {
    "linear": LinSpacedGrid(start=-4, stop=19, n_points=24),
    "fixed_irregular": IrregSpacedGrid(points=np.array(tuple(range(-4, 20)))),
}


type _Coordinate = tuple[int, int, int]
type _ExactTable = dict[_Coordinate, Fraction]
type _ExactValues = dict[tuple[int, RegimeName], _ExactTable]
type _ExactPolicies = dict[tuple[int, RegimeName], dict[_Coordinate, int]]


_COORDINATES = tuple((p, s, i) for p in range(3) for s in range(3) for i in range(24))


@cache
def _reference() -> tuple[_ExactValues, _ExactPolicies]:
    """Exact independent finite-grid Bellman values and first maximizing actions."""
    values = {
        (2, "terminal"): {
            (p, s, i): -40 + p + Fraction(s, 4) - Fraction((i - 9) ** 2, 8)
            for p, s, i in _COORDINATES
        }
    }
    policies = {}

    def read(*, table: _ExactTable, p: int, s: int, landing: Fraction) -> Fraction:
        coordinate = landing + 4
        lower = min(coordinate.numerator // coordinate.denominator, 22)
        weight = coordinate - lower
        return (1 - weight) * table[p, s, lower] + weight * table[p, s, lower + 1]

    for period in (1, 0):
        for regime in range(2):
            table, policy = {}, {}
            for p, s, i in _COORDINATES:
                assets = i - 4
                candidates = []
                for decision in range(3):
                    action = decision - 1
                    landing = 15 - assets + action + Fraction(p - s + 1, 4)
                    if not -4 <= landing <= 19:
                        continue
                    pp, ss = (p + 1 + regime) % 3, (s + 2) % 3
                    if period == 1:
                        continuation = read(
                            table=values[2, "terminal"], p=pp, s=ss, landing=landing
                        )
                    else:
                        weight = Fraction(1 if regime == 0 else 3, 4)
                        continuation = weight * read(
                            table=values[1, "r0"], p=pp, s=ss, landing=landing
                        ) + (1 - weight) * read(
                            table=values[1, "r1"], p=pp, s=ss, landing=landing
                        )
                    desired = ((p + 2 * s + regime) % 3) - 1
                    utility = (
                        -10
                        - 20 * (action - desired) ** 2
                        - Fraction((assets + 2) ** 2, 32)
                        + Fraction(p, 4)
                        - Fraction(s, 8)
                        + Fraction(regime, 2)
                    )
                    candidates.append((decision, utility + continuation / 2))
                decision, value = max(candidates, key=lambda item: item[1])
                table[p, s, i], policy[p, s, i] = value, decision
            values[period, f"r{regime}"], policies[period, f"r{regime}"] = table, policy
    return values, policies


def _require_eight() -> None:
    if jax.default_backend() != "cpu" or jax.device_count() != 8:
        pytest.skip("Requires a fresh eight-device CPU process")


def _assert_assets_shards(value: jax.Array) -> None:
    """Assets is split over the eight devices; a trailing member axis is whole."""
    members = value.shape[3:]
    assert value.shape == (3, 3, 24, *members)
    assert isinstance(value.sharding, jax.NamedSharding)
    assert value.sharding.spec in (
        jax.P(None, None, "assets"),
        jax.P(None, None, "assets", *(None for _ in members)),
    )
    shards = value.addressable_shards
    assert len(shards) == 8
    mesh_order = [device.id for device in value.sharding.mesh.devices.flat]
    covered = []
    global_ids = np.arange(value.size).reshape(value.shape)
    for shard in shards:
        position = mesh_order.index(shard.device.id)
        assert shard.data.shape == (3, 3, 3, *members)
        got = global_ids[shard.index]
        np.testing.assert_array_equal(
            got, global_ids[:, :, 3 * position : 3 * (position + 1)]
        )
        covered.extend(got.ravel().tolist())
    assert sorted(covered) == list(range(value.size))


@pytest.mark.parametrize("streamed", [False, True])
def test_trailing_untiled_axis_is_restored_inside_max_q(*, streamed: bool) -> None:
    def q(
        *,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        pref_type: DiscreteState,
        spousal_income: DiscreteState,
        assets: ContinuousState,
        decision: ContinuousAction,
    ) -> tuple[FloatND, BoolND]:
        del next_regime_to_V_arr
        return -2000.0 + 100 * pref_type + 10 * spousal_income + assets - (
            decision - 1
        ) ** 2, jnp.asarray(pref_type >= 0)

    kwargs: _MaxQArguments = {
        "Q_and_F": with_member_axis(q),
        "batch_sizes": frozendict(
            dict.fromkeys(("pref_type", "spousal_income", "assets"), 0)
        ),
        "action_names": ("decision",),
        "state_names": ("pref_type", "spousal_income", "assets"),
        "cell_width_keyword": "cell_width",
        "untiled_state_names": ("assets",),
        "members": SELF,
        "pareto_weights": SELF_PARETO_WEIGHTS,
    }
    builder = (
        partial(get_streaming_max_Q_over_a, action_width_keyword="action_width")
        if streamed
        else get_max_Q_over_a
    )
    function = builder(
        **kwargs,
    )
    result = jax.jit(
        function,
        static_argnames=("cell_width", "action_width") if streamed else ("cell_width",),
    )(
        next_regime_to_V_arr=frozendict({}),
        pref_type=jnp.arange(3),
        spousal_income=jnp.arange(3),
        assets=jnp.arange(-4, 20),
        decision=jnp.arange(3),
        cell_width=4,
        **({"action_width": 2} if streamed else {}),
    )
    expected = (
        -2000
        + 100 * np.arange(3)[:, None, None]
        + 10 * np.arange(3)[None, :, None]
        + np.arange(-4, 20)[None, None, :]
    )
    np.testing.assert_array_equal(result[0], expected[..., np.newaxis])


class _ReleaseKwargs(TypedDict):
    ledger: scheduler.ReleaseLedger
    registry: scheduler.BufferRegistry
    artifacts: tuple[Hashable, ...]
    arrays_by_artifact: frozendict[Hashable, jax.Array]
    pending_outputs: tuple[jax.Array, ...]
    closing_dispatch: Hashable
    logger: logging.Logger
    before_delete: NotRequired[BeforeArrayDelete | None]


def _without_generation(*, key: Hashable) -> str:
    """Name a shared copy's key by its artifact and layout, not its generation."""
    artifact, layout = cast("tuple[tuple[Hashable, ...], Hashable]", key)
    return repr((artifact[1:] if artifact[0] == "value-view" else artifact[1], layout))


def _shared_copy_release_trace(*, model: Model) -> tuple[str, ...]:
    """Solve `model`; name its shared copies in the order the cache deleted them."""
    trace: list[str] = []
    real = scheduler.release_closed_artifacts

    def record(**kwargs: Unpack[_ReleaseKwargs]) -> scheduler.ReleaseOutcome:
        outcome = real(**kwargs)
        trace.extend(
            _without_generation(key=release.artifact) for release in outcome.records
        )
        return outcome

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(scheduler, "release_closed_artifacts", record)
        model.solve(params={"discount_factor": 0.5}, log_level="off")
    return tuple(trace)


def shared_copy_release_traces() -> tuple[tuple[str, ...], ...]:
    """Solve the two-reader model twice; return each solve's shared-copy releases."""
    return tuple(
        _shared_copy_release_trace(model=_model(devices=tuple(range(8)), widths=(3, 9)))
        for _ in range(2)
    )


def test_shared_copies_release_in_one_order_across_runs_and_hash_seeds() -> None:
    """Two processes with different hash seeds, two solves each: one release order.

    Every copy key carries a fresh solve generation, so a set of keys iterates
    in a different order from solve to solve; the declared order does not.
    """
    traces = []
    for seed in ("0", "1"):
        result = subprocess.run(
            [sys.executable, "-m", "tests.test_continuous_assets_sharding"],
            capture_output=True,
            text=True,
            check=False,
            cwd=Path(__file__).parent.parent,
            env=os.environ | {"PYTHONHASHSEED": seed},
        )
        assert result.returncode == 0, result.stderr
        traces.extend(
            tuple(trace) for trace in json.loads(result.stdout.splitlines()[-1])
        )

    assert len(traces) == 4
    assert len(set(traces[0])) > 1, "no wave released two shared copies"
    assert set(traces) == {traces[0]}


@pytest.mark.parametrize(
    ("grid", "widths"),
    [
        ("linear", (1, 1)),
        ("linear", (3, 9)),
        ("fixed_irregular", (1, 1)),
    ],
)
def test_eight_assets_shards_use_full_reads_and_match_exact_bellman_reference(  # noqa: C901, PLR0915
    *,
    grid: str,
    widths: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
    record_property: _RecordProperty,
) -> None:
    """Both grid types with nodes at the integers -4..19 solve the same exact Bellman
    equations, so each must match the same Fraction reference.
    """
    _require_eight()
    params = {"discount_factor": 0.5}
    assets = _UNIT_GRIDS[grid]
    reference_model = _model(devices=(0,), widths=widths, sharded=False, grid=assets)
    reference_solution = reference_model.solve(params=params, log_level="off")
    model = _model(devices=tuple(range(8)), widths=widths, grid=assets)
    materialized, born = [], []
    apply = value_transfer.apply_value_transfer
    execute = output_layout.execute_with_pending_work

    def observe_transfer(**call: Unpack[ApplyValueTransferKwargs]) -> ArgumentTree:
        transfer = call["transfer"]
        copied = apply(**call)
        if transfer.source.channel is ValueInputChannel.NEXT_REGIME_VALUE:
            assert transfer.kind is ValueTransferKind.ALL_GATHER
            assert isinstance(copied, jax.Array)
            assert copied.is_fully_replicated
            assert len(copied.sharding.device_set) == 8
            assert isinstance(call["value"], jax.Array)
            _assert_assets_shards(call["value"])
            np.testing.assert_array_equal(copied, call["value"])
            materialized.append((transfer.target, transfer.source_sharding))
        return copied

    def observe_birth(**call: Unpack[ExecuteWithPendingWorkKwargs]) -> PytreeValue:
        output = execute(**call)
        for leaf in jax.tree.leaves(output):
            if isinstance(leaf, jax.Array) and leaf.shape == (3, 3, 24, 1):
                _assert_assets_shards(leaf)
                born.append(leaf.shape)
        return output

    with monkeypatch.context() as probe:
        probe.setattr(value_transfer, "apply_value_transfer", observe_transfer)
        probe.setattr(output_layout, "execute_with_pending_work", observe_birth)
        solution = model.solve(params=params, log_level="off")
    assert len(born) == 5
    assert len(materialized) == 3  # shared terminal replica, then r0 and r1
    assert len(set(materialized)) == 3
    exact, policies = _reference()
    originals, max_ulp = [], 0.0
    assert {(t, r) for t, arrays in solution.values.items() for r in arrays} == set(
        exact
    )
    for period, arrays in solution.values.items():
        for regime, value in arrays.items():
            _assert_assets_shards(value)
            snapshot = np.asarray(value).copy()
            originals.append((value, snapshot))
            expected = np.array(
                [float(exact[period, regime][cell]) for cell in _COORDINATES],
                dtype=snapshot.dtype,
            ).reshape(3, 3, 24, 1)
            assert_agrees_to_ulp(got=snapshot, expected=expected, n_ulp=8)
            assert_agrees_to_ulp(
                got=snapshot,
                expected=reference_solution.values[period][regime],
                n_ulp=8,
            )
            max_ulp = max(
                max_ulp,
                float(
                    np.max(np.abs(snapshot - expected) / np.abs(np.spacing(expected)))
                ),
            )
    record_property("max_reference_ulp", max_ulp)
    # Keep both independent solutions alive during a repeated solve and replay.
    second = model.solve(params=params, log_level="off")
    assert second is not solution
    coordinates = np.array(
        [(p, s, i - 4) for p in range(3) for s in range(3) for i in range(24)]
    )
    for period in (0, 1):
        initial = {
            "pref_type": np.tile(coordinates[:, 0], 2).astype(np.int32),
            "spousal_income": np.tile(coordinates[:, 1], 2).astype(np.int32),
            "assets": np.tile(coordinates[:, 2], 2).astype(float),
            "regime_id": np.repeat(np.arange(2, dtype=np.int32), 216),
            "age": np.full(432, period, dtype=float),
        }
        result = model.simulate(
            params=params,
            solution=solution,
            initial_conditions=initial,
            seed=42,
            log_level="off",
        )
        control = reference_model.simulate(
            params=params,
            solution=reference_solution,
            initial_conditions=initial,
            seed=42,
            log_level="off",
        )
        for regime in ("r0", "r1"):
            data = result.raw_results[regime][period]
            mask = np.asarray(data.in_regime)
            assert mask.sum() == 216
            expected_actions = np.array(
                [policies[period, regime][cell] for cell in _COORDINATES]
            )
            np.testing.assert_array_equal(
                np.asarray(data.actions["decision"])[mask], expected_actions
            )
        for got, want in zip(
            jax.tree.leaves(result.raw_results),
            jax.tree.leaves(control.raw_results),
            strict=True,
        ):
            if np.issubdtype(np.asarray(want).dtype, np.inexact):
                assert_agrees_to_ulp(got=got, expected=want, n_ulp=8)
            else:
                np.testing.assert_array_equal(got, want)
    if widths == (1, 1):
        _assert_seventeen_rows(
            model=model,
            reference_model=reference_model,
            solution=solution,
            reference_solution=reference_solution,
            monkeypatch=monkeypatch,
        )
    record_property("represented_policy_disagreements", 0)
    record_property("represented_policy_max_regret", 0)
    for original, snapshot in originals:
        assert not original.is_deleted()
        _assert_assets_shards(original)
        np.testing.assert_array_equal(original, snapshot)
    for arrays in second.values.values():
        for value in arrays.values():
            _assert_assets_shards(value)
            assert not value.is_deleted()


def _record_profiled_executables(
    *, monkeypatch: pytest.MonkeyPatch, profiles: _OutputProfiles
) -> None:
    """Record the declared output layout of every chunk-profiled executable.

    A budgeted call that reuses an identical abstract chunk profile does not
    recompile its declared bodies, so `prepare_abstract` fires only on the call
    that builds a given profile. Read the declared layouts off the selected
    chunk profile itself, which every call resolves before it admits and
    dispatches: the guarded contract is that dispatch executes exactly the
    stages that profile declared, never that the profile happened to be
    compiled during this call.
    """
    runtime_class = simulation_runtime.SimulationRuntime
    prepare = runtime_class.prepare_abstract
    profile_chunk = chunk_admission._ChunkProfiler.profile_widths
    selected_profiles: list[SimulationChunkProfile] = []

    def record_executable(executable: Callable[..., PytreeValue]) -> None:
        assert isinstance(executable, jax.stages.Compiled)
        profiles[id(executable)] = tuple(
            (leaf.shape, leaf.dtype, leaf.sharding)
            for leaf in jax.tree.leaves(executable.out_info)
        )

    def observe_prepare(
        self: simulation_runtime.SimulationRuntime, **call: Unpack[_PrepareArguments]
    ) -> simulation_runtime.CompiledSimulationProgram:
        prepared = prepare(self, **call)
        record_executable(prepared.executable)
        return prepared

    def observe_chunk_profile(
        self: chunk_admission._ChunkProfiler, **call: Unpack[_ProfileArguments]
    ) -> SimulationChunkProfile:
        profile = profile_chunk(self, **call)
        # Keep the profile alive, so no stage executable it declares can be
        # collected and have its identity recycled while `profiles` is read.
        selected_profiles.append(profile)
        for stage in (*profile.stages, *profile.host_stages):
            record_executable(stage.executable)
        return profile

    monkeypatch.setattr(runtime_class, "prepare_abstract", observe_prepare)
    monkeypatch.setattr(
        chunk_admission._ChunkProfiler, "profile_widths", observe_chunk_profile
    )


def _observe_agent_programs(*, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Observe required input shards and the exact inferred output layouts."""
    runtime_class = simulation_runtime.SimulationRuntime
    place = simulation_runtime.place_simulation_arguments
    dispatch = runtime_class.dispatch
    compiled_call = simulation_runtime.CompiledSimulationProgram.__call__
    profiles: _OutputProfiles = {}
    placed_counts = []
    profiled_runs: list[int] = []
    _record_profiled_executables(monkeypatch=monkeypatch, profiles=profiles)

    def observe_place(
        **call: Unpack[_PlacementArguments],
    ) -> frozendict[str, PlacedTree]:
        placed = place(**call)
        for name in call["agent_arg_names"]:
            for value in jax.tree.leaves(placed.get(name, ())):
                if not isinstance(value, jax.Array) or not value.ndim:
                    continue
                assert value.shape[0] == 24
                assert len(value.addressable_shards) == 8
                rows = []
                for shard in value.addressable_shards:
                    indices = np.arange(24)[shard.index[0]]
                    assert len(indices) == 3
                    rows.extend(indices.tolist())
                assert sorted(rows) == list(range(24))
                placed_counts.append(24)
        return placed

    def observe_dispatch(
        self: simulation_runtime.SimulationRuntime, **call: Unpack[_DispatchArguments]
    ) -> PytreeValue:
        # Every dispatch must run a body the selected chunk profile declared.
        # Observe that through the executable it actually runs, rather than
        # through a compile that a warm profile legitimately skips.
        before = len(profiled_runs)
        result = dispatch(self, **call)
        assert len(profiled_runs) > before, (
            "Dispatch ran no chunk-profiled compiled program"
        )
        return result

    def observe_compiled(
        self: simulation_runtime.CompiledSimulationProgram,
        **call: PytreeValue | ShapeDtypePytree,
    ) -> PytreeValue:
        assert id(self.executable) in profiles, (
            "Dispatch selected an unprofiled executable"
        )
        profiled_runs.append(id(self.executable))
        expected = profiles[id(self.executable)]
        result = compiled_call(self, **call)
        for value, (shape, dtype, sharding) in zip(
            jax.tree.leaves(result), expected, strict=True
        ):
            assert isinstance(value, jax.Array)
            assert value.shape == shape
            assert value.dtype == dtype
            assert sharding is not None
            assert value.sharding.is_equivalent_to(sharding, value.ndim)
        return result

    monkeypatch.setattr(simulation_runtime, "place_simulation_arguments", observe_place)
    monkeypatch.setattr(runtime_class, "dispatch", observe_dispatch)
    monkeypatch.setattr(
        simulation_runtime.CompiledSimulationProgram, "__call__", observe_compiled
    )
    return placed_counts


def _assert_seventeen_rows(
    *,
    model: Model,
    reference_model: Model,
    solution: SolutionResult,
    reference_solution: SolutionResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inspect actual 24-row agent shards, then compare the 17 returned rows."""

    run_chunk = simulation._simulate_agent_chunk
    padded_calls = []

    def observe_chunk(
        *, inputs: AgentChunkInputs, memory: SimulationMemory | None
    ) -> simulation.ChunkOutcome:
        result = run_chunk(inputs=inputs, memory=memory)
        assert inputs.original_n_agents == 17
        assert inputs.n_agents == 24
        assert result[0]["r0"][0].V_arr.shape[0] == 24
        padded_calls.append(24)
        return result

    initial = {
        "pref_type": np.arange(17, dtype=np.int32) % 3,
        "spousal_income": (np.arange(17, dtype=np.int32) // 3) % 3,
        "assets": np.array([-4.0, 17.0, *np.linspace(-3, 18, 15)]),
        "regime_id": np.arange(17, dtype=np.int32) % 2,
        "age": np.zeros(17),
    }
    params = {"discount_factor": 0.5}
    for seed in (0, 42):
        with monkeypatch.context() as probe:
            probe.setattr(simulation, "_simulate_agent_chunk", observe_chunk)
            placed_counts = _observe_agent_programs(monkeypatch=probe)
            result = model.simulate(
                params=params,
                solution=solution,
                initial_conditions=initial,
                seed=seed,
                log_level="off",
            )
        assert placed_counts
        control = reference_model.simulate(
            params=params,
            solution=reference_solution,
            initial_conditions=initial,
            seed=seed,
            log_level="off",
        )
        assert result.n_agents == control.n_agents == 17
        assert jax.tree.structure(result.raw_results) == jax.tree.structure(
            control.raw_results
        )
        for got, want in zip(
            jax.tree.leaves(result.raw_results),
            jax.tree.leaves(control.raw_results),
            strict=True,
        ):
            if np.issubdtype(np.asarray(want).dtype, np.inexact):
                assert_agrees_to_ulp(got=got, expected=want, n_ulp=8)
            else:
                np.testing.assert_array_equal(got, want)
    assert padded_calls == [24, 24]


@categorical(ordered=False)
class _MirrorRegimeId:
    alive: ScalarInt
    done: ScalarInt


def _mirror_utility(*, assets: ContinuousState) -> FloatND:
    return assets


def _mirror_assets(*, assets: ContinuousState) -> ContinuousState:
    return 7.0 - assets


def _mirror_model(*, budget: int | None = 2**28) -> Model:
    """One asset point per device; every point lands on another device's point.

    The program reading `done` runs on the eight devices `done` is stored on,
    so the full line it interpolates is the only reason to move anything.
    """
    return Model(
        regimes={
            "alive": Regime(
                functions={"utility": _mirror_utility},
                state_transitions={"assets": _mirror_assets},
            ),
            "done": Regime(functions={"utility": _mirror_utility}),
        },
        states={"assets": LinSpacedGrid(start=0, stop=7, n_points=8)},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_MirrorRegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"done": 0}},
        execution_config=ExecutionConfig(
            devices=tuple(range(8)),
            sharded_states=("assets",),
            device_memory_bytes=budget,
        ),
    )


class _ApplyKwargs(TypedDict):
    value: ArgumentTree
    transfer: value_transfer.ResolvedValueTransfer
    on_materialized: NotRequired[value_transfer.MaterializedTransferObserver | None]


def _applied_transfer_kinds(
    *, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[RegimeName, ValueTransferKind]]:
    """Record the reading regime and operator of every transfer applied."""
    applied: list[tuple[RegimeName, ValueTransferKind]] = []
    real = value_transfer.apply_value_transfer

    def record(**kwargs: Unpack[_ApplyKwargs]) -> jax.Array:
        transfer = kwargs["transfer"]
        applied.append((transfer.source.source_regime, transfer.kind))
        return real(**kwargs)

    monkeypatch.setattr(value_transfer, "apply_value_transfer", record)
    return applied


def test_a_full_line_read_on_its_own_devices_is_one_planned_gather(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gather a same-mesh full-line read needs is planned, not left to XLA."""
    applied = _applied_transfer_kinds(monkeypatch=monkeypatch)

    solution = _mirror_model().solve(params={"discount_factor": 0.5}, log_level="off")

    assert applied == [("alive", ValueTransferKind.ALL_GATHER)]
    assets = np.arange(8.0)
    np.testing.assert_array_equal(
        np.asarray(solution.values[0]["alive"]).ravel(), assets + (7 - assets) / 2
    )


def test_a_full_line_read_on_its_own_devices_replays_its_gather(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A replay on the recorded layout restores the gather the solve planned."""
    monkeypatch.setenv("LCM_CAPTURE_PERIOD", "alive@0")
    monkeypatch.setenv("LCM_CAPTURE_DIR", str(tmp_path))
    solution = _mirror_model().solve(params={"discount_factor": 0.5}, log_level="off")
    applied = _applied_transfer_kinds(monkeypatch=monkeypatch)

    directory = tmp_path / "alive@0"
    replay = period_replay.replay_period_on_recorded_layout(
        directory=directory, devices=recorded_devices(directory=directory)
    )

    assert applied == [("alive", ValueTransferKind.ALL_GATHER)]
    np.testing.assert_array_equal(
        np.asarray(replay.output.value), np.asarray(solution.values[0]["alive"])
    )


def test_a_tight_budget_refuses_a_full_line_read_with_its_gather_charged() -> None:
    """The refusal counts the planned gather: one full line on a single device.

    256 bytes admit the simulation-side transfers but no candidate of the core
    in either precision.
    """
    line_bytes = 8 * jnp.asarray(0.0).dtype.itemsize

    with pytest.raises(
        ExecutionPlanningError,
        match=rf"Regime 'alive' at period 0 .* the period's transfer operators "
        rf"reserve up to {line_bytes} bytes on a single device",
    ):
        _mirror_model(budget=256).solve(
            params={"discount_factor": 0.5}, log_level="off"
        )


class _PromotionKwargs(TypedDict):
    program: MaterializedCoreProgram
    transfers: tuple[value_transfer.ResolvedValueTransfer, ...]
    consumer: tuple[RegimeName, int, str]


def test_a_host_loop_with_a_full_line_read_on_its_own_devices_is_refused(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A host loop cannot take the gather its full-line read on one mesh needs."""
    real = backward_induction.planned_for_moving_reads

    def host_driven(**kwargs: Unpack[_PromotionKwargs]) -> MaterializedCoreProgram:
        if kwargs["consumer"][0] == "alive":
            kwargs["program"] = dataclasses.replace(
                kwargs["program"], disposition=CoreExecutionDisposition.HOST_DRIVEN
            )
        return real(**kwargs)

    monkeypatch.setattr(backward_induction, "planned_for_moving_reads", host_driven)

    with pytest.raises(
        ExecutionPlanningError,
        match=r"Regime 'alive', core 'main', period 0 .* 'host_driven'.* all_gather",
    ):
        _mirror_model().solve(params={"discount_factor": 0.5}, log_level="off")


def test_continuous_identity_still_materializes_full_continuation(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    _require_eight()
    transfers = []
    apply = value_transfer.apply_value_transfer

    def observe(**call: Unpack[ApplyValueTransferKwargs]) -> ArgumentTree:
        copied = apply(**call)
        if call["transfer"].source.channel is ValueInputChannel.NEXT_REGIME_VALUE:
            assert call["transfer"].kind is ValueTransferKind.ALL_GATHER
            assert isinstance(copied, jax.Array)
            assert copied.is_fully_replicated
            transfers.append(call["transfer"])
        return copied

    monkeypatch.setattr(value_transfer, "apply_value_transfer", observe)
    solution = _model(devices=tuple(range(8)), identity=True).solve(
        params={"discount_factor": 0.5}, log_level="off"
    )
    assert len(transfers) == 3
    _assert_assets_shards(solution.values[0]["r0"])


@pytest.mark.parametrize("unsupported", ["runtime_points", "mixed_shards"])
def test_unsupported_continuous_sharding_refuses_at_construction(
    *, unsupported: str
) -> None:
    _require_eight()
    with pytest.raises(
        ExecutionPlanningError, match=r"[Ss]hard|IrregSpacedGrid|continuous"
    ):
        _model(
            devices=tuple(range(8)),
            extra_shard=unsupported == "mixed_shards",
            grid=IrregSpacedGrid(n_points=24)
            if unsupported == "runtime_points"
            else None,
        )


_NONUNIFORM_GRIDS = {
    # Dense near the borrowing limit, sparse at the top, like a sinh asset grid.
    "fixed_irregular": IrregSpacedGrid(
        points=np.array(tuple((-4 + 23 * np.linspace(0, 1, 24) ** 2).tolist()))
    ),
    # Log grids need positive assets, so their models save inside [1, 19].
    "log": LogSpacedGrid(start=1, stop=19, n_points=24),
    "piecewise_linear": PiecewiseLinSpacedGrid(
        start=-4,
        stop=19,
        breakpoints=(GridBreakpoint(value=2.0),),
        points_per_segment=(12, 12),
    ),
    "piecewise_log": PiecewiseLogSpacedGrid(
        start=1,
        stop=19,
        breakpoints=(GridBreakpoint(value=4.0),),
        points_per_segment=(12, 12),
    ),
}


@pytest.mark.parametrize(
    ("grid", "household"),
    [*((grid, False) for grid in sorted(_NONUNIFORM_GRIDS)), ("piecewise_log", True)],
)
def test_nonuniform_fixed_grid_shards_solve_and_simulate_like_one_device(
    *, grid: str, household: bool
) -> None:
    """Sharding a grid with fixed non-uniform nodes partitions the solve without
    changing it: values and the simulated panel agree with the one-device solve,
    for a single and for a household of two members.
    """
    _require_eight()
    params = {"discount_factor": 0.5}
    assets = _NONUNIFORM_GRIDS[grid]
    points = np.asarray(assets.to_jax()).tolist()
    bounds = (points[0], points[-1])
    reference_model = _model(
        devices=(0,), sharded=False, grid=assets, bounds=bounds, household=household
    )
    model = _model(
        devices=tuple(range(8)), grid=assets, bounds=bounds, household=household
    )
    reference_solution = reference_model.solve(params=params, log_level="off")
    # Every node keeps a feasible decision whose landing lies on the grid, so a
    # non-finite value would be a defect, not an infeasible state.
    assert all(
        np.isfinite(value).all()
        for arrays in reference_solution.values.values()
        for value in arrays.values()
    )
    solution = model.solve(params=params, log_level="off")
    for period, arrays in reference_solution.values.items():
        for regime, expected in arrays.items():
            _assert_assets_shards(solution.values[period][regime])
            assert_agrees_to_ulp(
                got=solution.values[period][regime], expected=expected, n_ulp=8
            )
    rows = [(p, s, a) for p in range(3) for s in range(3) for a in points]
    initial = {
        "pref_type": np.array([p for p, _, _ in rows] * 2, dtype=np.int32),
        "spousal_income": np.array([s for _, s, _ in rows] * 2, dtype=np.int32),
        "assets": np.array([a for _, _, a in rows] * 2),
        "regime_id": np.repeat(np.arange(2, dtype=np.int32), 216),
        "age": np.zeros(432),
    }
    result = model.simulate(
        params=params,
        solution=solution,
        initial_conditions=initial,
        seed=42,
        log_level="off",
    )
    control = reference_model.simulate(
        params=params,
        solution=reference_solution,
        initial_conditions=initial,
        seed=42,
        log_level="off",
    )
    for got, want in zip(
        jax.tree.leaves(result.raw_results),
        jax.tree.leaves(control.raw_results),
        strict=True,
    ):
        if np.issubdtype(np.asarray(want).dtype, np.inexact):
            assert_agrees_to_ulp(got=got, expected=want, n_ulp=8)
        else:
            np.testing.assert_array_equal(got, want)


def test_budget_below_full_replica_refuses_without_transfer_and_preserves_owner(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    _require_eight()
    params = {"discount_factor": 0.5}
    sufficient = _model(devices=tuple(range(8)))
    retained = sufficient.solve(params=params, log_level="off")
    originals = [
        (value, np.asarray(value).copy())
        for arrays in retained.values.values()
        for value in arrays.values()
    ]
    itemsize = originals[0][1].dtype.itemsize
    constrained = _model(devices=tuple(range(8)), budget=216 * itemsize // 2)

    def forbidden(**call: Unpack[ApplyValueTransferKwargs]) -> Never:
        del call
        pytest.fail(
            "A budget below one full continuation replica must refuse before copying"
        )

    with monkeypatch.context() as probe:
        probe.setattr(value_transfer, "apply_value_transfer", forbidden)
        with pytest.raises(ExecutionPlanningError):
            constrained.solve(params=params, log_level="off")
    # Recovery is an actual sufficient-budget solve with the old owner still live.
    recovered = sufficient.solve(params=params, log_level="off")
    _assert_assets_shards(recovered.values[0]["r0"])
    for value, snapshot in originals:
        assert not value.is_deleted()
        np.testing.assert_array_equal(value, snapshot)


def _liquid_utility(
    *, liquid: ContinuousState, pref_type: DiscreteState, spousal_income: DiscreteState
) -> FloatND:
    return liquid + pref_type + spousal_income


def test_renamed_trailing_axis_maps_blocks_in_mesh_order() -> None:
    """Cheap canonical/layout check; the public producer is tested separately."""

    _require_eight()
    regime = Regime(
        states={
            "liquid": LinSpacedGrid(start=-4, stop=19, n_points=24),
            "pref_type": DiscreteGrid(category_class=_Three),
            "spousal_income": DiscreteGrid(category_class=_Three),
        },
        functions={"utility": _liquid_utility},
    )
    variables = from_regime(
        user_regime=regime, sharded_state_names=frozenset({"liquid"})
    )
    assert tuple(variables) == ("pref_type", "spousal_income", "liquid")
    mesh_devices = tuple(reversed(jax.devices()))
    sharding = jax.NamedSharding(
        jax.sharding.Mesh(np.array(mesh_devices), ("liquid",)),
        jax.P(None, None, "liquid"),
    )
    index_map = sharding.devices_indices_map((3, 3, 24))
    global_ids = np.arange(216).reshape(3, 3, 24, 1)
    for position, device in enumerate(mesh_devices):
        np.testing.assert_array_equal(
            global_ids[index_map[device]],
            global_ids[:, :, 3 * position : 3 * (position + 1)],
        )


def _renamed_functions(*, regime: Regime) -> dict[FunctionName, UserFunction]:
    """Rename arguments of the fixture's ordinary callable economic nodes."""
    result = {}
    for key, function in regime.functions.items():
        assert callable(function)
        result[key] = rename_arguments(function, mapper={"assets": "liquid"})
    return result


def _renamed_public_model(*, original: Model) -> Model:
    """Apply only a state-name bijection to the existing fixture declarations."""
    regimes = {}
    for source, name in enumerate(("r0", "r1")):
        regime = _regime(source=source, identity=False)
        regimes[name] = dataclasses.replace(
            regime,
            functions=_renamed_functions(regime=regime),
            state_transitions={
                "liquid" if key == "assets" else key: law
                for key, law in regime.state_transitions.items()
            },
        )
    terminal = original.user_regimes["terminal"]
    regimes["terminal"] = terminal.replace(
        states={},
        functions=_renamed_functions(regime=terminal),
    )
    return Model(
        regimes=regimes,
        states={
            "liquid" if key == "assets" else key: terminal.states[key]
            for key in terminal.state_order
        },
        ages=original.ages,
        regime_id_class=_RegimeId,
        execution_config=ExecutionConfig(
            devices=tuple(reversed(range(8))),
            sharded_states=("liquid",),
            axis_widths={"action_product": 3, "cell": 9, "agent": 432},
            device_memory_bytes=2**30,
        ),
        initial_nodes=initial_nodes_of(model=original),
        edges=_EDGES,
    )


def _assert_renamed_values(
    *, original: SolutionResult, renamed: SolutionResult
) -> None:
    exact, _ = _reference()
    assert set(renamed.values) == set(original.values)
    for period, values in original.values.items():
        assert set(renamed.values[period]) == set(values)
        for regime, value in values.items():
            _assert_assets_shards(value)
            actual = renamed.values[period][regime]
            assert actual.shape == (3, 3, 24, 1)
            assert isinstance(actual.sharding, jax.NamedSharding)
            assert actual.sharding.spec in (
                jax.P(None, None, "liquid"),
                jax.P(None, None, "liquid", None),
            )
            assert tuple(
                device.id for device in actual.sharding.mesh.devices.flat
            ) == tuple(range(8))
            assert len(actual.addressable_shards) == 8
            cells = np.arange(216).reshape(3, 3, 24, 1)
            for shard in actual.addressable_shards:
                assert shard.data.shape == (3, 3, 3, 1)
                position = shard.device.id
                np.testing.assert_array_equal(
                    cells[shard.index], cells[:, :, 3 * position : 3 * (position + 1)]
                )
            assert_agrees_to_ulp(got=actual, expected=value, n_ulp=8)
            expected = np.array(
                [float(exact[period, regime][cell]) for cell in _COORDINATES],
                dtype=actual.dtype,
            ).reshape(3, 3, 24, 1)
            assert_agrees_to_ulp(got=actual, expected=expected, n_ulp=8)


def test_public_state_rename_and_reversed_device_selection_preserve_solve_and_rng() -> (
    None
):
    """Identifier changes preserve the model; caller device order normalizes."""
    _require_eight()
    original = _model(devices=tuple(range(8)), widths=(3, 9))
    renamed = _renamed_public_model(original=original)
    assert original.execution_devices == renamed.execution_devices == tuple(range(8))
    params = {"discount_factor": 0.5}
    solution = original.solve(params=params, log_level="off")
    renamed_solution = renamed.solve(params=params, log_level="off")
    _assert_renamed_values(original=solution, renamed=renamed_solution)
    initial = {
        "assets": np.array([-4.0, 17.0, *np.linspace(-3, 18, 15)]),
        "pref_type": np.arange(17, dtype=np.int32) % 3,
        "spousal_income": (np.arange(17, dtype=np.int32) // 3) % 3,
        "regime_id": np.arange(17, dtype=np.int32) % 2,
        "age": np.zeros(17),
    }
    renamed_initial = {
        "liquid" if key == "assets" else key: value for key, value in initial.items()
    }
    for seed in (0, 42):
        result = original.simulate(
            params=params,
            solution=solution,
            initial_conditions=initial,
            seed=seed,
            log_level="off",
        )
        renamed_result = renamed.simulate(
            params=params,
            solution=renamed_solution,
            initial_conditions=renamed_initial,
            seed=seed,
            log_level="off",
        )
        assert result.n_agents == renamed_result.n_agents == 17
        assert isinstance(result.raw_results, frozendict)
        assert isinstance(renamed_result.raw_results, frozendict)
        assert tuple(renamed_result.raw_results) == tuple(result.raw_results)
        for regime, periods in renamed_result.raw_results.items():
            assert isinstance(periods, frozendict)
            assert isinstance(result.raw_results[regime], frozendict)
            assert tuple(periods) == tuple(result.raw_results[regime])
        normalized = frozendict(
            {
                regime: frozendict(
                    {
                        period: dataclasses.replace(
                            data,
                            states=frozendict(
                                {
                                    "assets" if name == "liquid" else name: array
                                    for name, array in data.states.items()
                                }
                            ),
                        )
                        for period, data in periods.items()
                    }
                )
                for regime, periods in renamed_result.raw_results.items()
            }
        )
        assert jax.tree.structure(normalized) == jax.tree.structure(result.raw_results)
        for got, expected in zip(
            jax.tree.leaves(normalized),
            jax.tree.leaves(result.raw_results),
            strict=True,
        ):
            if np.issubdtype(np.asarray(expected).dtype, np.inexact):
                assert_agrees_to_ulp(got=got, expected=expected, n_ulp=8)
            else:
                np.testing.assert_array_equal(got, expected)
    _assert_renamed_values(original=solution, renamed=renamed_solution)


def test_shared_native_all_gather_releases_after_both_consumers_are_ready(  # noqa: C901, PLR0915
    *, monkeypatch: pytest.MonkeyPatch, record_property: _RecordProperty
) -> None:
    """Observe the real solve cache; wider-replica aliases have separate tests."""
    _require_eight()
    model = _model(devices=tuple(range(8)), widths=(3, 9))
    tracked: _TrackedCopy = {}
    materializations = []
    commits = []
    hits = []
    barriers = []
    apply = value_transfer.apply_value_transfer
    with_copy = scheduler.PeriodTransferCache.with_copy
    get = scheduler.PeriodTransferCache.get
    commit = scheduler.PeriodTransferCache.with_committed_consumer
    release = scheduler.release_closed_artifacts
    wait = jax.block_until_ready

    def observe_apply(**kwargs: Unpack[ApplyValueTransferKwargs]) -> ArgumentTree:
        result = apply(**kwargs)
        transfer = kwargs["transfer"]
        materializations.append((transfer.target, transfer.source_sharding))
        return result

    def observe_with_copy(
        self: scheduler.PeriodTransferCache, **kwargs: Unpack[_CachePutArguments]
    ) -> scheduler.PeriodTransferCache:
        transfer, copied, stored = (
            kwargs["transfer"],
            kwargs["array"],
            kwargs["stored"],
        )
        if not tracked and transfer.kind is ValueTransferKind.ALL_GATHER:
            _assert_assets_shards(stored)
            assert isinstance(copied, jax.Array)
            assert copied.is_fully_replicated
            assert len(copied.addressable_shards) == 8
            assert all(
                shard.data.shape == (3, 3, 24, 1) for shard in copied.addressable_shards
            )
            aliased = scheduler.shares_a_buffer(first=copied, second=stored)
            record_property("native_all_gather_aliases_source", aliased)
            assert not aliased
            tracked.update(
                key=(transfer.target, transfer.source_sharding),
                # The cache keys every copy by the solve's transfer generation.
                cache_key=value_transfer.transfer_result_key(
                    transfer=transfer,
                    generation=self.generation,
                ),
                copy=copied,
                source=stored,
                expected=np.asarray(stored).copy(),
            )
            np.testing.assert_array_equal(copied, stored)
        return with_copy(self, **kwargs)

    def observe_get(
        self: scheduler.PeriodTransferCache, **kwargs: Unpack[_CacheGetArguments]
    ) -> jax.Array | None:
        result = get(self, **kwargs)
        transfer = kwargs["transfer"]
        if (
            tracked
            and result is not None
            and value_transfer.transfer_result_key(
                transfer=transfer, generation=self.generation
            )
            == tracked["cache_key"]
            and (transfer.target, transfer.source_sharding) == tracked["key"]
        ):
            assert result is tracked["copy"]
            assert not result.is_deleted()
            hits.append(result)
        return result

    def observe_commit(
        self: scheduler.PeriodTransferCache, **kwargs: Unpack[_CacheCommitArguments]
    ) -> scheduler.TransferCommit:
        selected = tracked and kwargs["key"] == tracked["cache_key"]
        if selected:
            assert not tracked["copy"].is_deleted()
        result = commit(self, **kwargs)
        if selected:
            commits.append(tracked["copy"].is_deleted())
            assert commits in ([False], [False, True])
            np.testing.assert_array_equal(tracked["source"], tracked["expected"])
        return result

    def observe_wait[Tree](tree: Tree) -> Tree:
        result = wait(tree)
        if tracked.get("releasing", False):
            ids = tuple(id(leaf) for leaf in jax.tree.leaves(tree))
            if ids == tracked["pending_ids"]:
                assert not tracked["copy"].is_deleted()
                barriers.append(ids)
        return result

    def observe_release(
        **kwargs: Unpack[_ReleaseArguments],
    ) -> scheduler.ReleaseOutcome:
        selected = (
            tracked
            and any(
                array is tracked["copy"]
                for array in kwargs["arrays_by_artifact"].values()
            )
            and tracked["cache_key"] in kwargs["artifacts"]
        )
        if not selected:
            return release(**kwargs)
        assert commits == [False]
        pending = kwargs["pending_outputs"]
        assert len(pending) == 2
        tracked["pending_ids"] = tuple(
            id(leaf) for leaf in jax.tree.leaves(tuple(pending))
        )
        tracked["releasing"] = True
        before = kwargs.get("before_delete")

        def observe_before_delete(*, arrays: tuple[jax.Array, ...]) -> None:
            assert len(barriers) == 1
            assert any(array is tracked["copy"] for array in arrays)
            assert not tracked["copy"].is_deleted()
            np.testing.assert_array_equal(tracked["source"], tracked["expected"])
            if before is not None:
                before(arrays=arrays)

        kwargs["before_delete"] = observe_before_delete
        try:
            return release(**kwargs)
        finally:
            tracked["releasing"] = False

    with monkeypatch.context() as probe:
        probe.setattr(value_transfer, "apply_value_transfer", observe_apply)
        probe.setattr(scheduler.PeriodTransferCache, "with_copy", observe_with_copy)
        probe.setattr(scheduler.PeriodTransferCache, "get", observe_get)
        probe.setattr(
            scheduler.PeriodTransferCache, "with_committed_consumer", observe_commit
        )
        probe.setattr(scheduler, "release_closed_artifacts", observe_release)
        probe.setattr(jax, "block_until_ready", observe_wait)
        solution = model.solve(params={"discount_factor": 0.5}, log_level="off")
    assert tracked
    assert materializations.count(tracked["key"]) == 1
    assert hits
    assert commits == [False, True]
    assert len(barriers) == 1
    assert tracked["copy"].is_deleted()
    _assert_assets_shards(tracked["source"])
    np.testing.assert_array_equal(tracked["source"], tracked["expected"])
    np.testing.assert_array_equal(solution.values[2]["terminal"], tracked["expected"])


@pytest.mark.parametrize("widths", [(1, 1), (3, 24)])
def test_tauchen_and_log_normal_nodes_solve_like_the_unsharded_model(
    *, widths: tuple[int, int], record_property: _RecordProperty
) -> None:
    """Eight assets shards reproduce one-device values to 8 ULP with these nodes."""
    _require_eight()
    params = {"discount_factor": 0.5}
    model = _process_model(widths=widths, state_overrides=TAUCHEN_AND_LOG_NORMAL)
    control_model = _process_model(
        sharded=False, widths=widths, state_overrides=TAUCHEN_AND_LOG_NORMAL
    )
    assert model._execution.continuous_sharded_state == "assets"
    solution = model.solve(params=params, log_level="off")
    control = control_model.solve(params=params, log_level="off")
    assert {(t, r) for t, arrays in solution.values.items() for r in arrays} == {
        (t, r) for t, arrays in control.values.items() for r in arrays
    }
    max_abs = 0.0
    for period, arrays in solution.values.items():
        for regime, value in arrays.items():
            assert len(value.sharding.device_set) == 8
            names = model._regimes[regime].solution.state_names
            control_names = control_model._regimes[regime].solution.state_names
            assert sorted(names) == sorted(control_names)
            got = np.asarray(value)
            want = np.transpose(
                np.asarray(control.values[period][regime]),
                [*(control_names.index(name) for name in names), len(names)],
            )
            assert np.isfinite(want).all()
            max_abs = max(max_abs, float(np.max(np.abs(got - want))))
            assert_agrees_to_ulp(got=got, expected=want, n_ulp=8)
    record_property("max_abs_value_difference", max_abs)


@pytest.mark.parametrize("devices", [(0, 1), tuple(range(8))])
@pytest.mark.parametrize("widths", [(1, 1), (3, 9)])
def test_type_blocks_over_assets_shards_agree_with_the_unblocked_solve(
    *, devices: tuple[int, ...], widths: tuple[int, int]
) -> None:
    """Type blocks retain sharding and agree with unblocked values within eight ULP."""
    _require_eight()
    params = {"discount_factor": 0.5}
    blocked = _model(
        devices=devices,
        widths=widths,
        fixed_type=True,
        invariant_block_widths={"pref_type": 1},
    )
    reference = _model(devices=devices, widths=widths, fixed_type=True)

    got = blocked.solve(params=params, log_level="off").values
    want = reference.solve(params=params, log_level="off").values

    assert_general_values_agree(got=got, expected=want)
    for period, arrays in want.items():
        for regime, value in arrays.items():
            assert got[period][regime].sharding == value.sharding


def test_type_blocks_over_eight_assets_shards_replicate_one_type_at_a_time() -> None:
    """Each block's continuation replica holds one of the three types.

    The unblocked solve replicates all three types of the terminal value on
    every device; a block replicates one.
    """
    _require_eight()
    model = _model(
        devices=tuple(range(8)),
        fixed_type=True,
        invariant_block_widths={"pref_type": 1},
    )
    records = []

    class _Records(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            plan_record = getattr(record, "core_plan_record", None)
            if plan_record is not None:
                records.append(plan_record)

    handler = _Records(level=logging.DEBUG)
    logger = logging.getLogger("lcm")
    logger.addHandler(handler)
    try:
        solution = model.solve(params={"discount_factor": 0.5}, log_level="debug")
    finally:
        logger.removeHandler(handler)
    terminal_bytes = np.asarray(solution.values[2]["terminal"]).nbytes

    blocks = [
        record
        for record in records
        if record.regime in ("r0", "r1") and record.period == 1
    ]
    assert sorted(
        (record.regime, record.selected_block["pref_type"]) for record in blocks
    ) == [(regime, (code, code + 1)) for regime in ("r0", "r1") for code in range(3)]
    # One type's block is selected on its eight stored shards and then
    # replicated: each device holds its shard of the block and the whole block.
    block_bytes = terminal_bytes // 3
    assert {record.transfer_workspace_bytes for record in blocks} == {
        block_bytes + block_bytes // 8
    }


@pytest.mark.parametrize("devices", [(0, 1), tuple(range(8))])
@pytest.mark.parametrize("budget", [2**30, "device"])
def test_type_grouped_simulation_over_assets_shards_equals_the_unblocked_panel(
    *, devices: tuple[int, ...], budget: int | Literal["device"]
) -> None:
    """Sharded blocked/grouped simulation keeps exact structure and eight-ULP values.

    The groups are unbalanced, one is empty in period 1, and the agent axis
    divides no group evenly by the device count.
    """
    _require_eight()
    params = {"discount_factor": 0.5}
    grouped = _model(
        devices=devices,
        fixed_type=True,
        budget=budget,
        invariant_block_widths={"pref_type": 1},
    )
    reference = _model(devices=devices, fixed_type=True, budget=budget)
    got_solution = grouped.solve(params=params, log_level="off")
    want_solution = reference.solve(params=params, log_level="off")
    rng = np.random.default_rng(5)
    n = 37
    initial = {
        "pref_type": np.where(np.arange(n) % 5 == 0, 2, 0).astype(np.int32),
        "spousal_income": rng.integers(0, 3, n).astype(np.int32),
        "assets": rng.integers(-4, 20, n).astype(float),
        "regime_id": rng.integers(0, 2, n).astype(np.int32),
        "age": np.zeros(n, dtype=float),
    }
    got = grouped.simulate(
        params=params,
        solution=got_solution,
        initial_conditions=initial,
        seed=11,
        log_level="off",
    )
    want = reference.simulate(
        params=params,
        solution=want_solution,
        initial_conditions=initial,
        seed=11,
        log_level="off",
    )

    assert got.plan_summary is not None
    assert want.plan_summary is not None
    assert got.plan_summary.agent_grouping == "pref_type"
    assert want.plan_summary.agent_grouping is None
    grouped_simulation._assert_general_panels_agree(got=got, want=want)


@pytest.mark.parametrize("devices", [(0, 1), tuple(range(8))])
@pytest.mark.parametrize("budget", [None, 2**30])
@pytest.mark.parametrize("typed_terminal", [True, False])
def test_block_major_components_over_assets_shards_equal_period_major_values(
    *, devices: tuple[int, ...], budget: int | None, typed_terminal: bool
) -> None:
    """Each type solved through its lifetime over sharded assets moves no value bit.

    Every value is published on the period-major solve's sharding and equals
    its bytes, also for a terminal regime whose value does not carry the type.
    """
    _require_eight()
    params = {"discount_factor": 0.5}
    models = {
        schedule: _model(
            devices=devices,
            fixed_type=True,
            budget=budget,
            invariant_block_widths={"pref_type": 1},
            schedule=schedule,
            typed_terminal=typed_terminal,
        )
        for schedule in InvariantBlockSchedule
    }
    got = models[InvariantBlockSchedule.BLOCK_MAJOR].solve(
        params=params, log_level="off"
    )
    want = models[InvariantBlockSchedule.PERIOD_MAJOR].solve(
        params=params, log_level="off"
    )

    assert {(t, r) for t in got.values for r in got.values[t]} == {
        (t, r) for t in want.values for r in want.values[t]
    }
    for period in want.values:
        for regime in want.values[period]:
            got_value = got.value(step=period, regime=regime)
            want_value = want.value(step=period, regime=regime)
            assert got_value.sharding == want_value.sharding
            assert np.asarray(got_value).tobytes() == np.asarray(want_value).tobytes()


@pytest.mark.parametrize("devices", [(0, 1), tuple(range(8))])
@pytest.mark.parametrize("typed_terminal", [True, False])
def test_block_major_combined_simulation_over_assets_shards_equals_period_major(
    *, devices: tuple[int, ...], typed_terminal: bool
) -> None:
    """Solving and simulating one type at a time over sharded assets keeps the panel."""
    _require_eight()
    params = {"discount_factor": 0.5}
    rng = np.random.default_rng(5)
    n = 37
    initial = {
        "pref_type": np.where(np.arange(n) % 5 == 0, 2, 0).astype(np.int32),
        "spousal_income": rng.integers(0, 3, n).astype(np.int32),
        "assets": rng.integers(-4, 20, n).astype(float),
        "regime_id": rng.integers(0, 2, n).astype(np.int32),
        "age": np.zeros(n, dtype=float),
    }
    results = {
        schedule: _model(
            devices=devices,
            fixed_type=True,
            budget=None,
            invariant_block_widths={"pref_type": 1},
            schedule=schedule,
            typed_terminal=typed_terminal,
        ).simulate(params=params, initial_conditions=initial, seed=11, log_level="off")
        for schedule in InvariantBlockSchedule
    }
    got = results[InvariantBlockSchedule.BLOCK_MAJOR]
    want = results[InvariantBlockSchedule.PERIOD_MAJOR]

    got_frame, want_frame = got.to_dataframe(), want.to_dataframe()
    assert got_frame.equals(want_frame)
    for column in want_frame.select_dtypes("float").columns:
        assert got_frame[column].to_numpy().tobytes() == (
            want_frame[column].to_numpy().tobytes()
        ), column
    for got_leaf, want_leaf in zip(
        jax.tree.leaves(got.raw_results),
        jax.tree.leaves(want.raw_results),
        strict=True,
    ):
        assert np.asarray(got_leaf).tobytes() == np.asarray(want_leaf).tobytes()


if __name__ == "__main__":
    print(json.dumps(shared_copy_release_traces()))  # noqa: T201 - the child reports its trace on stdout
