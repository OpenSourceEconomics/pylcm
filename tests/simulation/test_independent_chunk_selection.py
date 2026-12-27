"""Bounded selector controls and measured helper-profile owner admission."""

import gc
import weakref
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Literal, NotRequired, TypedDict, Unpack

import jax
import jax.numpy as jnp
import pytest

from _lcm.engine import Regime
from _lcm.execution import workspace_planning
from _lcm.execution.core_program import (
    CoreExecutionRequirements,
    ReducedAxis,
    TiledOutputAxis,
)
from _lcm.simulation import chunk_admission as admission
from _lcm.simulation.chunk_planning import (
    IndependentChunkReceipt,
    OverBudgetStage,
    SimulationChunkPlan,
    SimulationChunkProfile,
    SimulationStageProfile,
    StageBudget,
    _required_bytes,
)
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    resident_bytes_by_device,
)
from _lcm.simulation.simulate import _lookup_values_from_indices
from lcm.exceptions import ExecutionPlanningError


class WidthCandidateInputs(TypedDict):
    axes: tuple[
        workspace_planning.ReducedAxis | workspace_planning.TiledOutputAxis, ...
    ]
    fixed_widths: NotRequired[frozendict[str, int]]
    budget_bytes: NotRequired[int | None]
    width_ceilings: NotRequired[frozendict[str, int]]
    covered_axes: NotRequired[frozenset[str]]


def test_common_axes_follow_program_declarations_across_regimes_and_periods() -> None:
    """A later reduction still precedes agent tiling when sizing the workspace."""

    def program(*names: str) -> SimpleNamespace:
        return SimpleNamespace(
            requirements=CoreExecutionRequirements(
                reduced_axes=tuple(
                    ReducedAxis(
                        name=name,
                        coordinate_names=(name,),
                        coordinate_extents=(8,),
                        canonical_order="c",
                        reduction=_MaxReduction(),
                        width_keyword=name,
                    )
                    for name in names
                ),
                tiled_axes=(
                    TiledOutputAxis(
                        name="agent", state_names=(), extent=1, width_keyword="tile"
                    ),
                ),
            )
        )

    def regime(*, identifier: int, decisions: dict[int, SimpleNamespace]) -> Regime:
        programs = SimpleNamespace(
            policy_prepare={},
            decision=decisions,
            transition={},
            route={},
            gate_fold={},
            gate_route={},
        )
        result = object.__new__(Regime)
        object.__setattr__(result, "regime_id", identifier)
        object.__setattr__(result, "active_periods", (0, 1))
        object.__setattr__(result, "simulation", SimpleNamespace(programs=programs))
        return result

    first = regime(
        identifier=0,
        decisions={1: program("z", "x"), 0: program("z", "y")},
    )
    second = regime(identifier=1, decisions={0: program("w")})
    axes = admission._common_axes(
        regimes=frozendict({"second": second, "first": first}), n_agents=16
    )
    assert tuple(axis.name for axis in axes) == ("z", "y", "x", "w", "agent")
    assert axes[-1].extent == 16


def _selector(
    *,
    monkeypatch: pytest.MonkeyPatch,
    costs: dict[tuple[int, int], int],
    pinned_agent: int | None = None,
    pinned_action: int | None = None,
    population: int = 6,
) -> tuple[admission._ChunkProfiler, list[SimulationChunkProfile]]:
    """Supply typed profile shells with scalar costs; execute no numerical body."""
    device = jax.devices()[0]
    pins = {} if pinned_agent is None else {"agent": pinned_agent}
    if pinned_action is not None:
        pins["action_product"] = pinned_action
    # Only fields consumed by the selector are populated. No fake executable is
    # used to claim native compiler memory or ownership coverage.
    profiler = object.__new__(admission._ChunkProfiler)
    for name, value in {
        "runtime": SimpleNamespace(
            execution=SimpleNamespace(
                device_memory_bytes=100,
                axis_widths=frozendict(pins),
                axis_width_ceilings=frozendict({}),
                device_memory_cap_note=lambda: "",
            )
        ),
        "population": population,
        "original_population": population,
        "regimes": frozendict({}),
        "resident": frozendict({device: 5}),
        "devices": (device,),
        "log_level": "off",
        "runtime_checks": True,
    }.items():
        object.__setattr__(profiler, name, value)

    def common_axes(
        *, regimes: Mapping[str, Regime], n_agents: int
    ) -> tuple[TiledOutputAxis, ...]:
        del regimes
        return tuple(
            TiledOutputAxis(
                name=name, state_names=(name,), extent=extent, width_keyword=name
            )
            for name, extent in (("agent", n_agents), ("action_product", 8))
        )

    monkeypatch.setattr(admission, "_common_axes", common_axes)
    original_widths = admission.workspace_width_candidates

    def no_cartesian(
        **kwargs: Unpack[WidthCandidateInputs],
    ) -> tuple[frozendict[str, int], ...]:
        assert kwargs["budget_bytes"] is None
        return original_widths(**kwargs)

    monkeypatch.setattr(admission, "workspace_width_candidates", no_cartesian)
    profiles = []

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def profile_widths(
        _self: admission._ChunkProfiler, *, n_agents: int, widths: Mapping[str, int]
    ) -> SimulationChunkProfile:
        stage = object.__new__(SimulationStageProfile)
        for name, value in {
            "name": "synthetic",
            "devices": (device,),
            "reservation_bytes": 10,
            "peak_bytes": 10,
        }.items():
            object.__setattr__(stage, name, value)
        profile = SimulationChunkProfile(
            n_agents=n_agents,
            padded_population=-(-population // n_agents) * n_agents,
            stages=(stage,),
            fixed_reservation=frozendict(
                {device: costs[n_agents, widths["action_product"]]}
            ),
            output_reservation=frozendict({device: 5}),
            axis_widths=frozendict(widths),
        )
        profiles.append(profile)
        return profile

    monkeypatch.setattr(admission._ChunkProfiler, "profile_widths", profile_widths)
    return profiler, profiles


def test_independent_admits_a_fitting_largest_candidate_with_one_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fitting whole-population candidate is the only profile taken."""
    profiler, profiles = _selector(monkeypatch=monkeypatch, costs={(6, 8): 45})
    selected = admission._plan_independent_chunks(profiler=profiler, alignment=1)
    assert selected.profile is profiles[0]
    assert [dict(p.axis_widths) for p in profiles] == [
        {"agent": 6, "action_product": 8}
    ]
    receipt = selected.receipt
    assert receipt is not None
    assert len(receipt.attempts) == 1
    assert [attempt.admitted for attempt in receipt.attempts] == [True]
    assert receipt.frontier_version == 5
    assert receipt.unique_backend_compile_requests is None
    assert receipt.attempts[0].devices[0].required_bytes == 65


def test_independent_bootstrap_map_keeps_the_outer_extent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profiler, profiles = _selector(
        monkeypatch=monkeypatch, costs={(6, 8): 90, (6, 4): 40}
    )
    selected = admission._plan_independent_chunks(profiler=profiler, alignment=1)
    assert [(p.n_agents, p.axis_widths["action_product"]) for p in profiles] == [
        (6, 8),
        (6, 4),
    ]
    assert selected.profile is profiles[1]
    assert selected.receipt is not None
    assert [attempt.admitted for attempt in selected.receipt.attempts] == [False, True]
    assert selected.receipt.stopping_reason == "bootstrap width map admitted"


@pytest.mark.parametrize("population", [2, 4, 6])
def test_independent_pins_admit_the_largest_candidate_with_one_profile(
    *, monkeypatch: pytest.MonkeyPatch, population: int
) -> None:
    profiler, profiles = _selector(
        monkeypatch=monkeypatch,
        costs={(2, 3): 30, (4, 3): 40, (6, 3): 45},
        pinned_action=3,
        population=population,
    )
    selected = admission._plan_independent_chunks(profiler=profiler, alignment=1)
    assert [p.n_agents for p in profiles] == [population]
    assert all(
        p.axis_widths == {"agent": population, "action_product": 3} for p in profiles
    )
    assert selected.receipt is not None
    assert selected.receipt.selected_agents == population


def test_independent_pinned_widths_refuse_after_one_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixed widths leave nothing to try once refused, whatever the population."""
    profiler, profiles = _selector(
        monkeypatch=monkeypatch, costs={(2, 3): 90}, pinned_agent=2, pinned_action=3
    )
    with pytest.raises(ExecutionPlanningError, match="1 candidates profiled"):
        admission._plan_independent_chunks(profiler=profiler, alignment=1)
    assert len(profiles) == 1


def test_independent_bounded_refusal_does_not_probe_larger_or_intermediate_maps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profiler, profiles = _selector(
        monkeypatch=monkeypatch, costs={(6, 8): 90, (6, 4): 100}
    )
    with pytest.raises(ExecutionPlanningError, match="needs 110 bytes, 10 of them"):
        admission._plan_independent_chunks(profiler=profiler, alignment=1)
    assert [(p.n_agents, p.axis_widths["action_product"]) for p in profiles] == [
        (6, 8),
        (6, 4),
    ]


def test_independent_invalid_larger_metadata_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profiler, profiles = _selector(monkeypatch=monkeypatch, costs={(6, 8): -1})
    with pytest.raises(ExecutionPlanningError, match="nonnegative integer"):
        admission._plan_independent_chunks(profiler=profiler, alignment=1)
    assert len(profiles) == 0


def test_selected_plan_does_not_retain_transient_profiler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profiler, _ = _selector(monkeypatch=monkeypatch, costs={(6, 8): 45})
    transient = weakref.ref(profiler)
    selected = admission._plan_independent_chunks(profiler=profiler, alignment=1)
    del profiler
    gc.collect()
    assert transient() is None
    assert selected.receipt is not None
    assert len(selected.receipt.attempts) == 1


def test_single_agent_chunk_retains_agent_pin_without_manufacturing_axis() -> None:
    choices = admission._starting_width_maps(
        axes=(), configured=frozendict({"agent": 1}), ceilings=frozendict({})
    )
    assert choices == ({"agent": 1},)


def test_independent_actual_profiles_recheck_live_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise independent selection/require_chunk with real helper profiles.

    The represented bank below is explicit test storage, not a complete model's
    profiler inventory. This tests measured-cost admission and fresh owners;
    whole-model shape/lifetime coverage lives in the public cohort tests.
    """
    device = jax.devices()[0]
    layout = jax.sharding.make_single_device_sharding(device)
    grid = jax.device_put(jnp.asarray([1.0, 3.0, 7.0]), layout)
    originals = jax.device_put(jnp.zeros(256, dtype=jnp.int32), layout)
    operations = ProfiledSimulationOperations()
    bank_bytes = 2 * originals.size * grid.dtype.itemsize
    profiles = {}
    for width in (64, 128, 256):
        prepared = operations.prepare_abstract(
            function=_lookup_values_from_indices,
            arguments=frozendict(
                {
                    "flat_indices": jax.ShapeDtypeStruct(
                        (width,), jnp.int32, sharding=layout
                    ),
                    "grids": (
                        jax.ShapeDtypeStruct(grid.shape, grid.dtype, sharding=layout),
                    ),
                }
            ),
            agent_arg_names=("flat_indices",),
            devices=(device,),
        )
        profiles[width] = SimulationChunkProfile(
            n_agents=width,
            padded_population=256,
            stages=(
                SimulationStageProfile(
                    name="decode_actions",
                    executable=prepared.executable,
                    devices=(device,),
                    memory=prepared.memory,
                ),
            ),
            fixed_reservation=frozendict({device: width * originals.dtype.itemsize}),
            output_reservation=frozendict({device: bank_bytes}),
            axis_widths=frozendict({"agent": 64}),
        )
    live = measure_buffer_footprint(tree=(grid, originals, originals))
    resident = resident_bytes_by_device(
        live=live,
        arguments=DeviceBufferFootprint(spans=frozendict({})),
        devices=(device,),
    )
    assert resident[device] == grid.nbytes + originals.nbytes
    totals = {
        width: _required_bytes(profile=profile, resident=resident, devices=(device,))[
            device
        ]
        for width, profile in profiles.items()
    }
    assert totals[256] > totals[128] > totals[64]
    profiler = object.__new__(admission._ChunkProfiler)
    for name, value in {
        "runtime": SimpleNamespace(
            execution=SimpleNamespace(
                device_memory_bytes=totals[64],
                axis_widths=frozendict({"agent": 64}),
                axis_width_ceilings=frozendict({}),
                device_memory_cap_note=lambda: "",
            )
        ),
        "population": 256,
        "original_population": 256,
        "regimes": frozendict({}),
        "resident": resident,
        "devices": (device,),
        "log_level": "off",
        "runtime_checks": True,
    }.items():
        object.__setattr__(profiler, name, value)
    requested = []

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def profile_widths(
        _self: admission._ChunkProfiler, *, n_agents: int, widths: Mapping[str, int]
    ) -> SimulationChunkProfile:
        assert widths == {"agent": 64}
        requested.append(n_agents)
        return profiles[n_agents]

    monkeypatch.setattr(admission._ChunkProfiler, "profile_widths", profile_widths)
    plan = admission._plan_independent_chunks(profiler=profiler, alignment=1)
    assert requested == [64]
    assert plan.profile is profiles[64]
    assert plan.required_bytes[device] == totals[64]
    memory = SimulationMemory.open(
        budget_bytes=totals[64],
        devices=(device,),
        agent_devices=(device,),
        operations=operations,
        inputs=live,
    )
    # require_chunk consumes no call-input methods, but owns the selected plan.
    chunks = object.__new__(admission.PreparedSimulationChunks)
    object.__setattr__(chunks, "plan", plan)
    object.__setattr__(chunks, "admitted_inputs", live)
    chunks.require_chunk(memory=memory)
    extra = jax.device_put(jnp.ones(1, dtype=jnp.uint8), layout)
    memory = memory.with_derived(tree=extra)
    with pytest.raises(ExecutionPlanningError, match="no longer fits"):
        chunks.require_chunk(memory=memory)
    object.__setattr__(
        profiler,
        "resident",
        resident_bytes_by_device(
            live=memory.snapshot(),
            arguments=DeviceBufferFootprint(spans=frozendict({})),
            devices=(device,),
        ),
    )
    with pytest.raises(
        ExecutionPlanningError, match="No simulation chunk of 64 agents"
    ):
        admission._plan_independent_chunks(profiler=profiler, alignment=1)
    memory = memory.with_derived(tree=())
    del extra
    gc.collect()
    chunks.require_chunk(memory=memory)
    object.__setattr__(profiler, "resident", resident)
    recovered = admission._plan_independent_chunks(profiler=profiler, alignment=1)
    assert recovered.profile is profiles[64]
    transient = weakref.ref(profiler)
    del profiler
    gc.collect()
    assert transient() is None
    assert recovered.required_bytes[device] == totals[64]


@pytest.mark.parametrize(
    ("population", "alignment", "configured", "ceilings", "expected"),
    [
        (226848, 8, {}, {}, 226848),
        (226848, 8, {"agent": 2048}, {}, 2048),
        (226848, 3, {"agent": 2048}, {}, 2049),
        (401, 1, {}, {"agent": 200}, 200),
        (401, 1, {"agent": 300}, {"agent": 200}, 200),
        (7, 1, {"agent": 200, "cell": 2}, {"cell": 3}, 7),
    ],
)
def test_outer_chunk_holds_everyone_unless_an_agent_width_or_ceiling_is_smaller(
    *,
    population: int,
    alignment: int,
    configured: dict[str, int],
    ceilings: dict[str, int],
    expected: int,
) -> None:
    assert (
        admission._outer_chunk_agents(
            population=population,
            alignment=alignment,
            configured=frozendict(configured),
            ceilings=frozendict(ceilings),
        )
        == expected
    )


def test_independent_reports_the_full_map_when_it_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profiler, _ = _selector(monkeypatch=monkeypatch, costs={(6, 8): 45})
    selected = admission._plan_independent_chunks(profiler=profiler, alignment=1)
    assert selected.receipt is not None
    assert selected.receipt.selected_agents == 6
    assert selected.receipt.stopping_reason == "full width map admitted"


class _UnpinnedTile:
    """Synthetic forward programs over one agent axis and a 3 x 50 x 40 action product.

    A profile's fixed reservation is its block size, agent tile times action block,
    so a tile is admitted when that block fits what the budget leaves after the
    resident, output and stage bytes. `refused_agent_tiles` names agent tiles whose
    reservation exceeds the budget whatever their block, to model memory that is not
    monotone in the tile. No width is pinned.
    """

    def __init__(
        self,
        *,
        monkeypatch: pytest.MonkeyPatch,
        population: int,
        max_block: int,
        refused_agent_tiles: frozenset[int] = frozenset(),
        axis_widths: Mapping[str, int] = frozendict({}),
        axis_width_ceilings: Mapping[str, int] = frozendict({}),
    ) -> None:
        device = jax.devices()[0]
        self.calls: list[dict[str, int]] = []
        self.profiler = object.__new__(admission._ChunkProfiler)
        for name, value in {
            "runtime": SimpleNamespace(
                execution=SimpleNamespace(
                    device_memory_bytes=max_block + 20,
                    axis_widths=frozendict(axis_widths),
                    axis_width_ceilings=frozendict(axis_width_ceilings),
                    device_memory_cap_note=lambda: "",
                )
            ),
            "population": population,
            "original_population": population,
            "regimes": frozendict({}),
            "resident": frozendict({device: 5}),
            "devices": (device,),
            "log_level": "off",
            "runtime_checks": True,
        }.items():
            object.__setattr__(self.profiler, name, value)

        def common_axes(
            *, regimes: Mapping[str, Regime], n_agents: int
        ) -> tuple[ReducedAxis | TiledOutputAxis, ...]:
            del regimes
            return (
                ReducedAxis(
                    name="action_product",
                    coordinate_names=("work", "save", "effort"),
                    coordinate_extents=(3, 50, 40),
                    canonical_order="c",
                    reduction=_MaxReduction(),
                    width_keyword="action_width",
                ),
                TiledOutputAxis(
                    name="agent",
                    state_names=("agent",),
                    extent=n_agents,
                    width_keyword="agent_width",
                ),
            )

        monkeypatch.setattr(admission, "_common_axes", common_axes)
        calls = self.calls

        # keyword-only-exempt: library-callback=Python.descriptor_binding
        def profile_widths(
            _self: admission._ChunkProfiler,
            *,
            n_agents: int,
            widths: Mapping[str, int],
        ) -> SimulationChunkProfile:
            calls.append(dict(widths))
            stage = object.__new__(SimulationStageProfile)
            for name, value in {
                "name": "synthetic",
                "devices": (device,),
                "reservation_bytes": 10,
                "peak_bytes": 10,
            }.items():
                object.__setattr__(stage, name, value)
            return SimulationChunkProfile(
                n_agents=n_agents,
                padded_population=-(-population // n_agents) * n_agents,
                stages=(stage,),
                fixed_reservation=frozendict(
                    {
                        device: max_block + 1
                        if widths["agent"] in refused_agent_tiles
                        else widths["agent"] * widths["action_product"]
                    }
                ),
                output_reservation=frozendict({device: 5}),
                axis_widths=frozendict(widths),
            )

        monkeypatch.setattr(admission._ChunkProfiler, "profile_widths", profile_widths)

    def select(self) -> SimulationChunkPlan:
        return admission._plan_independent_chunks(profiler=self.profiler, alignment=1)


class _MaxReduction:
    @property
    def semantic_key(self) -> str:
        return "test-max"

    @property
    def exactness(self) -> Literal["exact"]:
        """Return `"exact"`: a maximum is order independent."""
        return "exact"


@pytest.mark.parametrize(
    ("max_block", "agent_width"),
    [(2048 * 6000, 2048), (512 * 6000, 512), (64 * 6000, 64)],
)
def test_unpinned_agent_tile_narrows_while_the_action_product_stays_whole(
    *, monkeypatch: pytest.MonkeyPatch, max_block: int, agent_width: int
) -> None:
    """The widest power-of-two agent tile that fits beside the whole product wins."""
    tile = _UnpinnedTile(monkeypatch=monkeypatch, population=4000, max_block=max_block)
    assert dict(tile.select().profile.axis_widths) == {
        "action_product": 6000,
        "agent": agent_width,
    }


@pytest.mark.parametrize(
    ("max_block", "agent_widths"),
    [
        (2048 * 6000, [4000, 64, 512, 1024, 2048]),
        (512 * 6000, [4000, 64, 512, 1024]),
        (64 * 6000, [4000, 64, 512, 128]),
    ],
)
def test_unpinned_agent_walk_profiles_the_floor_then_bisects_the_tiles(
    *, monkeypatch: pytest.MonkeyPatch, max_block: int, agent_widths: list[int]
) -> None:
    """After the floor, tiles are bisected between it and the refused full width."""
    tile = _UnpinnedTile(monkeypatch=monkeypatch, population=4000, max_block=max_block)
    tile.select()
    assert tile.calls == [
        {"action_product": 6000, "agent": width} for width in agent_widths
    ]


@pytest.mark.parametrize(
    ("population", "expected"),
    [
        (
            4000,
            [
                {"action_product": 6000, "agent": 4000},
                {"action_product": 6000, "agent": 64},
                {"action_product": 64, "agent": 1024},
            ],
        ),
        (
            64,
            [
                {"action_product": 6000, "agent": 64},
                {"action_product": 64, "agent": 32},
            ],
        ),
    ],
)
def test_unpinned_action_product_narrows_once_the_floor_agent_tile_is_refused(
    *,
    monkeypatch: pytest.MonkeyPatch,
    population: int,
    expected: list[dict[str, int]],
) -> None:
    """Without a fitting floor tile the conservative bootstrap map is profiled."""
    tile = _UnpinnedTile(
        monkeypatch=monkeypatch, population=population, max_block=64 * 6000 - 1
    )
    tile.select()
    assert tile.calls == expected


def test_unpinned_agent_bisection_selects_only_a_profiled_admitted_tile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused middle tile ends the search below it, never at an unprofiled tile."""
    tile = _UnpinnedTile(
        monkeypatch=monkeypatch,
        population=4000,
        max_block=2048 * 6000,
        refused_agent_tiles=frozenset({512}),
    )
    assert dict(tile.select().profile.axis_widths) == {
        "action_product": 6000,
        "agent": 256,
    }


@pytest.mark.parametrize(
    ("axis_widths", "axis_width_ceilings"),
    [({"action_product": 1000}, {}), ({}, {"action_product": 1000})],
)
def test_unpinned_agent_tiles_keep_a_pinned_or_capped_action_width(
    *,
    monkeypatch: pytest.MonkeyPatch,
    axis_widths: dict[str, int],
    axis_width_ceilings: dict[str, int],
) -> None:
    """Every narrowed map keeps the starting map's action width, not the extent."""
    tile = _UnpinnedTile(
        monkeypatch=monkeypatch,
        population=4000,
        max_block=2048 * 1000,
        axis_widths=axis_widths,
        axis_width_ceilings=axis_width_ceilings,
    )
    tile.select()
    assert {call["action_product"] for call in tile.calls} == {1000}


def test_chunk_receipts_keep_widths_by_name_including_pins_absent_from_axes(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unrelated solve pin has no position among the forward axes."""
    tile = _UnpinnedTile(
        monkeypatch=monkeypatch,
        population=4000,
        max_block=2048 * 6000,
        axis_widths={"solve_only": 7},
    )
    plan = tile.select()
    receipt = plan.receipt
    assert receipt is not None
    assert receipt.axis_widths == plan.profile.axis_widths
    assert receipt.axis_widths["solve_only"] == 7
    assert len(receipt.attempts) == len(tile.calls)
    for attempt, widths in zip(receipt.attempts, tile.calls, strict=True):
        assert isinstance(attempt.axis_widths, frozendict)
        assert attempt.axis_widths == widths


def _narrowed_receipt(*, monkeypatch: pytest.MonkeyPatch) -> IndependentChunkReceipt:
    """Return the receipt of a plan that admits a 2,048-agent tile."""
    tile = _UnpinnedTile(
        monkeypatch=monkeypatch, population=4000, max_block=2048 * 6000
    )
    receipt = tile.select().receipt
    assert receipt is not None
    return receipt


def test_unpinned_narrowed_tile_receipt_states_its_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt = _narrowed_receipt(monkeypatch=monkeypatch)
    assert receipt.stopping_reason == (
        "agent tile narrowed; every other axis kept at its starting-map width"
    )


def test_unpinned_narrowed_tile_receipt_records_attempts_in_profile_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt = _narrowed_receipt(monkeypatch=monkeypatch)
    assert [
        (attempt.n_agents, dict(attempt.axis_widths)["agent"], attempt.admitted)
        for attempt in receipt.attempts
    ] == [
        (4000, 4000, False),
        (4000, 64, True),
        (4000, 512, True),
        (4000, 1024, True),
        (4000, 2048, True),
    ]


@pytest.mark.parametrize(("resident", "holds"), [(41, True), (40, False), (0, False)])
def test_a_remembered_refusal_holds_only_while_its_program_does_not_fit(
    *, resident: int, holds: bool
) -> None:
    """A 60-byte program fits a 100-byte budget once at most 40 bytes are in use."""
    device = jax.devices()[0]
    refusal = OverBudgetStage(name="decision", reservation_bytes=60, devices=(device,))
    budget = StageBudget.beside(
        budget_bytes=100, resident=frozendict({device: resident})
    )
    assert admission._entry_still_holds(refusal, stage_budget=budget) is holds
