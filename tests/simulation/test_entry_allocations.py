"""Numeric entry writes must be admitted before a device payload is allocated."""

import gc
import weakref
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial, partialmethod
from typing import Self, Unpack, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from jax.typing import DTypeLike

import lcm.model as model_module
from _lcm.dtypes import (
    safe_to_float_dtype_with_writer,
    safe_to_int_dtype_with_writer,
)
from _lcm.params.mapping_leaf import MappingLeaf, UserMappingLeaf
from _lcm.params.processing import cast_params_to_canonical_dtypes
from _lcm.params.sequence_leaf import SequenceLeaf, UserSequenceLeaf
from _lcm.simulation import entry_allocations as entry_allocations_module
from _lcm.simulation.entry_allocations import SimulationEntryAllocations
from _lcm.simulation.entry_inputs import (
    SimulationEntryInputs,
    capture_simulation_entry_inputs,
)
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    resident_bytes_by_device,
)
from _lcm.solution.nbegm import _evaluate_probe_fill_rungs
from _lcm.solution.retained_buffers import retained_solution_buffers
from _lcm.typing import FlatParams, FootprintTree, PlacedTree, PytreeValue
from lcm import ExecutionConfig, Model
from lcm.exceptions import ExecutionPlanningError, InvalidParamsError
from tests.simulation._callback_types import (
    InputValidation,
    OperandPlacement,
    SolutionResolution,
)
from tests.solution.test_solution_result import _small_grid_search_inputs
from tests.test_granular_regime_transitions import _build_model, _build_regime


@dataclass(frozen=True, kw_only=True)
class _ForbiddenConversion:
    source: np.ndarray
    original: Callable[..., jax.Array]

    # keyword-only-exempt: library-callback=jax.numpy.asarray
    def __call__(
        self,
        value: npt.ArrayLike,
        dtype: DTypeLike | None = None,
        order: str | None = None,
        *,
        copy: bool | None = None,
        device: jax.Device | jax.sharding.Sharding | None = None,
        out_sharding: jax.NamedSharding | jax.P | None = None,
    ) -> jax.Array:
        if value is self.source:
            raise AssertionError("Numeric device allocation preceded admission")
        return self.original(
            value, dtype, order, copy=copy, device=device, out_sharding=out_sharding
        )


@dataclass(frozen=True, kw_only=True)
class _RecordingWriter:
    owner: SimulationEntryAllocations
    names: list[str]

    def with_written(
        self, *, value: np.ndarray | jax.Array, dtype: np.dtype, name: str
    ) -> tuple[jax.Array, Self]:
        self.names.append(name)
        array, owner = self.owner.with_written(value=value, dtype=dtype, name=name)
        return array, replace(self, owner=owner)


@dataclass(kw_only=True)
class _ResolvedCopies:
    values: FootprintTree | None = None


@dataclass(frozen=True, kw_only=True)
class _ModelUploadInventory:
    expected: DeviceBufferFootprint
    original: Callable[..., frozendict[str, PlacedTree]]
    calls: list[bool]

    def __call__(
        self, **arguments: Unpack[OperandPlacement]
    ) -> frozendict[str, PlacedTree]:
        live = arguments["live_footprint"]
        assert isinstance(live, DeviceBufferFootprint)
        missing = resident_bytes_by_device(
            live=self.expected, arguments=live, devices=tuple(self.expected.spans)
        )
        assert not any(missing.values()), "Model-owned inputs absent before upload"
        self.calls.append(True)
        return self.original(**arguments)


def test_model_owned_inputs_are_charged_before_the_first_upload_with_checks_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing fixed parameters, grids, IDs and ages are live before user uploads."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(device_memory_bytes=2**28)
    )
    params = jax.tree.map(np.asarray, params)
    initial = jax.tree.map(np.asarray, initial)
    assert model.ages is not None
    roots = (
        model.ages.values,
        model.regime_names_to_ids,
        tuple(
            (
                regime.resolved_fixed_params,
                regime.solution.resolved_fixed_params,
                regime.solution._base_state_action_space.states,
                regime.solution._base_state_action_space.actions,
            )
            for regime in model._regimes.values()
        ),
    )
    expected = measure_buffer_footprint(tree=roots)
    assert any(expected.spans.values())
    calls: list[bool] = []
    monkeypatch.setattr(
        entry_allocations_module,
        "place_simulation_arguments",
        _ModelUploadInventory(
            expected=expected,
            original=entry_allocations_module.place_simulation_arguments,
            calls=calls,
        ),
    )
    model.simulate(params=params, initial_conditions=initial, log_level="off")
    assert calls


# keyword-only-exempt: library-callback=functools.partialmethod
def _copy_resolved_values(
    self: Model,
    *,
    observed: _ResolvedCopies,
    original: Callable[
        ..., tuple[model_module._ResolvedSolution, SimulationEntryAllocations | None]
    ],
    **arguments: Unpack[SolutionResolution],
) -> tuple[model_module._ResolvedSolution, SimulationEntryAllocations | None]:
    (values, policies, readers), entry_allocations = original(self, **arguments)
    copied = jax.tree.map(jnp.copy, values)
    jax.block_until_ready(copied)
    original_spans = measure_buffer_footprint(tree=values)
    copied_spans = measure_buffer_footprint(tree=copied)
    assert any(
        resident_bytes_by_device(
            live=copied_spans,
            arguments=original_spans,
            devices=tuple(copied_spans.spans),
        ).values()
    )
    observed.values = copied
    return (copied, policies, readers), entry_allocations


# keyword-only-exempt: library-callback=functools.partialmethod
def _check_resolved_snapshot(
    self: SimulationEntryAllocations,
    *,
    observed: _ResolvedCopies,
    original: Callable[..., DeviceBufferFootprint],
) -> DeviceBufferFootprint:
    snapshot = original(self)
    if observed.values is not None:
        spans = measure_buffer_footprint(tree=observed.values)
        missing = resident_bytes_by_device(
            live=spans, arguments=snapshot, devices=tuple(spans.spans)
        )
        assert not any(missing.values()), "Resolved value copies are absent at entry"
    return snapshot


def _check_preflight_inventory(
    *,
    observed: _ResolvedCopies,
    original: Callable[..., None],
    retained_footprint: DeviceBufferFootprint | None,
    **arguments: Unpack[InputValidation],
) -> None:
    assert retained_footprint is not None
    spans = measure_buffer_footprint(tree=observed.values)
    missing = resident_bytes_by_device(
        live=spans, arguments=retained_footprint, devices=tuple(spans.spans)
    )
    assert not any(missing.values()), "Resolved values are absent from preflight"
    return original(retained_footprint=retained_footprint, **arguments)


def test_resolved_value_copies_remain_charged_before_initial_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller's result and separately validated value views are both live."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(device_memory_bytes=2**28)
    )
    solution = model.solve(params=params, log_level="off")
    observed = _ResolvedCopies()
    monkeypatch.setattr(
        Model,
        "_resolve_solution_result",
        partialmethod(
            _copy_resolved_values,
            observed=observed,
            original=Model._resolve_solution_result,
        ),
    )
    monkeypatch.setattr(
        SimulationEntryAllocations,
        "snapshot",
        partialmethod(
            _check_resolved_snapshot,
            observed=observed,
            original=SimulationEntryAllocations.snapshot,
        ),
    )
    monkeypatch.setattr(
        model_module,
        "validate_simulation_inputs",
        partial(
            _check_preflight_inventory,
            observed=observed,
            original=model_module.validate_simulation_inputs,
        ),
    )
    model.simulate(
        params=params, initial_conditions=initial, solution=solution, log_level="debug"
    )
    assert observed.values is not None


# keyword-only-exempt: library-callback=functools.partialmethod
def _record_padding_dispatch[Result](
    self: jax.stages.Compiled,
    *,
    calls: list[jax.stages.Compiled],
    original: Callable[..., Result],
    **arguments: PytreeValue,
) -> Result:
    calls.append(self)
    return original(self, **arguments)


@pytest.mark.parametrize("stage", ["params", "initial"])
def test_host_numeric_payload_refuses_before_its_first_device_conversion(
    *, stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing residency fits; the canonical destination itself cannot fit."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(
            device_memory_bytes=1 if stage == "params" else 128
        )
    )
    params = jax.tree.map(np.asarray, params)
    initial = {
        name: np.repeat(np.asarray(value), 256) for name, value in initial.items()
    }
    source = params["discount_factor"] if stage == "params" else initial["wealth"]
    assert isinstance(source, np.ndarray)
    assert source.dtype.kind in "fiu"
    entry = capture_simulation_entry_inputs(
        execution=model._execution,
        params=params,
        initial_conditions=initial,
        solution=None,
    )
    assert entry is not None
    assert not entry.arrays
    monkeypatch.setattr(
        jnp, "asarray", _ForbiddenConversion(source=source, original=jnp.asarray)
    )
    with pytest.raises(ExecutionPlanningError, match="budget"):
        model.simulate(params=params, initial_conditions=initial, log_level="off")


def _owner(
    *, budget: int, arrays: tuple[jax.Array, ...] = ()
) -> SimulationEntryAllocations:
    return SimulationEntryAllocations(
        original_inputs=SimulationEntryInputs(arrays=arrays),
        solution=None,
        model_roots=(),
        devices=(jax.devices()[0],),
        budget_bytes=budget,
    )


def test_completed_leaf_is_owned_and_charged_before_the_next_upload() -> None:
    """A completed first leaf cannot disappear from the second leaf's admission."""
    owner = _owner(budget=64)
    first, owner = owner.with_written(
        value=np.arange(4, dtype=np.int32), dtype=np.dtype(np.int32), name="first"
    )
    reference = weakref.ref(first)
    first_footprint = measure_buffer_footprint(tree=first)
    del first
    gc.collect()
    assert reference() is not None
    missing = resident_bytes_by_device(
        live=first_footprint, arguments=owner.snapshot(), devices=owner.devices
    )
    assert all(count == 0 for count in missing.values())
    # Existing first16 fits; second destination28 + transfer scratch28 does not.
    with pytest.raises(ExecutionPlanningError, match="budget"):
        owner.with_written(
            value=np.arange(7, dtype=np.int32), dtype=np.dtype(np.int32), name="second"
        )
    del owner
    gc.collect()
    assert reference() is None


def _buffer_bytes(*, tree: FootprintTree) -> dict[jax.Device, int]:
    """Add up the buffers of a tree by address, independently of the spans."""
    sizes = {
        (shard.device, shard.data.unsafe_buffer_pointer()): shard.data.nbytes
        for leaf in jax.tree.leaves(tree)
        if isinstance(leaf, jax.Array)
        for shard in leaf.addressable_shards
    }
    return {
        device: sum(size for (owner, _), size in sizes.items() if owner is device)
        for device in {owner for owner, _ in sizes}
    }


def test_an_upload_reads_the_unchanged_model_arrays_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Later uploads read the arrays that came in since the previous owner."""
    read: list[int] = []

    def counted(
        *, tree: FootprintTree, measured_ids: frozenset[int] = frozenset()
    ) -> DeviceBufferFootprint:
        read.extend(
            id(leaf)
            for leaf in jax.tree.leaves(tree)
            if isinstance(leaf, jax.Array) and id(leaf) not in measured_ids
        )
        return measure_buffer_footprint(tree=tree, measured_ids=measured_ids)

    def retained_generations() -> tuple[PytreeValue, ...]:
        return (roots, (evicted,))

    monkeypatch.setattr(entry_allocations_module, "measure_buffer_footprint", counted)
    roots = tuple(jnp.full(i + 1, i, dtype=jnp.int32) for i in range(50))
    evicted = jnp.arange(7, dtype=jnp.int32)
    owner = replace(
        _owner(budget=2**20).with_model_roots(roots=roots),
        retained_generation_roots=retained_generations,
    )
    for index in range(3):
        _, owner = owner.with_written(
            value=np.arange(4, dtype=np.int32),
            dtype=np.dtype(np.int32),
            name=f"{index}",
        )
    live = owner.snapshot()
    assert sorted(read.count(id(root)) for root in roots) == [1] * len(roots)
    assert _buffer_bytes(tree=(roots, evicted, owner.pending)) == {
        device: sum(stop - start for start, stop in spans)
        for device, spans in live.spans.items()
    }


@pytest.mark.parametrize("supplied", [False, True])
def test_every_entry_snapshot_of_a_call_counts_all_owned_arrays(
    *, supplied: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In each phase of `simulate` the snapshot equals a full walk of the owner."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(devices=(0,), device_memory_bytes=2**30)
    )
    solution = model.solve(params=params, log_level="off") if supplied else None
    original = SimulationEntryAllocations.snapshot
    phases: list[bool] = []

    def checked(self: SimulationEntryAllocations) -> DeviceBufferFootprint:
        live = original(self)
        owned = (
            self.original_inputs.arrays,
            ()
            if self.solution is None
            else retained_solution_buffers(solution=self.solution),
            self.solve_input_roots(),
        )
        counted = {
            device: sum(stop - start for start, stop in spans)
            for device, spans in live.spans.items()
        }
        phases.append(counted == _buffer_bytes(tree=owned))
        return live

    monkeypatch.setattr(SimulationEntryAllocations, "snapshot", checked)
    model.simulate(
        params=params,
        initial_conditions=initial,
        solution=solution,
        log_level="off",
        seed=0,
    )
    assert len(phases) > 5
    assert all(phases)


def test_profiled_padding_refuses_before_dispatch_and_rechecks_retained_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real padding profile is reused, while each call admits current owners."""
    source = jax.device_put(np.array([1.0, 2.0, -0.0], dtype=np.float32))
    owner = _owner(budget=2**20, arrays=(source,))
    initial = frozendict({"wealth": source})
    padded, count, owner = owner.with_padded(initial_conditions=initial, multiple=4)
    assert count == 3
    np.testing.assert_array_equal(
        padded["wealth"], np.array([1.0, 2.0, -0.0, -0.0], dtype=np.float32)
    )
    assert np.signbit(np.asarray(padded["wealth"])[-1])
    profile = next(iter(owner.operations.cache.values()))
    assert profile.peak_bytes >= source.nbytes + padded["wealth"].nbytes
    owner = owner.with_published(stage="initial", tree=initial)
    del padded
    calls: list[jax.stages.Compiled] = []
    monkeypatch.setattr(
        jax.stages.Compiled,
        "__call__",
        partialmethod(
            _record_padding_dispatch, calls=calls, original=jax.stages.Compiled.__call__
        ),
    )
    owner = replace(owner, budget_bytes=profile.peak_bytes - 1)
    with pytest.raises(ExecutionPlanningError, match="workspace"):
        owner.with_padded(initial_conditions=initial, multiple=4)
    assert calls == []
    owner = replace(owner, budget_bytes=profile.peak_bytes)
    accepted, _, owner = owner.with_padded(initial_conditions=initial, multiple=4)
    assert calls == [profile.executable]
    with pytest.raises(ExecutionPlanningError, match="workspace"):
        owner.with_padded(initial_conditions=initial, multiple=4)
    assert calls == [profile.executable]
    np.testing.assert_array_equal(
        accepted["wealth"], np.array([1.0, 2.0, -0.0, -0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(source, np.array([1.0, 2.0, -0.0], dtype=np.float32))


def test_parameter_memo_and_wrapper_occurrences_keep_their_original_contract() -> None:
    """Top-level sharing survives, while separate nested wrappers still recurse."""
    value = np.array([1, 2, 3], dtype=np.int64)
    first_wrapper = UserMappingLeaf({"numbers": value})
    second_wrapper = UserSequenceLeaf([value])
    flat = cast(
        "FlatParams",
        frozendict(
            {
                "alive": frozendict(
                    {
                        "utility__first": value,
                        "utility__shared": value,
                        "utility__mapping": first_wrapper,
                        "utility__sequence": second_wrapper,
                    }
                )
            }
        ),
    )
    owner = _owner(budget=2**20)
    writer = _RecordingWriter(owner=owner, names=[])
    result, writer = cast_params_to_canonical_dtypes(
        flat_params=flat, array_writer=writer
    )
    assert len(writer.names) == 3
    leaves = result["alive"]
    assert leaves["utility__first"] is leaves["utility__shared"]
    assert isinstance(leaves["utility__mapping"], MappingLeaf)
    assert isinstance(leaves["utility__sequence"], SequenceLeaf)
    for leaf in jax.tree.leaves(result):
        assert isinstance(leaf, jax.Array)
        assert leaf.dtype == np.dtype(np.int32)
        np.testing.assert_array_equal(leaf, [1, 2, 3])


def test_no_padding_and_aligned_boolean_inputs_keep_identity() -> None:
    """No-op contracts do not allocate a replacement mapping or Boolean leaf."""
    source = jax.device_put(np.array([True, False, True]))
    initial = frozendict({"regime_id": jnp.array([0, 0, 0], dtype=jnp.int32)})
    owner = _owner(budget=2**20, arrays=(source,))
    result, owner = owner.with_written(
        value=source, dtype=np.dtype(np.bool_), name="flag"
    )
    assert result is source
    padded, count, owner = owner.with_padded(initial_conditions=initial, multiple=3)
    assert padded is initial
    assert count == 3
    assert not owner.operations.cache


def test_original_dtype_refusals_happen_before_the_writer_runs() -> None:
    """Range and unsupported-type errors retain their original qualified names."""
    owner = _owner(budget=2**20)
    writer = _RecordingWriter(owner=owner, names=[])
    with pytest.raises(ValueError, match="regime_id: int32 overflow"):
        safe_to_int_dtype_with_writer(
            value=np.array([2**31], dtype=np.int64),
            name="regime_id",
            array_writer=writer,
        )
    invalid = cast(
        "FlatParams",
        frozendict({"alive": frozendict({"utility__bad": np.array([1j])})}),
    )
    with pytest.raises(InvalidParamsError, match="alive__utility__bad"):
        cast_params_to_canonical_dtypes(flat_params=invalid, array_writer=writer)
    assert writer.names == []
    large = np.array([1e40], dtype=np.float64)
    if jax.config.jax_enable_x64:
        actual, writer = safe_to_float_dtype_with_writer(
            value=large, name="large", array_writer=writer
        )
        np.testing.assert_array_equal(actual, large)
    else:
        with pytest.raises(OverflowError, match="large: float32 overflow"):
            safe_to_float_dtype_with_writer(
                value=large, name="large", array_writer=writer
            )
        assert writer.names == []


def test_profile_cache_does_not_prolong_released_entry_owners() -> None:
    """Ready padding outputs are call-owned, and compiled profiles retain no arrays."""
    source = jax.device_put(np.array([1, 2, 3], dtype=np.int32))
    owner = _owner(budget=2**20, arrays=(source,))
    initial = frozendict({"state": source})
    padded, _, owner = owner.with_padded(initial_conditions=initial, multiple=4)
    operations = owner.operations
    references = (weakref.ref(source), weakref.ref(padded["state"]), weakref.ref(owner))
    del source, initial, padded, owner
    gc.collect()
    assert len(operations.cache) == 1
    assert all(reference() is None for reference in references)


@pytest.mark.parametrize("role", ["seed", "taste_shock_seed"])
def test_caller_random_root_is_charged_before_first_upload(
    *, role: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Caller random roots stay in current residency before uploads and auto-solve."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(device_memory_bytes=2**28)
    )
    params = jax.tree.map(np.asarray, params)
    initial = jax.tree.map(np.asarray, initial)
    root = jax.random.key(11)
    expected = measure_buffer_footprint(tree=root)
    assert any(expected.spans.values())
    calls: list[bool] = []
    monkeypatch.setattr(
        entry_allocations_module,
        "place_simulation_arguments",
        _ModelUploadInventory(
            expected=expected,
            original=entry_allocations_module.place_simulation_arguments,
            calls=calls,
        ),
    )
    model.simulate(
        params=params,
        initial_conditions=initial,
        log_level="off",
        seed=root if role == "seed" else None,
        taste_shock_seed=root if role == "taste_shock_seed" else None,
    )
    assert calls


def test_a_threaded_cast_returns_the_owner_holding_every_leaf_it_placed() -> None:
    """Deep code hands the owner back; what it placed is charged through it."""
    owner = _owner(budget=2**20)
    flat = cast(
        "FlatParams",
        frozendict(
            {
                "alive": frozendict(
                    {
                        "utility__numbers": np.array([1, 2, 3], dtype=np.int64),
                        "utility__scale": 2.0,
                    }
                )
            }
        ),
    )
    result, returned = cast_params_to_canonical_dtypes(
        flat_params=flat, array_writer=owner
    )
    leaves = jax.tree.leaves(result)
    assert len(leaves) == 2
    assert all(any(leaf is held for held in returned.pending) for leaf in leaves)
    placed = measure_buffer_footprint(tree=tuple(leaves))
    assert not any(
        resident_bytes_by_device(
            live=placed, arguments=returned.snapshot(), devices=tuple(placed.spans)
        ).values()
    ), "the returned owner's snapshot covers every placed leaf"
    plain, absent = cast_params_to_canonical_dtypes(flat_params=flat, array_writer=None)
    assert absent is None
    for leaf, expected in zip(leaves, jax.tree.leaves(plain), strict=True):
        np.testing.assert_array_equal(leaf, expected)


def _write_then_fail_first_rung(
    *,
    owner: SimulationEntryAllocations,
    placed: list[jax.Array],
    array_floats: bool,
    array_rank: int,
    leaf_rank: int,
) -> tuple[DeviceBufferFootprint, SimulationEntryAllocations]:
    """Place one leaf on every rung; the first rung then fails as a probe may."""
    array, written = owner.with_written(
        value=np.arange(4, dtype=np.int32), dtype=np.dtype(np.int32), name="rung"
    )
    placed.append(array)
    if (array_floats, array_rank, leaf_rank) == (False, 1, 1):
        raise TypeError("the first fill shape does not fit the probe")
    return written.snapshot(), written


def test_a_failed_probe_rung_leaves_no_placement_in_the_next_owner() -> None:
    """A rung that raises is retried from the owner before it, not one it changed."""
    owner = _owner(budget=2**20)
    placed: list[jax.Array] = []
    _, returned = _evaluate_probe_fill_rungs(
        evaluate=partial(_write_then_fail_first_rung, owner=owner, placed=placed),
        materializer=owner,
    )
    failed, kept = placed
    assert not any(failed is held for held in returned.pending)
    assert any(kept is held for held in returned.pending)
    assert not any(failed is held for held in owner.pending)
    reference = weakref.ref(failed)
    del failed, placed
    assert reference() is None, "nothing holds the failed rung's placement"


def test_solve_parameters_are_placed_in_regime_id_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each regime's parameters are placed in the order of the regime ids.

    The ids declare `work`, `retired`, `dead`; sorted names would place `dead`
    first. Each placement is charged against the ones before it, so the order
    decides which namespace a tight budget refuses.
    """
    model = _build_model(work=_build_regime())
    flat = cast(
        "FlatParams",
        frozendict(
            {
                name: frozendict({"utility__weight": jnp.asarray(value)})
                for name, value in (("dead", 0.0), ("retired", 1.0), ("work", 2.0))
            }
        ),
    )
    placed: list[str] = []
    native_place = entry_allocations_module.place_simulation_arguments

    def observe(
        **kwargs: Unpack[OperandPlacement],
    ) -> frozendict[str, PlacedTree]:
        (values,) = kwargs["arguments"].values()
        placed.extend(name for name, params in flat.items() if params is values)
        return native_place(**kwargs)

    monkeypatch.setattr(entry_allocations_module, "place_simulation_arguments", observe)

    _owner(budget=100_000_000).with_solve_parameters(
        flat_params=flat, regimes=model._regimes
    )

    assert placed == ["work", "retired", "dead"]


@pytest.mark.parametrize("integer", [False, True])
def test_validated_device_input_keeps_its_admitted_buffer(*, integer: bool) -> None:
    """A host range check must not create another live device allocation."""
    source = jnp.arange(32, dtype=jnp.int32 if integer else jnp.asarray(1.0).dtype)
    owner = _owner(budget=source.nbytes, arrays=(source,))
    convert = (
        safe_to_int_dtype_with_writer if integer else safe_to_float_dtype_with_writer
    )
    result, held = convert(value=source, name="state", array_writer=owner)
    assert result is source
    assert held.pending[-1] is source
    assert held.snapshot().spans == owner.snapshot().spans


@pytest.mark.parametrize("retained", [False, True])
def test_probe_retry_charges_only_live_placements(*, retained: bool) -> None:
    """A failed child dies before retry, but a retained parent stays charged."""
    owner = _owner(budget=64)
    if retained:
        _, owner = owner.with_written(
            value=np.arange(4, dtype=np.int32), dtype=np.dtype(np.int32), name="held"
        )
    attempts: list[int] = []
    live_at_retry: list[bool] = []
    failed: list[weakref.ReferenceType[jax.Array]] = []

    def evaluate(
        *, array_floats: bool, array_rank: int, leaf_rank: int
    ) -> tuple[jax.Array, SimulationEntryAllocations]:
        del array_floats, array_rank
        attempts.append(leaf_rank)
        if len(attempts) == 1:
            leaf, child = owner.with_written(
                value=np.arange(4, dtype=np.int32),
                dtype=np.dtype(np.int32),
                name="first",
            )
            failed.append(weakref.ref(leaf))
            assert child.pending[-1] is leaf
            raise TypeError("incompatible probe shape")
        live_at_retry.append(failed[0]() is not None)
        return owner.with_written(
            value=np.arange(7, dtype=np.int32), dtype=np.dtype(np.int32), name="next"
        )

    enabled = gc.isenabled()
    gc.disable()
    try:
        if retained:
            with pytest.raises(ExecutionPlanningError, match="budget"):
                _evaluate_probe_fill_rungs(evaluate=evaluate, materializer=owner)
        else:
            leaf, returned = _evaluate_probe_fill_rungs(
                evaluate=evaluate, materializer=owner
            )
            assert returned.pending[-1] is leaf
        assert attempts == [1, 2]
        assert live_at_retry == [False]
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize(
    "error", [MemoryError(), jax.errors.JaxRuntimeError("RESOURCE_EXHAUSTED: device")]
)
def test_probe_never_retries_resource_failure(error: Exception) -> None:
    attempts: list[int] = []

    def evaluate(*, array_floats: bool, array_rank: int, leaf_rank: int) -> None:
        del array_floats, array_rank
        attempts.append(leaf_rank)
        raise error

    with pytest.raises(type(error)):
        _evaluate_probe_fill_rungs(evaluate=evaluate, materializer=_owner(budget=64))
    assert attempts == [1]


def test_probe_reports_first_shape_failure_when_all_rungs_fail() -> None:
    attempts: list[int] = []

    def evaluate(*, array_floats: bool, array_rank: int, leaf_rank: int) -> None:
        del array_floats, array_rank
        attempts.append(leaf_rank)
        if len(attempts) == 1:
            raise TypeError("expected a matrix")
        raise ValueError("later failure")

    with pytest.raises(TypeError, match="expected a matrix"):
        _evaluate_probe_fill_rungs(evaluate=evaluate, materializer=_owner(budget=64))
    assert len(attempts) > 1
