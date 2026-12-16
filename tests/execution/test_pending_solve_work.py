"""Completion ownership visits every real output and clears its retained roots."""

import gc
import logging
import threading
import types
import weakref
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.execution import pending_work
from _lcm.execution.compiler_inputs import compiler_input_paths
from _lcm.execution.output_layout import VALUE, PlannedCore, resolve_output_layout
from _lcm.execution.scheduler import BufferRegistry, PeriodTransferCache
from _lcm.execution.value_transfer import (
    SharedTransferCopy,
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
    ValueTransferKind,
    resolve_value_transfer,
)
from _lcm.solution import backward_induction
from _lcm.typing import PytreeValue
from lcm import ExecutionConfig, Model
from lcm.solver_api import KernelOutput
from tests import test_solver_api_out_of_tree as out_of_tree
from tests.test_models.initial_nodes import initial_nodes_of


def _is_ready(*, array: jax.Array) -> bool:
    """Read the real JAX readiness method omitted from its current type stubs."""
    return cast("Callable[[], bool]", getattr(array, "is_ready"))()  # noqa: B009


@pytest.fixture
def completed_array_ids(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Observe real completion calls without retaining arrays or timing their work."""
    array_type = type(jnp.asarray(0.0))
    complete = array_type.block_until_ready
    completed: list[int] = []

    def observe(array: jax.Array) -> jax.Array:
        completed.append(id(array))
        return complete(array)

    monkeypatch.setattr(array_type, "block_until_ready", observe)
    return completed


def test_conflict_completes_auxiliary_beside_ready_pass_through_value(
    completed_array_ids: list[int],
) -> None:
    owner = pending_work.PendingSolveWork()
    ready_value = jnp.asarray(3.0).block_until_ready()
    auxiliary = jnp.arange(8.0).block_until_ready()
    completed_array_ids.clear()
    try:
        owner.record(
            outputs=(ready_value, frozendict({"auxiliary": auxiliary})),
            devices=frozenset(auxiliary.devices()),
        )
        assert _is_ready(array=ready_value)
        assert completed_array_ids == []
        owner.before(devices=frozenset(auxiliary.devices()))
        assert completed_array_ids == [id(ready_value), id(auxiliary)]
        assert _is_ready(array=auxiliary)
    finally:
        owner.close()


def test_before_delete_discharges_record_before_invalidating_wrapper(
    completed_array_ids: list[int],
) -> None:
    owner = pending_work.PendingSolveWork()
    result = jnp.arange(8.0).block_until_ready()
    devices = frozenset(result.devices())
    completed_array_ids.clear()
    try:
        owner.record(outputs=result, devices=devices)
        assert completed_array_ids == []
        owner.before_delete(arrays=(result,))
        assert completed_array_ids == [id(result)]
        assert _is_ready(array=result)
        result.delete()
        owner.before(devices=devices)
        assert completed_array_ids == [id(result)]
    finally:
        owner.close()


@pytest.mark.parametrize("drain", ["before", "close"])
def test_drained_owner_keeps_no_output_reference(
    *, drain: str, completed_array_ids: list[int]
) -> None:
    owner = pending_work.PendingSolveWork()
    result = jnp.arange(8.0).block_until_ready()
    reference = weakref.ref(result)
    completed_array_ids.clear()
    owner.record(outputs=result, devices=frozenset(result.devices()))
    if drain == "before":
        owner.before(devices=frozenset(result.devices()))
    else:
        owner.close()
    assert completed_array_ids == [id(result)]
    assert _is_ready(array=result)
    del result
    gc.collect()
    assert reference() is None
    owner.close()


def test_close_preserves_active_exception_and_discards_its_owner_roots() -> None:
    owner = pending_work.PendingSolveWork()
    result = jnp.arange(8.0).block_until_ready()
    owner.record(outputs=result, devices=frozenset(result.devices()))
    # A missing release hook is not evidence of readiness: the cleanup must
    # report that invalid witness without replacing the original solver error.
    result.block_until_ready()
    result.delete()
    original = ValueError("original layout validation failure")
    with pytest.raises(ValueError, match="original layout") as caught:  # noqa: PT012
        try:
            raise original
        finally:
            owner.close()
    assert caught.value is original
    assert any("completion" in note for note in original.__notes__)
    owner.close()


def _copy_body(*, value: jax.Array, keep: bool) -> jax.Array:
    return value + 1 if keep else jnp.full_like(value, 2)


@pytest.mark.parametrize("keep", [False, True])
def test_real_new_copy_waits_before_dispatch_only_when_compiler_drops_its_operand(
    *,
    keep: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _exercise_copy(keep=keep, donates=False, monkeypatch=monkeypatch)


def test_real_donor_completes_fresh_copy_before_invalidating_its_wrapper(
    *,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _exercise_copy(keep=True, donates=True, monkeypatch=monkeypatch)


def test_shared_copy_cache_hit_and_release_do_not_leave_a_deleted_witness(
    *,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _exercise_copy(keep=True, donates=False, shared=True, monkeypatch=monkeypatch)


def _exercise_copy(  # noqa: PLR0915 -- one real transfer/dispatch/lifetime witness
    *,
    keep: bool,
    donates: bool,
    monkeypatch: pytest.MonkeyPatch,
    shared: bool = False,
) -> None:
    original = jax.device_put(
        jnp.arange(8.0), jax.sharding.make_single_device_sharding(jax.devices()[0])
    )
    required = jax.NamedSharding(jax.make_mesh((1,), ("destination",)), jax.P(None))
    output_template = jax.device_put(jnp.zeros_like(original), required)
    compiled = (
        jax.jit(
            partial(_copy_body, keep=keep),
            out_shardings=required,
            donate_argnames=("value",) if donates else (),
        )
        .lower(
            value=jax.ShapeDtypeStruct(
                original.shape, original.dtype, sharding=required
            )
        )
        .compile()
    )
    kept_paths = compiler_input_paths(
        compiled=compiled, arguments=frozendict({"value": original})
    )
    assert bool(kept_paths) is keep
    transfer = resolve_value_transfer(
        target=ValueArtifactAddress(
            kind=ValueArtifactKind.REGIME_VALUE, period=1, regime="target"
        ),
        source=ValueConsumerAddress(
            source_period=0,
            source_regime="reader",
            core_key="main",
            channel=ValueInputChannel.NEXT_REGIME_VALUE,
            argument="value",
            path=(),
        ),
        kind=ValueTransferKind.COPY_TO_SOURCE_LAYOUT,
        stored_template=original,
        source_sharding=required,
    )
    owner = pending_work.PendingSolveWork()
    outputs: list[jax.Array] = []
    transfer = replace(transfer, reused_by_several_consumers=shared)
    cache_key = (transfer.target, transfer.source_sharding)
    cache = (
        PeriodTransferCache(
            consumer_counts=frozendict({cache_key: 2}),
            before_delete=owner.before_delete,
        )
        if shared
        else None
    )
    core = PlannedCore(
        compiled=compiled,
        layout=resolve_output_layout(
            core_key="main",
            value_template=output_template,
            state_order=(),
            output_roles=VALUE,
        ),
        tile_widths=frozendict({}),
        input_transfer_plan=(transfer,),
        name="main",
        _pending_work=owner,
        donated_arguments=("value",) if donates else (),
    )
    copies: list[jax.Array] = []
    waited_ids: set[int] = set()
    dispatch_waits: list[bool] = []
    copy_pointers: list[int] = []
    put = jax.device_put
    wait = jax.block_until_ready
    call = jax.stages.Compiled.__call__

    # keyword-only-exempt: library-callback=jax.device_put
    def copy(
        value: jax.Array, device: jax.Device | jax.sharding.Sharding | None
    ) -> PytreeValue:
        placed = put(value, device)
        if value is original:
            # A one-device placement change may reuse the source. Force a real
            # fresh copy here and assert physical separation below; this is an
            # ownership fixture, not cross-device transfer evidence.
            fresh = jnp.array(placed, copy=True)
            copies.append(fresh)
            return fresh
        return placed

    def observe_wait(tree: PytreeValue) -> PytreeValue:
        waited_ids.update(
            id(leaf) for leaf in jax.tree.leaves(tree) if isinstance(leaf, jax.Array)
        )
        return wait(tree)

    def observe_call(
        executable: jax.stages.Compiled, *args: PytreeValue, **kwargs: PytreeValue
    ) -> PytreeValue:
        if executable is compiled:
            assert len(copies) == 1
            dispatch_waits.append(id(copies[0]) in waited_ids)
            copy_pointers.append(copies[0].unsafe_buffer_pointer())
        return call(executable, *args, **kwargs)

    monkeypatch.setattr(jax, "device_put", copy)
    monkeypatch.setattr(jax, "block_until_ready", observe_wait)
    monkeypatch.setattr(jax.stages.Compiled, "__call__", observe_call)
    try:
        if cache is not None:
            # The solve loop makes a shared copy before the unit dispatches.
            shared_copy = backward_induction._shared_transfer_copy(
                stored=original, transfer=transfer, pending_work=owner
            )
            cache = cache.with_copy(
                transfer=transfer, array=shared_copy, stored=original
            )
            core = replace(
                core,
                shared_copies=frozendict(
                    {transfer: SharedTransferCopy(stored=original, copy=shared_copy)}
                ),
            )
        result = core(value=original)
        assert isinstance(result, jax.Array)
        outputs.append(result)
        if shared:
            result = core(value=original)
            assert isinstance(result, jax.Array)
            outputs.append(result)
        assert dispatch_waits == [donates or not keep] * (2 if shared else 1)
        assert all(
            pointer != original.unsafe_buffer_pointer() for pointer in copy_pointers
        )
        assert len(set(copy_pointers)) == 1
        if donates:
            assert copies[0].is_deleted()
            assert result.unsafe_buffer_pointer() == copy_pointers[0]
        assert result.sharding == required
        assert jnp.array_equal(
            result, original + 1 if keep else jnp.full_like(original, 2)
        )
        assert jnp.array_equal(original, jnp.arange(8.0))
        if cache is not None:
            cache = cache.with_committed_consumer(
                key=cache_key,
                pending_outputs=tuple(outputs),
                registry=cache.registered_into(registry=BufferRegistry()),
            ).cache
            assert not copies[0].is_deleted()
            released = cache.with_committed_consumer(
                key=cache_key,
                pending_outputs=tuple(outputs),
                registry=cache.registered_into(registry=BufferRegistry()),
            ).outcome.records
            assert len(released) == 1
            assert copies[0].is_deleted()
    finally:
        owner.close()


# The four conditions under which `PendingSolveWork` is an accepted exception to
# "no state mutated after construction in the engine core" (see its docstring).

_BUDGET = 128 * 1024 * 1024

type _Reached = object  # noqa: PAN001 - the search walks arbitrary Python objects behind a kernel's arguments
type _KernelArguments = frozendict[str, _Reached]


def _out_of_tree_model(*, budget: int | None) -> Model:
    """The out-of-tree solver's model, budgeted or not, on one device."""
    base = out_of_tree._two_regime_model(solver=out_of_tree.WealthSolver())
    return Model(
        edges=base.edges,
        regimes=base.user_regimes,
        ages=base.ages,
        regime_id_class=out_of_tree.RegimeId,
        execution_config=ExecutionConfig(devices=(0,), device_memory_bytes=budget),
        initial_nodes=initial_nodes_of(model=base),
    )


@pytest.fixture
def created_owners(
    monkeypatch: pytest.MonkeyPatch,
) -> list[pending_work.PendingSolveWork]:
    """Every completion owner the solve loop constructs, in construction order."""
    created: list[pending_work.PendingSolveWork] = []

    class _Recorded(pending_work.PendingSolveWork):
        __slots__ = ()

        def __init__(self) -> None:
            super().__init__()
            created.append(self)

    monkeypatch.setattr(backward_induction, "PendingSolveWork", _Recorded)
    return created


@pytest.fixture
def kernel_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[_KernelArguments]:
    """Every keyword argument set the out-of-tree solver's kernel receives."""
    calls: list[_KernelArguments] = []
    call = out_of_tree._GraphKernel.__call__

    def observe(kernel: out_of_tree._GraphKernel, **kwargs: _Reached) -> KernelOutput:
        calls.append(frozendict(kwargs))
        return call(kernel, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(out_of_tree._GraphKernel, "__call__", observe)
    return calls


def _bound_owners(
    *, calls: list[_KernelArguments]
) -> tuple[pending_work.PendingSolveWork | None, ...]:
    """The owner each core handed to a kernel closes over, one entry per core."""
    return tuple(
        core._pending_work
        for kwargs in calls
        for core in cast(
            "frozendict[str, PlannedCore]", kwargs["compiled_cores"]
        ).values()
    )


def test_each_budgeted_solve_owns_one_fresh_owner_and_an_unbudgeted_one_none(
    *,
    created_owners: list[pending_work.PendingSolveWork],
    kernel_calls: list[_KernelArguments],
) -> None:
    """Condition 1: one owner per budgeted solve, never reused, none unbudgeted."""
    budgeted = _out_of_tree_model(budget=_BUDGET)
    bound_per_solve = []
    for _ in range(2):
        kernel_calls.clear()
        budgeted.solve(params={"discount_factor": 1.0}, log_level="off")
        bound_per_solve.append(_bound_owners(calls=kernel_calls))
    assert len(created_owners) == 2
    first, second = created_owners
    assert first is not second
    assert bound_per_solve[0]
    assert all(owner is first for owner in bound_per_solve[0])
    assert all(owner is second for owner in bound_per_solve[1])
    assert first._records == ()
    assert second._records == ()

    kernel_calls.clear()
    _out_of_tree_model(budget=None).solve(
        params={"discount_factor": 1.0}, log_level="off"
    )
    assert len(created_owners) == 2
    bound = _bound_owners(calls=kernel_calls)
    assert bound
    assert all(owner is None for owner in bound)


_OPAQUE = (
    jax.Array,
    np.ndarray,
    jax.stages.Compiled,
    jax.sharding.Sharding,
    logging.Logger,
    type,
    types.ModuleType,
    types.FunctionType,
    str,
    bytes,
    int,
    float,
    complex,
)


def _public_attributes(value: _Reached) -> tuple[tuple[str, _Reached], ...]:
    """Every attribute a public name reaches, properties included, but no method."""
    return tuple(
        (name, attribute)
        for name in dir(value)
        if not name.startswith("_")
        and not isinstance(
            attribute := getattr(value, name),
            types.MethodType | types.BuiltinMethodType | types.MethodWrapperType,
        )
    )


def _public_paths_to_owner(*, roots: _KernelArguments) -> tuple[str, ...]:
    """Every path of public names from the kernel's arguments to an owner."""
    stack: list[tuple[_Reached, str]] = [(value, name) for name, value in roots.items()]
    seen: set[int] = set()
    found: list[str] = []
    while stack:
        value, path = stack.pop()
        if value is None or id(value) in seen or isinstance(value, _OPAQUE):
            continue
        seen.add(id(value))
        if isinstance(value, pending_work.PendingSolveWork):
            found.append(path)
        elif isinstance(value, Mapping):
            stack.extend((item, f"{path}[{key!r}]") for key, item in value.items())
        elif isinstance(value, tuple | list | set | frozenset):
            stack.extend((item, f"{path}[{index}]") for index, item in enumerate(value))
        else:
            stack.extend(
                (item, f"{path}.{name}") for name, item in _public_attributes(value)
            )
    return tuple(found)


def test_a_solver_kernel_reaches_no_owner_through_public_names(
    *,
    created_owners: list[pending_work.PendingSolveWork],
    kernel_calls: list[_KernelArguments],
) -> None:
    """Condition 2: only the engine's core wrapper and the loop hold the owner.

    Every argument an out-of-tree kernel receives in a budgeted solve is walked
    through public names (mapping entries, sequence items and every public
    attribute or property). The owner sits only behind the core wrapper's private
    binding, which the positive control reads.
    """
    _out_of_tree_model(budget=_BUDGET).solve(
        params={"discount_factor": 1.0}, log_level="off"
    )
    (owner,) = created_owners
    assert kernel_calls
    assert all(bound is owner for bound in _bound_owners(calls=kernel_calls))
    for kwargs in kernel_calls:
        assert _public_paths_to_owner(roots=kwargs) == ()


@pytest.mark.parametrize("method", ["before", "record", "before_delete", "close"])
def test_owner_refuses_a_call_from_another_thread(*, method: str) -> None:
    """Condition 3: every call runs on the thread that created the owner."""
    owner = pending_work.PendingSolveWork()
    value = jnp.arange(4.0).block_until_ready()
    devices = frozenset(value.devices())
    calls: dict[str, Callable[[], None]] = {
        "before": partial(owner.before, devices=devices),
        "record": partial(owner.record, outputs=value, devices=devices),
        "before_delete": partial(owner.before_delete, arrays=(value,)),
        "close": owner.close,
    }
    errors: list[BaseException] = []

    def run() -> None:
        try:
            calls[method]()
        except BaseException as error:  # noqa: BLE001 - handed to the main thread
            errors.append(error)

    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "thread" in str(errors[0])
    assert owner._records == ()
    owner.close()


def test_a_kernel_error_mid_period_leaves_no_record_behind(
    *,
    created_owners: list[pending_work.PendingSolveWork],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Condition 4: `close` runs after a kernel raises, so no record survives."""
    call = out_of_tree._GraphKernel.__call__
    recorded_before_raise: list[int] = []

    def fail_after_dispatch(
        kernel: out_of_tree._GraphKernel, **kwargs: _Reached
    ) -> KernelOutput:
        call(kernel, **kwargs)  # ty: ignore[invalid-argument-type]
        (owner,) = created_owners
        recorded_before_raise.append(len(owner._records))
        msg = "kernel failure witness"
        raise RuntimeError(msg)

    monkeypatch.setattr(out_of_tree._GraphKernel, "__call__", fail_after_dispatch)
    with pytest.raises(RuntimeError, match="kernel failure witness"):
        _out_of_tree_model(budget=_BUDGET).solve(
            params={"discount_factor": 1.0}, log_level="off"
        )
    (owner,) = created_owners
    assert recorded_before_raise
    assert recorded_before_raise[0] > 0
    assert owner._records == ()
