"""Call-local completion ownership for budgeted solve execution."""

import sys
import threading
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import jax

from _lcm.execution import value_transfer
from _lcm.execution.compiler_inputs import compiler_input_paths
from _lcm.execution.value_transfer import (
    ResolvedValueTransfer,
    SharedTransferCopies,
    apply_value_transfer_plan,
)
from _lcm.typing import PytreeValue
from lcm.typing import ReferenceName, ValueND


@runtime_checkable
class BeforeArrayDelete(Protocol):
    """Completion hook called only after the existing owner authorizes deletion."""

    def __call__(self, *, arrays: tuple[ValueND, ...]) -> None:
        """Discharge witnesses before any selected array wrapper is invalidated."""
        ...


@dataclass(frozen=True, kw_only=True)
class _PendingRecord:
    """Returned arrays and the actual devices their outstanding work can occupy."""

    arrays: tuple[ValueND, ...]
    """Every returned array view, without guessing equivalence between aliases."""
    devices: frozenset[jax.Device]
    """Union of execution, transfer endpoints, and actual returned placements."""


class PendingSolveWork:
    """Own completion witnesses for one budgeted solve, without owning liveness.

    This is an accepted exception to the rule that no engine-core state changes
    after construction: `before`, `record` and `close` replace `_records`. Within
    one kernel call a core must wait for device work that earlier cores of the
    same call started, and the kernel, not the loop, decides the order of its
    cores, so only an object shared by the engine's core wrappers can carry that
    information without changing the solver contract.

    The exception is safe under four conditions, each held by a test in
    `tests/execution/test_pending_solve_work.py`:

    1. The solve loop makes one owner per budgeted solve and never reuses it; an
       unbudgeted solve makes none
       (`test_each_budgeted_solve_owns_one_fresh_owner_and_an_unbudgeted_one_none`).
    2. Only the engine's core wrapper (`PlannedCore`, under a private field) and
       the loop hold it; no public name reaches it from any argument of a solver
       kernel (`test_a_solver_kernel_reaches_no_owner_through_public_names`).
    3. Every call runs on the thread that created the owner, in program order;
       another thread is refused (`test_owner_refuses_a_call_from_another_thread`).
    4. `close` runs on every exit of the solve, also after a kernel raises, and
       leaves no record behind
       (`test_a_kernel_error_mid_period_leaves_no_record_behind`).

    The policy-query kernel makes its own owner for one kernel call and closes it
    in a `finally`; that owner never leaves the call.
    """

    __slots__ = ("_records", "_thread")

    def __init__(self) -> None:
        """Start with no dispatched work, owned by the calling thread."""
        self._records: tuple[_PendingRecord, ...] = ()
        self._thread = threading.get_ident()

    def _check_thread(self) -> None:
        """Refuse a call from any thread but the one that created the owner."""
        if threading.get_ident() != self._thread:
            msg = (
                "A solve's completion owner is used only on the thread that "
                "created it; another thread called it."
            )
            raise RuntimeError(msg)

    def before(self, *, devices: frozenset[jax.Device]) -> None:
        """Complete only previous work whose physical device footprint intersects."""
        self._check_thread()
        selected = tuple(record for record in self._records if record.devices & devices)
        self._records = tuple(  # noqa: IMM007 - accepted exception: one solve's completion owner, shared by its core wrappers; see the class docstring
            record for record in self._records if not record.devices & devices
        )
        _drain(records=selected)

    def record(self, *, outputs: PytreeValue, devices: frozenset[jax.Device]) -> None:
        """Own every returned array before a later output contract can raise."""
        self._check_thread()
        arrays = tuple(
            {  # noqa: MOR002 - identity-deduplicated owned arrays, a set in effect
                id(leaf): leaf
                for leaf in jax.tree.leaves(outputs)
                if isinstance(leaf, jax.Array)
            }.values()
        )
        if not arrays:
            return
        record = _PendingRecord(arrays=arrays, devices=devices)
        # Take ownership first: even an invalid/deleted output must not prevent
        # cleanup of the other returned arrays if inspecting its placement fails.
        self._records = (*self._records, record)  # noqa: IMM007 - accepted exception: one solve's completion owner, shared by its core wrappers; see the class docstring
        actual_devices = frozenset(
            device for array in arrays for device in array.devices()
        )
        self._records = (  # noqa: IMM007 - accepted exception: one solve's completion owner, shared by its core wrappers; see the class docstring
            *self._records[:-1],
            replace(record, devices=record.devices | actual_devices),
        )

    def before_delete(self, *, arrays: tuple[ValueND, ...]) -> None:
        """Discharge tracked wrappers before the existing owner invalidates them."""
        self.before(
            devices=frozenset(device for array in arrays for device in array.devices())
        )

    def close(self) -> None:
        """Drain remaining outputs and clear owners on normal or exceptional exit."""
        self._check_thread()
        active_error = sys.exception()
        records = self._records
        self._records = ()  # noqa: IMM007 - accepted exception: one solve's completion owner, shared by its core wrappers; see the class docstring
        try:
            _drain(records=records)
        except Exception as cleanup_error:
            if active_error is None:
                raise
            active_error.add_note(
                "Solve completion cleanup also failed: "
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )
        finally:
            records = ()


def execute_with_pending_work(
    *,
    owner: PendingSolveWork,
    compiled: jax.stages.Compiled,
    arguments: frozendict[ReferenceName, PytreeValue],
    transfers: tuple[ResolvedValueTransfer, ...],
    shared_copies: SharedTransferCopies | None,
    donates: bool,
) -> PytreeValue:
    """Admit one asynchronous executable into a call-local completion lifetime.

    Before transfers, all concrete argument devices are conservative potential
    source endpoints. This can serialize a compiler-dead ordinary argument on a
    shared source device. After transfers, the exact selected executable proves
    which copy wrappers have a runtime dependency; no read-locator grammar or
    equivalence between different alias views is inferred here.
    """
    devices = (
        frozenset(
            device
            for leaf in jax.tree.leaves(
                (compiled.input_shardings, compiled.output_shardings)
            )
            if isinstance(leaf, jax.sharding.Sharding)
            for device in leaf.device_set
        )
        | frozenset(
            device
            for leaf in jax.tree.leaves(arguments)
            if isinstance(leaf, jax.Array)
            for device in leaf.devices()
        )
        | frozenset(
            device
            for transfer in transfers
            for sharding in (transfer.stored_sharding, transfer.source_sharding)
            for device in sharding.device_set
        )
    )
    owner.before(devices=devices)
    # Every fresh copy this call makes, in the order it was made; the list never
    # leaves this call except through the owner.
    materialized: list[ValueND] = []

    def observe(*, transfer: ResolvedValueTransfer, array: ValueND) -> None:
        del transfer
        materialized.append(array)

    waited: frozenset[int] = frozenset()
    try:
        planned_arguments = (
            apply_value_transfer_plan(
                arguments=arguments,
                plan=transfers,
                shared_copies=shared_copies,
                on_materialized=observe,
            )
            if transfers
            else arguments
        )
        kept_paths = compiler_input_paths(
            compiled=compiled, arguments=planned_arguments
        )
        with_paths, _ = jax.tree_util.tree_flatten_with_path(dict(planned_arguments))
        kept_arrays = {
            id(leaf)
            for path, leaf in with_paths
            if path in kept_paths and isinstance(leaf, jax.Array)
        }
        # A DCE'd input cannot make an output witness prove transfer completion.
        # Donation may invalidate the input wrapper at dispatch, so complete and
        # drop every fresh copy witness beforehand on that route as well.
        must_wait = tuple(
            array for array in materialized if donates or id(array) not in kept_arrays
        )
        if must_wait:
            jax.block_until_ready(must_wait)
            waited = frozenset(id(array) for array in must_wait)
        output = compiled(**planned_arguments)
    except BaseException:
        _hand_over(
            owner=owner,
            arrays=tuple(array for array in materialized if id(array) not in waited),
            devices=devices,
        )
        raise
    # Include auxiliary and pass-through outputs before any layout check can
    # fail. Kept copy witnesses travel with the complete output tree.
    owner.record(
        outputs=(
            output,
            tuple(array for array in materialized if id(array) not in waited),
        ),
        devices=devices,
    )
    return output


def apply_transfer_with_pending_work(
    *, owner: PendingSolveWork, value: jax.Array, transfer: ResolvedValueTransfer
) -> jax.Array:
    """Apply one transfer outside any executable, owned by the completion owner.

    The earlier work on the transfer's two endpoint devices completes first, as
    it does before a core applies its own transfers; every fresh buffer the
    transfer makes, the selected block of a view included, is then handed to
    `owner`, also when the transfer fails part way.
    """
    devices = frozenset(transfer.stored_sharding.device_set) | frozenset(
        transfer.source_sharding.device_set
    )
    owner.before(devices=devices)
    materialized: list[ValueND] = []

    def observe(*, transfer: ResolvedValueTransfer, array: ValueND) -> None:
        del transfer
        materialized.append(array)

    try:
        copied = value_transfer.apply_value_transfer(
            value=value, transfer=transfer, on_materialized=observe
        )
    except BaseException:
        _hand_over(owner=owner, arrays=tuple(materialized), devices=devices)
        raise
    owner.record(outputs=tuple(materialized), devices=devices)
    return copied


def _hand_over(
    *,
    owner: PendingSolveWork,
    arrays: tuple[ValueND, ...],
    devices: frozenset[jax.Device],
) -> None:
    """Hand copies to the solve owner without obscuring the active error."""
    active_error = sys.exception()
    try:
        owner.record(outputs=arrays, devices=devices)
    except Exception as cleanup_error:
        if active_error is None:
            raise
        active_error.add_note(
            "Retaining solve transfer completion witnesses also failed: "
            f"{cleanup_error}"
        )


def _drain(*, records: tuple[_PendingRecord, ...]) -> None:
    """Attempt every completion even when another returned witness is invalid."""
    failures: list[Exception] = []
    for record in records:
        for array in record.arrays:
            try:
                _complete_array(array=array)
            except Exception as error:  # noqa: BLE001 -- drain all, then re-raise
                failures.append(error)
    if failures:
        first, *additional = failures
        for error in additional:
            first.add_note(
                f"Additional completion failure: {type(error).__name__}: {error}"
            )
        raise first


def _complete_array(*, array: ValueND) -> None:
    """Never treat an invalidated completion witness as already ready."""
    if array.is_deleted():
        msg = "A solve completion witness was deleted before being discharged."
        raise RuntimeError(msg)
    array.block_until_ready()
