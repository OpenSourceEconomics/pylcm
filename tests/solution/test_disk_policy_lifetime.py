"""A period's written disk policies end their pinned host copies at the write."""

import gc
import threading
import weakref
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import Unpack

import jax
import pytest

from _lcm.persistence.solution import PeriodValueWriter, WrittenPeriod
from _lcm.solution import backward_induction, host_values
from _lcm.typing import SimulationPolicy
from lcm import ExecutionConfig
from lcm.solver_api import KernelOutput
from lcm.typing import RegimeName
from tests.conftest import EXACT_KERNEL_SKIP_REASON
from tests.solution._period_lifetime import _DispatchKwargs
from tests.test_models import n_nbegm_toy


def _barrier() -> None:
    """A no-op the writer's single worker runs after the write before it."""


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
@pytest.mark.parametrize("finished", [False, True], ids=["pending", "finished"])
def test_a_written_disk_policy_is_not_pinned_through_the_next_dispatch(  # noqa: C901
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finished: bool
) -> None:
    """The next dispatch holds the pinned policy copies iff their write is pending.

    Step 1's write either finishes before the writer's poll, which swaps the
    copies for disk entries, or waits until after it, which keeps the copies as
    the period's only record (the positive control).
    """
    model = n_nbegm_toy.build_model(
        variant="n_nbegm",
        n_periods=3,
        execution_config=ExecutionConfig(
            value_storage=tmp_path, device_memory_bytes=None
        ),
    )
    real_submit = PeriodValueWriter.submit
    real_dispatch = backward_induction._run_dispatch_unit
    real_pin = host_values._to_pinned_host
    pins: dict[int, weakref.ReferenceType[jax.Array]] = {}
    watched: list[tuple[weakref.ReferenceType[jax.Array], int]] = []
    samples: list[int] = []

    def pin(value: jax.Array) -> jax.Array:
        moved = real_pin(value)
        if moved is not value and moved.sharding.memory_kind == "pinned_host":
            pins[id(moved)] = weakref.ref(moved)
        return moved

    # keyword-only-exempt: library-callback=types.FunctionType.__get__
    def submit(
        writer: PeriodValueWriter,
        *,
        period: int,
        values: frozendict[RegimeName, jax.Array],
        policies: frozendict[RegimeName, SimulationPolicy],
    ) -> tuple[WrittenPeriod, ...]:
        if period == 1:
            value_ids = {id(value) for value in values.values()}
            watched.extend(
                (weakref.ref(leaf), leaf.nbytes)
                for leaf in jax.tree.leaves(tuple(policies.values()))
                if isinstance(leaf, jax.Array)
                and leaf.size
                and id(leaf) not in value_ids
                and id(leaf) in pins
                and pins[id(leaf)]() is leaf
            )
            assert watched
        queue = writer._executor
        enqueue = queue.submit
        gate = threading.Event()
        ready = period != 1 or finished

        # keyword-only-exempt: library-callback=concurrent.futures.Executor.submit
        def scheduled(
            function: Callable[..., WrittenPeriod],
            /,
            *,
            period: int,
            values: frozendict[RegimeName, jax.Array],
            policies: frozendict[RegimeName, SimulationPolicy],
        ) -> Future[WrittenPeriod]:
            if ready:
                future = enqueue(
                    function, period=period, values=values, policies=policies
                )
                # The single worker is past the write before submit polls.
                enqueue(_barrier).result(timeout=120)
                return future

            def delayed() -> WrittenPeriod:
                assert gate.wait(timeout=60)
                return function(period=period, values=values, policies=policies)

            return enqueue(delayed)

        try:
            with monkeypatch.context() as scoped:
                scoped.setattr(queue, "submit", scheduled)
                rows = real_submit(
                    writer, period=period, values=values, policies=policies
                )
        finally:
            gate.set()
        assert (period in {row.period for row in rows}) == ready
        return rows

    def live_bytes() -> int:
        gc.collect()
        return sum(
            size
            for reference, size in watched
            if (leaf := reference()) is not None and not leaf.is_deleted()
        )

    def dispatch(
        **kwargs: Unpack[_DispatchKwargs],
    ) -> tuple[KernelOutput, bool]:
        if kwargs["period"] == 0 and not samples:
            samples.append(live_bytes())
        return real_dispatch(**kwargs)

    monkeypatch.setattr(host_values, "_to_pinned_host", pin)
    monkeypatch.setattr(PeriodValueWriter, "submit", submit)
    monkeypatch.setattr(backward_induction, "_run_dispatch_unit", dispatch)
    model.solve(params={"discount_factor": 0.95}, log_level="off")
    total = sum(size for _, size in watched)
    assert total > 0
    assert samples == [0 if finished else total]
    assert live_bytes() == 0
