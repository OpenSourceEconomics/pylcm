"""`LCM_LOG_KERNEL_MEMORY` compile-time memory dump is decoupled from `log_level`.

The env var is the sole opt-in for the per-kernel `[mem]` lines. They must surface
at every solve `log_level` — including `"off"`, whose whole purpose is to silence the
per-period NaN/Inf diagnostic (its own full-V transient) so the kernel's true peak is
not masked. So the dump emits at a level that always clears the logger's threshold.
"""

import logging

import jax
import jax.numpy as jnp
import pytest

from _lcm.solution.backward_induction import _log_kernel_memory
from tests.conftest import EXACT_KERNEL_SKIP_REASON
from tests.solution.test_egm_discrete import (
    _get_skill_model,
    _get_skill_model_params,
)

pytestmark = pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)


def test_kernel_memory_dump_emits_at_log_level_off(
    *, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With the env var on, the `[mem]` lines surface even at `log_level="off"`.

    `log_level="off"` pins the `lcm` logger at `CRITICAL`; capturing at exactly
    that level (rather than lowering it) tests the real off-path — the dump must
    emit a record that clears the `CRITICAL` threshold, so a regression to a
    lower level (e.g. `INFO`) would be suppressed and fail this test.
    """
    monkeypatch.setenv("LCM_LOG_KERNEL_MEMORY", "1")
    model = _get_skill_model()
    params = _get_skill_model_params()

    with caplog.at_level(logging.CRITICAL, logger="lcm"):
        model.solve(params=params, log_level="off")

    # The decoupling is what's under test: a `[mem]` line surfaces at `off`. Its
    # content (the stats trio vs. an "unavailable"/"None" notice) depends on
    # whether the backend supports `memory_analysis()`, which is orthogonal.
    mem_lines = [r.getMessage() for r in caplog.records if "[mem]" in r.getMessage()]
    assert mem_lines, "expected per-kernel [mem] lines with the env var on at log=off"


def test_kernel_memory_dump_silent_without_env_var(
    *, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Without the env var the dump is a no-op at any level (zero cost)."""
    monkeypatch.delenv("LCM_LOG_KERNEL_MEMORY", raising=False)
    model = _get_skill_model()
    params = _get_skill_model_params()

    with caplog.at_level(logging.NOTSET, logger="lcm"):
        model.solve(params=params, log_level="debug")

    assert not [r for r in caplog.records if "[mem]" in r.getMessage()]


def _plus_one(values: jax.Array) -> jax.Array:
    return values + 1


def _compiled() -> jax.stages.Compiled:
    return jax.jit(_plus_one).lower(jnp.ones(2)).compile()


def _unavailable_analysis(self: jax.stages.Compiled) -> None:
    del self
    raise jax.errors.JaxRuntimeError("INTERNAL: memory analysis unavailable")


def _broken_analysis(self: jax.stages.Compiled) -> None:
    del self
    raise RuntimeError("analysis bug")


def test_kernel_memory_dump_logs_an_unavailable_analysis(
    *, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A runtime refusal of the analysis is logged as unavailable."""
    monkeypatch.setenv("LCM_LOG_KERNEL_MEMORY", "1")
    monkeypatch.setattr(jax.stages.Compiled, "memory_analysis", _unavailable_analysis)
    logger = logging.getLogger("lcm.test_kernel_memory")
    with caplog.at_level(logging.INFO, logger=logger.name):
        _log_kernel_memory(compiled=_compiled(), label="core", logger=logger)
    assert any("unavailable" in r.getMessage() for r in caplog.records)


def test_kernel_memory_dump_propagates_an_unexpected_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A programming error in the analysis is not swallowed by the diagnostic."""
    monkeypatch.setenv("LCM_LOG_KERNEL_MEMORY", "1")
    monkeypatch.setattr(jax.stages.Compiled, "memory_analysis", _broken_analysis)
    with pytest.raises(RuntimeError, match="analysis bug"):
        _log_kernel_memory(
            compiled=_compiled(),
            label="core",
            logger=logging.getLogger("lcm.test_kernel_memory"),
        )
