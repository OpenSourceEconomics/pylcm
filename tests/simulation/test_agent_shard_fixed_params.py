"""Agent sharding sees a regime's capability through its fixed-param binding.

A regime with reachable fixed params reaches the runtime with every simulation
program's body wrapped in a `functools.partial` that binds them. A partial
proxies no attribute of the callable it wraps, so a structural read of the
agent-sharding declaration taken off the wrapper reports the model as
incapable and refuses the run. The declaration is a property of the body, and
binding a shared scalar into it partitions nothing, so the same model must
simulate identically on one, two and four devices.

Each device count runs in its own subprocess with forced host devices, the way
the topology lanes do, so the witness does not depend on the ambient topology.
"""

import dataclasses
import functools
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

from _lcm.simulation.agent_parallel import declared_agent_shard_arg_names
from _lcm.typing import PytreeValue

_REPO_ROOT = Path(__file__).resolve().parents[2]

_SCRIPT = textwrap.dedent(
    """
    import sys

    import jax
    import jax.numpy as jnp
    import pandas as pd

    from lcm import AgeGrid, ExecutionConfig, LinSpacedGrid, Model
    from tests.test_models.deterministic.regression import (
        START_AGE,
        RegimeId,
        dead,
        get_params,
        working_life,
    )

    n_devices = int(sys.argv[1])
    assert jax.device_count() == n_devices, jax.devices()

    N_PERIODS = 2
    N_AGENTS = 4
    final_age_alive = START_AGE + N_PERIODS - 2
    # A regime-level fixed param makes `_partial_fixed_params_into_regimes`
    # rebuild every decision, transition and route program of this regime.
    FIXED = {"working_life": {"next_wealth": {"interest_rate": 0.05}}}


    def build(*, execution_config, fixed_params):
        return Model(
            edges={"working_life": {"dead": START_AGE}},
            regimes={
                "working_life": working_life.replace(
                    states={"wealth": LinSpacedGrid(start=1, stop=3, n_points=3)},
                    actions={
                        "labor_supply": working_life.actions["labor_supply"],
                        "consumption": LinSpacedGrid(start=1, stop=3, n_points=3),
                    },
                ),
                "dead": dead,
            },
            ages=AgeGrid(start=START_AGE, inclusive_stop=final_age_alive + 1, step="Y"),
            regime_id_class=RegimeId,
            initial_nodes={START_AGE: "working_life"},
            fixed_params=fixed_params,
            execution_config=execution_config,
        )


    supplied = get_params(n_periods=N_PERIODS)
    free = {
        "discount_factor": supplied["discount_factor"],
        "working_life": {"utility": supplied["working_life"]["utility"]},
    }
    ids = tuple(device.id for device in jax.devices()[:n_devices])
    initial = {
        "wealth": jnp.linspace(1.0, 3.0, N_AGENTS),
        "age": jnp.full(N_AGENTS, float(START_AGE)),
        "regime_id": jnp.full(N_AGENTS, RegimeId.working_life, dtype=jnp.int32),
    }


    def simulate(model):
        solution = model.solve(params=free, log_level="off")
        return model.simulate(
            params=free,
            solution=solution,
            initial_conditions=initial,
            seed=17,
            log_level="off",
        ).to_dataframe()


    # The same fixed-param model, once unsharded on a single device and once
    # partitioned over every visible device.
    reference = simulate(
        build(
            execution_config=ExecutionConfig(devices=(ids[0],)),
            fixed_params=FIXED,
        )
    )
    actual = simulate(
        build(
            execution_config=ExecutionConfig(
                devices=ids,
                sharded_states=(),
                simulation_sharding="agents",
            ),
            fixed_params=FIXED,
        )
    )
    pd.testing.assert_frame_equal(
        actual, reference, check_exact=False, rtol=2e-6, atol=2e-6
    )
    print("AGENT-SHARD-FIXED-PARAMS-OK")
    """
)


_PLAN_SCRIPT = textwrap.dedent(
    """
    import jax
    import jax.numpy as jnp

    from _lcm.simulation import chunk_admission
    from _lcm.simulation.runtime import SimulationRuntime
    from lcm import (
        AgeGrid,
        ExecutionConfig,
        LinSpacedGrid,
        Model,
        NormalIIDProcess,
        Regime,
        Transition,
        categorical,
    )
    from lcm.typing import (
        ContinuousAction,
        ContinuousState,
        FloatND,
        ScalarFloat,
        ScalarInt,
    )

    assert jax.device_count() == 2, jax.devices()


    @categorical(ordered=False)
    class RegimeId:
        alive: ScalarInt
        dead: ScalarInt


    def utility(*, shock: ContinuousState, choice: ContinuousAction) -> FloatND:
        return -((choice - shock) ** 2)


    def zero() -> FloatND:
        return jnp.asarray(0.0)


    def stay_if_positive(*, choice: ContinuousAction, age: ScalarFloat) -> ScalarInt:
        return jnp.where((choice > 0) & (age < 1), RegimeId.alive, RegimeId.dead)


    planned = []
    dispatched = []
    unplanned = []
    plan = chunk_admission._plan_independent_chunks
    prepare = SimulationRuntime._prepare_materialized


    def record_plan(**inputs):
        result = plan(**inputs)
        planned[:] = [stage.executable for stage in result.profile.stages]
        return result


    def record_dispatch(self, *, program, **inputs):
        compiled = prepare(self, program=program, **inputs)
        if planned:
            dispatched.append(program.name)
            if all(compiled.executable is not other for other in planned):
                unplanned.append(program.name)
        return compiled


    chunk_admission._plan_independent_chunks = record_plan
    SimulationRuntime._prepare_materialized = record_dispatch


    def simulate(*, targets, devices, sharding):
        planned.clear()
        dispatched.clear()
        unplanned.clear()
        return Model(
            ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
            regime_id_class=RegimeId,
            initial_nodes={0: "alive"},
            regimes={
                "alive": Regime(
                    states={
                        "shock": NormalIIDProcess(
                            n_points=3, gauss_hermite=True, mu=0.0, sigma=1.0
                        )
                    },
                    actions={"choice": LinSpacedGrid(start=-2, stop=2, n_points=5)},
                    functions={"utility": utility},
                ),
                "dead": Regime(functions={"utility": zero}),
            },
            edges={"alive": targets},
            execution_config=ExecutionConfig(
                devices=devices,
                simulation_sharding=sharding,
                device_memory_bytes=2**30,
            ),
        ).simulate(
            params={"discount_factor": 0.9},
            initial_conditions={
                "age": jnp.zeros(4),
                "shock": jnp.asarray([-1.0, 0.0, 1.0, 2.0]),
                "regime_id": jnp.zeros(4, dtype=jnp.int32),
            },
            seed=1,
            log_level="off",
        ).to_dataframe()


    for name, targets in {
        "by_age": {"alive": 0, "dead": 1},
        "by_choice": Transition(
            targets={"alive": (0,), "dead": (0, 1)}, law=stay_if_positive
        ),
    }.items():
        frames = [
            simulate(targets=targets, devices=devices, sharding=sharding)
            for devices, sharding in (((0,), "legacy"), ((0, 1), "agents"))
        ]
        assert {"simulate_transition", "simulate_route"} <= set(dispatched), dispatched
        assert unplanned == [], (name, unplanned)
        assert frames[0].equals(frames[1]), name
    print("EVERY-PROGRAM-PLANNED-OK")
    """
)


def _run_with_forced_devices(
    *, script: str, n_devices: int
) -> subprocess.CompletedProcess[str]:
    """Run a script in its own process with that many host devices."""
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, str(n_devices)],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        env={
            **os.environ,
            "XLA_FLAGS": f"--xla_force_host_platform_device_count={n_devices}",
            "JAX_PLATFORMS": "cpu",
        },
        check=False,
        timeout=900,
    )


@pytest.mark.parametrize("n_devices", [1, 2, 4])
def test_agent_sharding_accepts_a_regime_with_fixed_params(*, n_devices: int) -> None:
    """A fixed-param regime simulates under agent sharding, matching the
    unsharded rows, instead of being refused as not declaring independent
    leading-axis agent outputs."""
    result = _run_with_forced_devices(script=_SCRIPT, n_devices=n_devices)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "AGENT-SHARD-FIXED-PARAMS-OK" in result.stdout


def test_every_program_that_runs_on_two_devices_is_in_the_memory_plan() -> None:
    """A law or a regime transition that ignores a shock runs as it was planned.

    The law of motion reads neither the shock nor the action; the regime transition
    does not read the shock. The panel equals the one of a single device.
    """
    result = _run_with_forced_devices(script=_PLAN_SCRIPT, n_devices=2)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "EVERY-PROGRAM-PLANNED-OK" in result.stdout


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Declared:
    """A minimal body declaring the agent-shardable capability."""

    names: tuple[str, ...]

    @property
    def agent_shard_arg_names(self) -> tuple[str, ...]:
        return self.names

    def __call__(self, **kwargs: PytreeValue) -> PytreeValue:
        return frozendict(kwargs)


def test_a_keyword_binding_does_not_hide_the_declaration() -> None:
    """The names survive one and several layers of keyword binding."""
    body = _Declared(names=("states", "keys"))
    once = functools.partial(body, interest_rate=0.05)
    twice = functools.partial(once, disutility_of_work=0.5)
    assert declared_agent_shard_arg_names(function=body) == ("states", "keys")
    assert declared_agent_shard_arg_names(function=once) == ("states", "keys")
    assert declared_agent_shard_arg_names(function=twice) == ("states", "keys")


def test_a_bound_agent_argument_is_no_longer_offered_for_partitioning() -> None:
    """A name a binding already supplies is not a per-dispatch operand."""
    bound = functools.partial(_Declared(names=("states", "keys")), keys=None)
    assert declared_agent_shard_arg_names(function=bound) == ("states",)


def test_an_undeclared_body_and_a_positional_binding_are_both_refused() -> None:
    """Absent capability and positional binding both report no declaration."""

    def plain(**kwargs: PytreeValue) -> PytreeValue:
        return frozendict(kwargs)

    declared = cast("Callable[..., PytreeValue]", _Declared(names=("states",)))
    positional = functools.partial(declared, object())
    assert declared_agent_shard_arg_names(function=plain) is None
    assert declared_agent_shard_arg_names(function=positional) is None
