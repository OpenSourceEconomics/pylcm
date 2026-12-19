"""Retention, eager execution and the complete live read inventory bound donation."""

from collections.abc import Mapping
from typing import Unpack, cast

import jax
import numpy as np
import pytest
from numpy.typing import NDArray

from _lcm.egm.carry import EGMCarry
from _lcm.execution.core_program import (
    CoreProgramGraphAware,
    SolveBuildContext,
)
from _lcm.solution import backward_induction
from _lcm.solution.continuation_arguments import (
    MARGINAL_ARGUMENT,
    MarginalLeafArguments,
)
from lcm import ExecutionConfig, Model
from lcm.solver_api import EGM_CONTINUATION, ResultRetention
from lcm.typing import FloatND, RegimeName
from tests.solution._callback_types import RunPeriodKernelKwargs, RunPeriodKernelResult
from tests.test_models import nbegm_ride_along_toy
from tests.test_models.initial_nodes import initial_nodes_of
from tests.test_models.nbegm_common import RegimeId

type _CarryInput = jax.Array | Mapping[str, _CarryInput] | None


@pytest.mark.parametrize("mode", ["values", "retained", "eager"])
def test_retention_and_eager_execution_protect_all_output_owners(
    *, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = nbegm_ride_along_toy.build_model(
        variant="nbegm", n_liquid=8, n_savings=10, n_consumption=12
    )
    if mode == "eager":
        model = Model(
            edges=model.edges,
            regimes=model.user_regimes,
            ages=model.ages,
            regime_id_class=RegimeId,
            fixed_params=dict(model.fixed_params),
            enable_jit=False,
            execution_config=ExecutionConfig(device_memory_bytes=None),
            initial_nodes=initial_nodes_of(model=model),
        )
    # A values-only solve runs the NB-EGM `main` program, which donates its
    # marginal leaf; a replay-retaining one runs `replay`, which keeps it.
    retention = {
        "values": ResultRetention.VALUES,
        "retained": ResultRetention.ALL_PERSISTABLE_ARTIFACTS,
        "eager": ResultRetention.VALUES_AND_REPLAY,
    }[mode]
    run = backward_induction._run_period_kernel
    nominations: list[tuple[str, ...]] = []
    outputs: list[tuple[jax.Array, NDArray[np.float32 | np.float64]]] = []
    declarations: list[int] = []

    def observe(**kwargs: Unpack[RunPeriodKernelKwargs]) -> RunPeriodKernelResult:
        if kwargs["regime_name"] == "alive":
            nominations.extend(
                core.donated_arguments for core in kwargs["compiled_cores"].values()
            )
            declarations.extend(_assert_complete_live_reads(kwargs=kwargs))
        result = run(**kwargs)
        if mode != "values":
            outputs.extend(
                (leaf, np.asarray(leaf).copy())
                for leaf in jax.tree.leaves(result.continuations)
            )
        return result

    monkeypatch.setattr(backward_induction, "_run_period_kernel", observe)
    result = model.solve(
        params=nbegm_ride_along_toy.build_params(), retention=retention, log_level="off"
    )
    assert declarations
    assert min(declarations) >= 4
    assert bool(any(nominations)) is (mode == "values")
    assert np.isfinite(np.asarray(result.values[0]["alive"])).all()
    if mode != "values":
        assert outputs
        for original, expected in outputs:
            assert not original.is_deleted()
            np.testing.assert_array_equal(original, expected)
    if mode == "retained":
        assert any(ref.key == EGM_CONTINUATION for ref in result.retained_continuations)


def _assert_complete_live_reads(*, kwargs: RunPeriodKernelKwargs) -> list[int]:
    counts = []
    programs = cast(
        "CoreProgramGraphAware",
        kwargs["regime"].solution.period_kernels[kwargs["period"]],
    ).core_programs()
    for program in programs.values():
        if not isinstance(program.argument_builder, MarginalLeafArguments):
            continue
        carry = kwargs["next_regime_to_continuation"]["alive"]
        assert isinstance(carry, EGMCarry)
        arguments = program.argument_builder(
            SolveBuildContext(
                state_action_space=kwargs["state_action_space"],
                next_regime_to_V_arr=kwargs["next_regime_to_V_arr"],
                next_regime_to_continuation=kwargs["next_regime_to_continuation"],
                flat_params=kwargs["flat_params"],
                period=kwargs["period"],
                ages=kwargs["ages"],
            )
        )
        declared = program.requirements.value_reads
        assert {read.target.leaf_path for read in declared} == set(carry.leaves())
        assert len(declared) == len(carry.leaves())
        for read in declared:
            actual = cast(
                "_CarryInput",
                arguments[read.source.argument or read.source.channel.value],
            )
            for segment in cast("tuple[str, ...]", read.source.path):
                actual = cast("Mapping[str, _CarryInput]", actual)[segment]
            assert actual is carry.leaves()[read.target.leaf_path]
            assert read.source.core_key == program.name
        assert arguments[MARGINAL_ARGUMENT] is carry.marginal_utility
        assert (
            sum(leaf is carry.marginal_utility for leaf in jax.tree.leaves(arguments))
            == 1
        )
        residual = cast(
            "Mapping[RegimeName, Mapping[str, FloatND | None]]",
            arguments["next_regime_to_continuation"],
        )
        assert "marginal_utility" not in residual["alive"]
        counts.append(len(declared))
    return counts
