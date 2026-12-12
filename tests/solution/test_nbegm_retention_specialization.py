"""A solve dispatches only the programs its result retention consumes.

The ride-along NB-EGM graph publishes `main` (values only) and `replay` (values
plus the simulation policy). A values-only solve compiles and runs `main` alone,
everywhere. A replay-retaining solve runs `replay` where a declared replay route
consumes the policy: inside NNBEGM's keeper and adjuster, and in a standalone
ride-along NB-EGM regime, whose simulation reads the retained state-grid policy.

The two programs are one body, so the values and carries they publish agree to
the working format's spacing. Under a values-only retention the nested finite
solve never assembles its candidate banks. Persistence-oriented retention builds
the finite bank but skips the non-persistable adaptive policy and generated
authority. Solver diagnostics follow `runtime_checks` independently of logging.
"""

from collections.abc import Callable
from typing import Literal, TypedDict, Unpack, cast

import numpy as np
import pytest

from _lcm.egm.published_policy import NBEGMGridPolicy
from _lcm.solution import backward_induction
from _lcm.solution import nbegm as nbegm_module
from _lcm.solution import nnbegm as nnbegm_module
from _lcm.solution.contract import GENERATED_REPLAY_AUTHORITY
from _lcm.solution.solver_diagnostics import SolverDiagnostics
from _lcm.typing import PytreeValue
from lcm import Model
from lcm.solver_api import (
    EGM_CONTINUATION,
    SIMULATION_POLICY,
    SOLVER_DIAGNOSTICS,
    KernelOutput,
    OmissionReason,
)
from lcm.solver_api import ResultRetention as Retention
from lcm.typing import ActionName, FloatND, IntND, RegimeName, StateName, UserParams
from tests.conftest import assert_agrees_to_ulp
from tests.simulation.test_nnbegm_split_workflow_parity import _MESH, _PARAMS
from tests.solution.test_solution_result import _KernelKwargs
from tests.test_models import n_nbegm_toy, nbegm_ride_along_toy


class _NativeKernelKwargs(TypedDict):
    compiled_cores: frozendict[str, Callable[..., PytreeValue]]
    state_action_space: nbegm_module.StateActionSpace
    next_regime_to_V_arr: frozendict[RegimeName, FloatND]
    next_regime_to_continuation: frozendict[
        RegimeName, nbegm_module.ContinuationPayload
    ]
    flat_params: nbegm_module.FlatParams
    period: int
    ages: nbegm_module.TimeAxis
    logger: nbegm_module.logging.Logger


class _BanksKwargs(TypedDict):
    policy: NBEGMGridPolicy
    collapsed_value: FloatND
    state_names: tuple[StateName, ...]
    discrete_action_names: tuple[ActionName, ...]
    branch_codes: IntND | None


_ROUTES = {"finite": None, "adaptive": _MESH}


def _standalone() -> tuple[Model, UserParams]:
    model = nbegm_ride_along_toy.build_model(
        variant="nbegm", n_periods=3, n_liquid=12, n_savings=16
    )
    return model, nbegm_ride_along_toy.build_params()


def _nested(route: str) -> tuple[Model, UserParams]:
    model = n_nbegm_toy.build_model(
        variant="n_nbegm", n_periods=3, outer_search=_ROUTES[route]
    )
    return model, _PARAMS


_MODELS: dict[str, Callable[[], tuple[Model, UserParams]]] = {
    "standalone": _standalone,
    "nested-finite": lambda: _nested("finite"),
    "nested-adaptive": lambda: _nested("adaptive"),
}


def _record_dispatched_programs(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, ...]]:
    recorded: list[tuple[str, ...]] = []
    original = nbegm_module._RideAlongNBEGMPeriodKernel.__call__

    def recording_call(
        self: nbegm_module._RideAlongNBEGMPeriodKernel,
        **kwargs: Unpack[_NativeKernelKwargs],
    ) -> KernelOutput:
        recorded.append(tuple(kwargs["compiled_cores"]))
        return original(self, **kwargs)

    monkeypatch.setattr(
        nbegm_module._RideAlongNBEGMPeriodKernel, "__call__", recording_call
    )
    return recorded


@pytest.mark.parametrize("route", list(_MODELS))
def test_a_values_only_solve_runs_main_alone(
    *, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = _record_dispatched_programs(monkeypatch)
    model, params = _MODELS[route]()

    model.solve(params=params, log_level="off", retention=Retention.VALUES)

    assert recorded
    assert set(recorded) == {("main",)}


def test_a_standalone_regime_runs_replay_and_retains_its_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _record_dispatched_programs(monkeypatch)
    model, params = _standalone()

    solution = model.solve(
        params=params, log_level="off", retention=Retention.VALUES_AND_REPLAY
    )

    assert recorded
    assert set(recorded) == {("replay",)}
    policy_refs = {
        ref for ref in solution.replay_artifacts if ref.key == SIMULATION_POLICY
    }
    assert policy_refs
    assert not any(ref.key == SIMULATION_POLICY for ref in solution.omissions)
    assert all(
        type(solution.replay_artifacts[ref]) is NBEGMGridPolicy for ref in policy_refs
    )
    expected_type_id = f"{NBEGMGridPolicy.__module__}.{NBEGMGridPolicy.__qualname__}"
    assert {
        solution.metadata.artifact_descriptors[ref].payload_type_id
        for ref in policy_refs
    } == {expected_type_id}


@pytest.mark.parametrize("route", ["finite", "adaptive"])
def test_a_nested_replay_solve_runs_replay_alone(
    *, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = _record_dispatched_programs(monkeypatch)
    model, params = _nested(route)

    model.solve(params=params, log_level="off", retention=Retention.VALUES_AND_REPLAY)

    assert recorded
    assert set(recorded) == {("replay",)}


@pytest.mark.parametrize("route", ["finite", "adaptive"])
def test_all_persistable_dispatches_the_replay_program(
    *,
    route: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both nested routes publish a model-verifiable policy, so both run replay."""
    recorded = _record_dispatched_programs(monkeypatch)
    model, params = _nested(route)

    model.solve(
        params=params,
        log_level="off",
        retention=Retention.ALL_PERSISTABLE_ARTIFACTS,
    )

    assert recorded
    assert set(recorded) == {("replay",)}


@pytest.mark.parametrize("route", list(_MODELS))
def test_values_only_and_replay_solves_publish_the_same_values(*, route: str) -> None:
    model, params = _MODELS[route]()

    values_only = model.solve(
        params=params, log_level="off", retention=Retention.VALUES
    )
    with_replay = model.solve(
        params=params, log_level="off", retention=Retention.VALUES_AND_REPLAY
    )

    assert values_only.values.keys() == with_replay.values.keys()
    for period, regime_to_value in values_only.values.items():
        assert regime_to_value.keys() == with_replay.values[period].keys()
        for regime_name, value in regime_to_value.items():
            assert not np.isnan(np.asarray(value)).any(), (period, regime_name)
            assert_agrees_to_ulp(
                got=value,
                expected=with_replay.values[period][regime_name],
                n_ulp=4,
                err_msg=f"({period}, {regime_name})",
            )


def test_a_values_only_finite_nested_solve_never_assembles_candidate_banks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    original = nnbegm_module._conditional_nnbegm_banks

    def counting(**kwargs: Unpack[_BanksKwargs]) -> tuple[FloatND, FloatND]:
        calls.append(1)
        return original(**kwargs)

    monkeypatch.setattr(nnbegm_module, "_conditional_nnbegm_banks", counting)
    model, params = _nested("finite")

    solution = model.solve(params=params, log_level="off", retention=Retention.VALUES)
    assert not calls
    policy_refs = {ref for ref in solution.omissions if ref.key == SIMULATION_POLICY}
    assert policy_refs
    assert {solution.omissions[ref] for ref in policy_refs} == {
        OmissionReason.NOT_REQUESTED
    }

    model.solve(params=params, log_level="off", retention=Retention.VALUES_AND_REPLAY)
    assert calls


def test_a_values_only_adaptive_nested_solve_publishes_no_policy_or_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results: list[KernelOutput] = []
    original = backward_induction._run_period_kernel

    def recording(**kwargs: Unpack[_KernelKwargs]) -> KernelOutput:
        result = original(**kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(backward_induction, "_run_period_kernel", recording)
    model, params = _nested("adaptive")

    model.solve(params=params, log_level="off", retention=Retention.VALUES)

    assert results
    assert all(SIMULATION_POLICY not in result.replay for result in results)
    assert all(GENERATED_REPLAY_AUTHORITY not in result.auxiliary for result in results)
    assert all(EGM_CONTINUATION in result.continuations for result in results[:-1])


@pytest.mark.parametrize("log_level", ["warning", "off"])
@pytest.mark.parametrize("runtime_checks", [True, False])
def test_diagnostics_follow_runtime_checks_under_a_values_only_retention(
    *, log_level: Literal["warning", "off"], runtime_checks: bool
) -> None:
    model, params = _nested("adaptive")

    solution = model.solve(
        params=params,
        log_level=log_level,
        runtime_checks=runtime_checks,
        retention=Retention.VALUES,
    )

    retained = solution.diagnostics.project(SOLVER_DIAGNOSTICS)
    assert bool(retained) is runtime_checks
    for regime_to_diagnostics in retained.values():
        for diagnostics in regime_to_diagnostics.values():
            error = cast("SolverDiagnostics", diagnostics).max_outer_interpolation_error
            assert all(device.platform == "cpu" for device in error.devices())
