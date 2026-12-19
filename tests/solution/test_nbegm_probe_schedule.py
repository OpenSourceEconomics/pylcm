"""How often NB-EGM re-runs its parameter-dependent preconditions.

The affine-budget, interval-constancy, and single-power-flow preconditions
differentiate the model's DAG against real parameter values, so they cannot run
at model build and are charged per solve instead — which an estimation loop pays
on every criterion evaluation. `probe_schedule` decides how often they run:

- `"never"` — the default; skip them entirely, and the model author asserts all
  three preconditions.
- `"first_solve"` — check once per model, then trust the author's assertion that
  validity is parameter-invariant over the supported domain.
- `"every_solve"` — check every draw, because parameters can invalidate a
  declaration after an earlier draw passed.
"""

from collections.abc import Mapping
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.simulation.entry_allocations import SimulationEntryAllocations
from _lcm.simulation.entry_inputs import SimulationEntryInputs
from _lcm.solution import nbegm as nbegm_module
from _lcm.solution.preconditions import check_solver_params
from lcm import (
    AgeGrid,
    CESAggregator,
    DiscreteGrid,
    ExecutionConfig,
    LinSpacedGrid,
    PowerMean,
    Regime,
    categorical,
    fixed_transition,
)
from lcm.consumption_savings_regime import ConsumptionSavingsRegime, LiquidMargin
from lcm.exceptions import RegimeInitializationError
from lcm.model import Model
from lcm.solvers import NBEGM
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    FloatND,
    RegimeName,
    ScalarInt,
    UserParams,
)
from tests.test_models import nbegm_ride_discrete_toy as ride_toy


@categorical(ordered=False)
class _RegimeId:
    alive: ScalarInt
    dead: ScalarInt


@categorical(ordered=False)
class _Kind:
    low: ScalarInt
    high: ScalarInt


type ProbeSchedule = Literal["first_solve", "every_solve", "never"]


def _run_probes(*, model: Model, params: UserParams | None = None) -> None:
    """Run the solver's parameter-dependent preconditions, and nothing else."""
    check_solver_params(
        regimes=model._regimes,
        flat_params=model._process_params(
            params=ride_toy.build_params() if params is None else params
        ),
        materializer=None,
    )


def _single_power_model(*, probe_schedule: ProbeSchedule) -> Model:
    """Build an Epstein-Zin ride-along model with flow `q(c) = c + B`."""

    def _flow(
        *, consumption: ContinuousAction, kind: DiscreteState, flow_offset: float
    ) -> FloatND:
        return consumption + flow_offset + 0.0 * kind

    def _resources(*, wealth: ContinuousState, kind: DiscreteState) -> FloatND:
        return wealth + 0.5 * kind

    def _savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
        return resources - consumption

    def _next_wealth(savings: FloatND) -> ContinuousState:
        return savings

    def _bequest(*, wealth: ContinuousState, kind: DiscreteState) -> FloatND:
        return jnp.sqrt(wealth) + 0.0 * kind

    wealth = LinSpacedGrid(start=1.0, stop=10.0, n_points=5)
    kind = DiscreteGrid(category_class=_Kind)
    alive = ConsumptionSavingsRegime(
        states={"wealth": wealth, "kind": kind},
        state_transitions={
            "wealth": _next_wealth,
            "kind": fixed_transition("kind"),
        },
        actions={"consumption": LinSpacedGrid(start=0.5, stop=5.0, n_points=5)},
        functions={
            "utility": _flow,
            "resources": _resources,
            "savings": _savings,
        },
        koopmans_aggregator=CESAggregator(),
        certainty_equivalent=PowerMean(),
        solver=NBEGM(
            savings_grid=LinSpacedGrid(start=0.0, stop=10.0, n_points=5),
            probe_schedule=probe_schedule,
        ),
        liquid=LiquidMargin(
            state="wealth",
            action="consumption",
            resources="resources",
            post_decision_state="savings",
        ),
    )
    dead = Regime(
        states={"wealth": wealth, "kind": kind},
        functions={"utility": _bequest},
    )
    return Model(
        regimes={"dead": dead, "alive": alive},
        edges={"alive": {"dead": 40}},
        ages=AgeGrid(start=40, inclusive_stop=41, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={40: "alive"},
    )


type _FilledNode = float | dict[str, _FilledNode]
type _TemplateNode = str | Mapping[str, _TemplateNode]


def _single_power_params(*, model: Model, flow_offset: float) -> dict[str, _FilledNode]:
    """Fill the model's parameter template and set the flow offset."""

    def _fill(node: _TemplateNode) -> _FilledNode:
        if isinstance(node, Mapping):
            return {key: _fill(value) for key, value in node.items()}
        return 1.0

    params = _fill(model.get_params_template())
    assert isinstance(params, dict)
    alive = params["alive"]
    assert isinstance(alive, dict)
    utility = alive["utility"]
    assert isinstance(utility, dict)
    utility["flow_offset"] = flow_offset
    return params


# Every count in this module is relative to the first solve's tally, so a probe
# that never ran leaves each comparison reading 0 against 0 — and the schedule
# under test would look honoured whichever value it held. Each relative
# assertion is preceded by this one.
_NO_PROBE_RAN = (
    "no precondition probe ran at all, so the counts below compare zero with "
    "zero and cannot distinguish one schedule from another"
)


def _counting_model(
    *, monkeypatch: pytest.MonkeyPatch, probe_schedule: ProbeSchedule
) -> tuple[Model, list[int]]:
    """Build a probe-clean NB-EGM toy whose constancy probe counts its calls."""
    calls: list[int] = []
    original = nbegm_module._fail_if_liquid_reading_next_state_varies_within_interval

    def _counted(
        *,
        continuation_plan: nbegm_module.ContinuationPlan,
        liquid_name: str,
        regime_name: RegimeName,
        probe_arguments: nbegm_module._ProbeArguments,
        probe_failure: Literal["reject", "assume_declared"] = "reject",
        derivative_programs: frozendict[
            nbegm_module._ContinuationLaw, nbegm_module._LawProbeProgram
        ]
        | None = None,
    ) -> None:
        calls.append(1)
        return original(
            continuation_plan=continuation_plan,
            liquid_name=liquid_name,
            regime_name=regime_name,
            probe_arguments=probe_arguments,
            probe_failure=probe_failure,
            derivative_programs=derivative_programs,
        )

    monkeypatch.setattr(
        nbegm_module,
        "_fail_if_liquid_reading_next_state_varies_within_interval",
        _counted,
    )
    model = ride_toy.build_model(variant="nbegm", probe_schedule=probe_schedule)
    return model, calls


def test_probe_schedule_defaults_to_never() -> None:
    """A model that does not opt in pays no per-solve probe cost."""
    assert NBEGM.__dataclass_fields__["probe_schedule"].default == "never"


def test_every_solve_rejects_a_later_draw_that_invalidates_budget_affinity() -> None:
    """A valid first draw must not license a curved second draw on the same model."""
    model = ride_toy.build_model(
        variant="nbegm",
        nonlinear_budget_above_ten=True,
        probe_schedule="every_solve",
    )
    _run_probes(
        model=model,
        params=ride_toy.build_params(
            nonlinear_budget_above_ten=True,
            curvature=0.0,
        ),
    )

    with pytest.raises(RegimeInitializationError, match="must be affine"):
        _run_probes(
            model=model,
            params=ride_toy.build_params(
                nonlinear_budget_above_ten=True,
                curvature=0.05,
            ),
        )


@pytest.mark.parametrize(
    ("probe_schedule", "rejects_later_draw"),
    [
        ("every_solve", True),
        ("first_solve", False),
        ("never", False),
    ],
)
def test_probe_schedule_controls_single_power_flow_revalidation(
    *, probe_schedule: ProbeSchedule, rejects_later_draw: bool
) -> None:
    """The schedule controls whether a later non-power flow is rejected."""
    model = _single_power_model(probe_schedule=probe_schedule)

    _run_probes(
        model=model,
        params=_single_power_params(model=model, flow_offset=0.0),
    )
    later_params = _single_power_params(model=model, flow_offset=0.25)

    if rejects_later_draw:
        with pytest.raises(RegimeInitializationError, match="single power"):
            _run_probes(model=model, params=later_params)
    else:
        _run_probes(model=model, params=later_params)


def test_first_solve_runs_the_preconditions_once_across_two_solves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second solve reuses the first solve's verdict."""
    model, calls = _counting_model(
        monkeypatch=monkeypatch, probe_schedule="first_solve"
    )

    _run_probes(model=model)
    after_one_solve = len(calls)
    _run_probes(model=model)

    assert after_one_solve > 0, _NO_PROBE_RAN
    assert len(calls) == after_one_solve


def test_every_solve_runs_the_preconditions_on_each_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each draw is re-checked when the model asks for it."""
    model, calls = _counting_model(
        monkeypatch=monkeypatch, probe_schedule="every_solve"
    )

    _run_probes(model=model)
    after_one_solve = len(calls)
    _run_probes(model=model)

    assert after_one_solve > 0, _NO_PROBE_RAN
    assert len(calls) == 2 * after_one_solve


def test_never_runs_no_precondition_at_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skipping the preconditions costs nothing and checks nothing."""
    model, calls = _counting_model(monkeypatch=monkeypatch, probe_schedule="never")

    _run_probes(model=model)

    assert calls == []


def test_never_solves_a_model_the_preconditions_would_refuse() -> None:
    """A smoothly liquid-varying co-state law is admitted when checks are off."""
    model = ride_toy.build_model(
        variant="nbegm",
        costate_reads_liquid=True,
        costate_smooth=True,
        probe_schedule="never",
    )

    _run_probes(model=model)


def test_first_solve_still_refuses_a_model_the_preconditions_reject() -> None:
    """Checking once is still checking: a violation raises out of the first solve."""
    model = ride_toy.build_model(
        variant="nbegm",
        costate_reads_liquid=True,
        costate_smooth=True,
        probe_schedule="first_solve",
    )

    with pytest.raises(RegimeInitializationError, match="piecewise-constant"):
        _run_probes(model=model)


def _owned_stage(*, value: FloatND) -> FloatND:
    return value + 1.0


def test_first_solve_probe_owner_is_charged_on_a_miss_and_not_on_a_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first draw's owned stages are charged; a passed probe charges nothing."""
    value = jnp.asarray(0.25)
    runs: list[int] = []

    def _owned_probe(
        *,
        regime_name: RegimeName,
        probe_arguments: nbegm_module._ProbeArguments,
        materializer: SimulationEntryAllocations,
    ) -> SimulationEntryAllocations:
        del regime_name, probe_arguments
        runs.append(1)
        _, materializer = materializer.with_validation(
            function=_owned_stage, arguments=frozendict({"value": value})
        )
        return materializer

    # The owned route admits only the original probes, recognized by identity.
    monkeypatch.setattr(
        nbegm_module, "_fail_if_budget_nonaffine_in_liquid", _owned_probe
    )
    probe = nbegm_module._DeferredProbe(
        probe=_owned_probe,
        regime_name="alive",
        probe_arguments=nbegm_module._ProbeArguments(regime_name="alive"),
        probe_schedule="first_solve",
        bound=frozendict({}),
    )
    flat_params = frozendict({"alive": frozendict({})})
    owner = SimulationEntryAllocations(
        original_inputs=SimulationEntryInputs(arrays=()),
        solution=None,
        model_roots=(value,),
        devices=(jax.devices("cpu")[0],),
        budget_bytes=2**28,
    )
    before = owner.snapshot().spans

    owner = probe.evaluate(flat_params=flat_params, materializer=owner)
    after_miss = owner.snapshot().spans
    assert runs == [1], _NO_PROBE_RAN
    assert after_miss != before
    assert probe.passed.get(True) is True

    owner = probe.evaluate(flat_params=flat_params, materializer=owner)
    assert runs == [1]
    assert owner.snapshot().spans == after_miss


def test_budgeted_simulation_checks_the_liquid_budget_at_entry() -> None:
    """The owned probe can validate the original derivative program."""
    model = ride_toy.build_model(
        variant="nbegm",
        n_periods=3,
        n_liquid=12,
        n_consumption=12,
        n_savings=12,
        include_income=False,
        probe_schedule="every_solve",
        execution_config=ExecutionConfig(device_memory_bytes=2**29),
    )
    result = model.simulate(
        params=ride_toy.build_params(include_income=False),
        initial_conditions={
            "age": np.array([0.0]),
            "liquid": np.array([5.0]),
            "regime_id": np.zeros(1, dtype=np.int32),
        },
        seed=5,
        log_level="off",
    )
    assert len(result.to_dataframe()) == 3
