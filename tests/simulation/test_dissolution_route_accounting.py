"""A budgeted simulation counts every buffer a dissolution route holds.

Under a finite device-memory budget the simulation measures what each held
owner keeps alive. The carriers a dissolution route produces are held for the
rest of the unit, so the footprint measured through the held owner must be
exactly the footprint of its array fields, named one by one.

The open-branch entry carrier is built and updated inside admitted operations,
and stays a live root from the period that writes it through the diagnostics
of that period and the setup of the next one, where it is read.
"""

import logging
from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.engine import PeriodRegimeSimulationData
from _lcm.simulation import chunk_operations, simulate
from _lcm.simulation.dissolution_route import (
    RerouteOutcome,
    empty_gated_entries,
    record_open_entries,
)
from _lcm.simulation.host_operations import StaticArgument
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.residency import measure_buffer_footprint
from _lcm.typing import FootprintTree, PytreeByPeriod, PytreeValue, RegimeName
from lcm import (
    AgeGrid,
    ByAge,
    CollectiveUtility,
    DiscreteGrid,
    ExecutionConfig,
    Gate,
    IrregSpacedGrid,
    MemberRoute,
    Model,
    ProjectedRegimeValue,
    Regime,
    Transition,
    categorical,
)
from lcm.transition import StochasticTransition
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    FloatND,
    ReferenceName,
    ScalarFloat,
    ScalarInt,
)


def _outcome_arrays(*, outcome: RerouteOutcome) -> FootprintTree:
    return (
        outcome.states,
        outcome.agent_regime_ids,
        outcome.own_member,
        outcome.new_agent_regime_ids,
        outcome.new_own_member,
        outcome.entered_through,
        outcome.rerouted,
        outcome.fallback_ids,
    )


def test_a_held_reroute_outcome_measures_every_array_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = []
    original_hold = SimulationMemory.with_held

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def observe_hold(
        self: SimulationMemory, *, tree: PytreeByPeriod
    ) -> SimulationMemory:
        held = original_hold(self, tree=tree)
        if isinstance(tree, RerouteOutcome):
            explicit = _outcome_arrays(outcome=tree)
            jax.block_until_ready(explicit)
            observed.append(
                (
                    measure_buffer_footprint(tree=tree).spans,
                    measure_buffer_footprint(tree=explicit).spans,
                )
            )
        return held

    monkeypatch.setattr(SimulationMemory, "with_held", observe_hold)
    model = _build_model(
        payoff_name="bowl",
        execution_config=ExecutionConfig(
            devices=(0,), axis_widths={"agent": 2}, device_memory_bytes=2**30
        ),
    )
    solution = model.solve(params=_PARAMS, log_level="off")
    model.simulate(
        params=_PARAMS,
        initial_conditions={
            "wage": jnp.array([3.0, 2.0]),
            "age": jnp.zeros(2),
            "regime_id": jnp.full(2, model.regime_names_to_ids["source"], jnp.int32),
        },
        solution=solution,
        log_level="off",
        seed=0,
    )
    assert observed
    assert all(
        explicit != frozendict({}) and held == explicit for held, explicit in observed
    )


def _budgeted_model() -> Model:
    return _build_model(
        payoff_name="bowl",
        execution_config=ExecutionConfig(
            devices=(0,), axis_widths={"agent": 2}, device_memory_bytes=2**30
        ),
    )


def _simulate_budgeted(*, model: Model) -> None:
    solution = model.solve(params=_PARAMS, log_level="off")
    model.simulate(
        params=_PARAMS,
        initial_conditions={
            "wage": jnp.array([3.0, 2.0]),
            "age": jnp.zeros(2),
            "regime_id": jnp.full(2, model.regime_names_to_ids["source"], jnp.int32),
        },
        solution=solution,
        log_level="off",
        seed=0,
    )


def _record_entry_operations(
    *, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, bool, PytreeValue]]:
    """Record each entry operation the simulation runs, budgeted or not."""
    recorded: list[tuple[str, bool, PytreeValue]] = []
    original_run = simulate.run_simulation_operation

    def run_and_record[T: PytreeValue](
        *,
        memory: SimulationMemory | None,
        function: Callable[..., T],
        arguments: frozendict[ReferenceName, PytreeValue],
        agent_arg_names: tuple[ReferenceName, ...] = (),
        static_arguments: frozendict[str, StaticArgument] = frozendict({}),
        agent_outputs: bool = False,
    ) -> tuple[T, SimulationMemory | None]:
        result, memory = original_run(
            memory=memory,
            function=function,
            arguments=arguments,
            agent_arg_names=agent_arg_names,
            static_arguments=static_arguments,
            agent_outputs=agent_outputs,
        )
        if function in (empty_gated_entries, record_open_entries):
            name = "empty" if function is empty_gated_entries else "record"
            recorded.append((name, memory is not None, result))
        return result, memory

    monkeypatch.setattr(simulate, "run_simulation_operation", run_and_record)
    return recorded


def test_open_entries_are_built_and_recorded_inside_admitted_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under a budget both entry operations run through the budget's admission."""
    recorded = _record_entry_operations(monkeypatch=monkeypatch)
    _simulate_budgeted(model=_budgeted_model())
    assert {(name, budgeted) for name, budgeted, _ in recorded} == {
        ("empty", True),
        ("record", True),
    }


def test_entry_carriers_stay_live_roots_through_diagnostics_and_next_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The entry carrier a period writes is a root while it can still be read."""
    recorded = _record_entry_operations(monkeypatch=monkeypatch)
    observed: list[tuple[str, bool]] = []
    original_validate = simulate._validate_period_values
    original_period_age = chunk_operations.period_age

    def is_root(*, memory: SimulationMemory | None) -> bool:
        assert memory is not None
        leaves = jax.tree.leaves(memory.unit_inputs)
        return any(leaf is recorded[-1][2] for leaf in leaves)

    def validate(
        *,
        logger: logging.Logger,
        age: ScalarInt | ScalarFloat,
        age_label: str,
        period_results: tuple[tuple[RegimeName, PeriodRegimeSimulationData], ...],
        memory: SimulationMemory | None = None,
        time_kind: Literal["age", "period"] = "age",
    ) -> SimulationMemory | None:
        observed.append(("diagnostics", is_root(memory=memory)))
        return original_validate(
            logger=logger,
            age=age,
            age_label=age_label,
            period_results=period_results,
            memory=memory,
            time_kind=time_kind,
        )

    def period_age(
        *, values: jax.Array, period: int, memory: SimulationMemory | None
    ) -> tuple[jax.Array, SimulationMemory | None]:
        if recorded:
            observed.append(("next_setup", is_root(memory=memory)))
        return original_period_age(values=values, period=period, memory=memory)

    monkeypatch.setattr(simulate, "_validate_period_values", validate)
    monkeypatch.setattr(chunk_operations, "period_age", period_age)
    _simulate_budgeted(model=_budgeted_model())
    assert {phase for phase, _ in observed} == {"diagnostics", "next_setup"}
    assert all(is_live for _, is_live in observed)


# The reroute model these accounting checks measure: the gate opens onto the
# couple everywhere, and the couple has no feasible action between its wage
# nodes, so a household landing there takes its route's fallback.
_OUTSIDE_OPTION_F = 0.5


@categorical(ordered=False)
class Work:
    off: ScalarInt
    on: ScalarInt


@categorical(ordered=False)
class RegimeId:
    source: ScalarInt
    pair: ScalarInt
    alone_m: ScalarInt


def _bowl(wage: FloatND | np.floating) -> FloatND | np.floating:
    """Feasible at both nodes (payoff 1), infeasible around wage 2."""
    return (wage - 2.0) ** 2


def _ramp(wage: FloatND | np.floating) -> FloatND | np.floating:
    """Infeasible at node 1 (payoff 0), feasible at node 3 (payoff 2)."""
    return wage - 1.0


def _to_pair(age: FloatND) -> FloatND:
    return jnp.ones_like(age, dtype=float)


def _u_source(wage: ContinuousState) -> FloatND:
    return 0.0 * wage


def _keep_wage(wage: ContinuousState) -> ContinuousState:
    return wage


def _pair_f_bowl(*, wage: ContinuousState, work: DiscreteAction) -> FloatND:
    return _bowl(wage) - 0.25 * work


def _pair_f_ramp(*, wage: ContinuousState, work: DiscreteAction) -> FloatND:
    return _ramp(wage) - 0.25 * work


_PAIR_F = {"bowl": _pair_f_bowl, "ramp": _pair_f_ramp}


def _pair_m(*, wage: ContinuousState, work: DiscreteAction) -> FloatND:
    return 0.0 * wage - 0.25 * work


def _outside_m(wage: ContinuousState) -> FloatND:
    return -100.0 + 0.0 * wage


def _identity(wage: ContinuousState) -> ContinuousState:
    return wage


def _bowl_beats_outside(wage: ContinuousState) -> BoolND:
    return jnp.asarray(_bowl(wage) > _OUTSIDE_OPTION_F)


def _ramp_beats_outside(wage: ContinuousState) -> BoolND:
    return jnp.asarray(_ramp(wage) > _OUTSIDE_OPTION_F)


# The wife's terminal payoff against her constant outside option, as a mask on the
# wage the couple holds.
_PAIR_F_FEASIBLE = {"bowl": _bowl_beats_outside, "ramp": _ramp_beats_outside}


def _open_onto_pair(wage: ContinuousState) -> BoolND:
    return wage >= 0.0


def _build_model(
    *,
    payoff_name: str,
    enable_jit: bool = True,
    execution_config: ExecutionConfig | None = None,
    fallback_grid: IrregSpacedGrid | None = None,
    fallback_projection: Callable[[ContinuousState], ContinuousState] = _identity,
) -> Model:
    wage_grid = IrregSpacedGrid(points=np.array([1.0, 3.0]))
    return Model(
        edges={
            "source": Transition(
                targets={"pair": 0, "alone_m": 0},
                law=ByAge(cases={0: {"pair": StochasticTransition(func=_to_pair)}}),
                gates={
                    "pair": Gate(
                        predicate=_open_onto_pair,
                        routes={
                            "only": MemberRoute(
                                target_member="f",
                                fallback=ProjectedRegimeValue(
                                    regime="alone_m",
                                    projection={"wage": fallback_projection},
                                ),
                            )
                        },
                    )
                },
            )
        },
        regimes={
            "source": Regime(
                states={"wage": wage_grid},
                state_transitions={"wage": _keep_wage},
                functions={"utility": _u_source},
            ),
            "pair": Regime(
                states={"wage": wage_grid},
                actions={"work": DiscreteGrid(category_class=Work)},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _pair_m, "f": _PAIR_F[payoff_name]},
                        tie_order=("f", "m"),
                    )
                },
                constraints={"participation_f": _PAIR_F_FEASIBLE[payoff_name]},
            ),
            "alone_m": Regime(
                states={"wage": wage_grid if fallback_grid is None else fallback_grid},
                functions={"utility": _outside_m},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "source"},
        enable_jit=enable_jit,
        execution_config=ExecutionConfig()
        if execution_config is None
        else execution_config,
    )


_PARAMS = {
    "source": {"koopmans_aggregator": {"discount_factor": 1.0}},
    "pair": {},
    "alone_m": {},
}
