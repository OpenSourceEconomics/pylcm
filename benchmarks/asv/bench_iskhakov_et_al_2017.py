"""Iskhakov et al. (2017) retirement model benchmarks: solve and simulate.

The deterministic consumption-retirement model of Iskhakov, Jørgensen, Rust &
Schjerning (2017, Quantitative Economics 8(2), 317-365): working life with a
binary work/retire choice and EV1 taste shocks on that choice, an absorbing
retirement regime, and a terminal death regime. This is the canonical
benchmark model for discrete-continuous solution methods, so solver variants
(brute force, consumption-grid-free methods) are benchmarked here on the same
model. The solve benchmark uses a dense consumption grid — exactly the cost a
consumption-grid-free solver removes.

Model building blocks (utility, budget, labor income) are shared with
`lcm_examples.mortality`; regime transitions are deterministic (retirement is
chosen, death occurs at a fixed age) as in the original paper.
"""

import statistics

import numpy as np

from lcm import DeterministicTransition, Transition

from . import _gpu_mem

# Warm samples each class's setup_cache collects per commit, shared by
# track_execution_time and track_peak_cpu_mem: build once, one cold call,
# then this many timed warm calls -- not one independent build+warm cycle
# per metric (mirrors bench_mahler_yum.py's MahlerYumBudgetedGpu).
_WARM_SAMPLES = 3

_N_PERIODS = 10
_TASTE_SHOCK_SCALE = 0.1
_N_AGENTS = 100_000

_SOLVE_WEALTH_N_POINTS = 1_000
_SOLVE_CONSUMPTION_N_POINTS = 5_000
# 200 cubically clustered savings nodes resolve the DC-EGM solve, clustering
# toward the borrowing limit where the value function curves hardest. At
# matched value-function accuracy the brute consumption grid this model needs
# still runs faster than the DC-EGM envelope: the sequential upper-envelope
# `lax.scan` carries a fixed per-solve cost that brute's single parallel
# reduction does not, so brute is the faster solver here on both CPU and — more
# so — the GPU benchmark runner. A genuine DC-EGM speed win waits on the
# envelope GPU-performance work; the value of this pair is the head-to-head
# itself, not a DC-EGM win.
_SOLVE_SAVINGS_N_POINTS = 200

_SIMULATE_WEALTH_N_POINTS = 500
_SIMULATE_CONSUMPTION_N_POINTS = 500


def _make_model_and_params(
    *,
    wealth_n_points: int,
    consumption_n_points: int,
    solver: str = "brute_force",
    factored: bool = False,
):
    """Build the taste-shock retirement model and its parameters.

    `factored` solves the `"brute_force"` variant's grid-search regimes with
    `FactoredGridSearch` instead of `GridSearch`.

    The `"dcegm"` solver variant is the same economic model in the DC-EGM
    contract: the wealth transition consumes the post-decision savings, the
    borrowing constraint is dropped (the savings grid's lower bound enforces
    it), and `resources`/`savings`/`inverse_marginal_utility` are declared as
    regime functions. The consumption grid plays no role in the DC-EGM solve.

    lcm and jax imports are deferred to the function body so ASV's forkserver
    never loads the XLA backend before forking workers (see
    `bench_aca_baseline._build` for the failure mode).
    """
    import jax.numpy as jnp

    from lcm import (
        AgeGrid,
        DiscreteGrid,
        ExtremeValueTasteShocks,
        IrregSpacedGrid,
        LinSpacedGrid,
        Model,
        Regime,
        categorical,
    )
    from lcm.consumption_savings_regime import ConsumptionSavingsRegime, LiquidMargin
    from lcm.solvers import DCEGM
    from lcm.typing import (
        ContinuousAction,
        ContinuousState,
        DiscreteAction,
        FloatND,
        ScalarInt,
    )
    from lcm_examples.mortality import (
        LaborSupply,
        borrowing_constraint,
        is_working,
        labor_income,
        next_wealth,
        utility_retirement,
        utility_working,
    )

    @categorical(ordered=False)
    class RegimeId:
        working_life: ScalarInt
        retirement: ScalarInt
        dead: ScalarInt

    def next_regime_from_working(
        *,
        labor_supply: DiscreteAction,
        age: float,
        final_age_alive: float,
    ) -> ScalarInt:
        return jnp.where(
            age >= final_age_alive,
            RegimeId.dead,
            jnp.where(
                labor_supply == LaborSupply.retire,
                RegimeId.retirement,
                RegimeId.working_life,
            ),
        )

    def next_regime_from_retirement(*, age: float, final_age_alive: float) -> ScalarInt:
        return jnp.where(age >= final_age_alive, RegimeId.dead, RegimeId.retirement)

    def savings(*, wealth: ContinuousState, consumption: ContinuousAction) -> FloatND:
        return wealth - consumption

    def next_wealth_from_savings(
        *, savings: FloatND, labor_income: FloatND, interest_rate: float
    ) -> ContinuousState:
        return (1 + interest_rate) * savings + labor_income

    def inverse_marginal_utility(marginal_continuation: FloatND) -> FloatND:
        return 1.0 / marginal_continuation

    ages = AgeGrid(start=40, inclusive_stop=40 + _N_PERIODS - 1, step="Y")

    wealth_grid = LinSpacedGrid(start=1, stop=400, n_points=wealth_n_points)
    consumption_grid = LinSpacedGrid(start=1, stop=400, n_points=consumption_n_points)

    working_life_law = DeterministicTransition(func=next_regime_from_working)
    working_life = Regime(
        actions={
            "labor_supply": DiscreteGrid(category_class=LaborSupply),
            "consumption": consumption_grid,
        },
        states={"wealth": wealth_grid},
        state_transitions={"wealth": next_wealth},
        constraints={"borrowing_constraint": borrowing_constraint},
        functions={
            "utility": utility_working,
            "labor_income": labor_income,
            "is_working": is_working,
        },
        taste_shocks=ExtremeValueTasteShocks(),
    )

    retirement_law = DeterministicTransition(func=next_regime_from_retirement)
    retirement = Regime(
        actions={"consumption": consumption_grid},
        states={"wealth": wealth_grid},
        state_transitions={"wealth": next_wealth},
        constraints={"borrowing_constraint": borrowing_constraint},
        functions={"utility": utility_retirement},
    )

    if solver == "dcegm":
        dcegm_solver = DCEGM(
            # Cubically clustered toward the borrowing limit: the value
            # function curves hardest where the constraint starts to bind,
            # and a uniform grid under-resolves the lowest wealth nodes by
            # orders of magnitude.
            savings_grid=IrregSpacedGrid(
                points=np.array(
                    tuple(
                        400.0 * (i / (_SOLVE_SAVINGS_N_POINTS - 1)) ** 3
                        for i in range(_SOLVE_SAVINGS_N_POINTS)
                    )
                )
            ),
        )
        # The solver carries numerical configuration only; the DAG roles it
        # solves against are declared by the regime, so an EGM-family solver
        # goes on a `ConsumptionSavingsRegime` rather than a plain `Regime`.
        liquid_margin = LiquidMargin(
            state="wealth",
            action="consumption",
            resources="wealth",
            post_decision_state="savings",
        )
        dcegm_functions = {
            "savings": savings,
            "inverse_marginal_utility": inverse_marginal_utility,
        }
        working_life = ConsumptionSavingsRegime(
            states=working_life.states,
            actions=working_life.actions,
            taste_shocks=working_life.taste_shocks,
            state_transitions={"wealth": next_wealth_from_savings},
            constraints={},
            functions={**dict(working_life.functions), **dcegm_functions},
            solver=dcegm_solver,
            liquid=liquid_margin,
        )
        retirement = ConsumptionSavingsRegime(
            states=retirement.states,
            actions=retirement.actions,
            state_transitions={"wealth": next_wealth_from_savings},
            constraints={},
            functions={**dict(retirement.functions), **dcegm_functions},
            solver=dcegm_solver,
            liquid=liquid_margin,
        )

    dead = Regime(
        functions={"utility": lambda: 0.0},
    )
    regimes = {"working_life": working_life, "retirement": retirement, "dead": dead}

    model = Model(
        edges={
            "working_life": Transition(
                targets={
                    "dead": tuple(ages.exact_values[:-1]),
                    "working_life": tuple(ages.exact_values[:-2]),
                    "retirement": tuple(ages.exact_values[:-2]),
                },
                law=working_life_law,
            ),
            "retirement": Transition(
                targets={
                    "dead": tuple(ages.exact_values[:-1]),
                    "retirement": tuple(ages.exact_values[:-2]),
                },
                law=retirement_law,
            ),
        },
        regimes=_gpu_mem.with_factored_grid_search(regimes)
        if factored
        else _gpu_mem.with_lottery_contraction(regimes),
        ages=ages,
        regime_id_class=RegimeId,
        initial_nodes={40: "working_life"},
        **_gpu_mem.default_budget_execution_kwargs(),
    )

    params = {
        "discount_factor": 0.95,
        "interest_rate": 0.05,
        "final_age_alive": 40 + _N_PERIODS - 2,
        "working_life": {
            "utility": {"disutility_of_work": 0.5},
            "labor_income": {"wage": 10.0},
            "taste_shocks": {"scale": _TASTE_SHOCK_SCALE},
        },
        "retirement": {
            "next_wealth": {"labor_income": 0.0},
        },
    }
    return model, params


def _make_initial_conditions(n_agents: int):
    import jax.numpy as jnp

    # Spread initial wealth so simulated paths cover early and late retirement
    # and the simulate benchmark exercises every regime's kernel.
    return {
        "age": jnp.full(n_agents, 40.0),
        "wealth": jnp.linspace(1.0, 150.0, n_agents),
        "regime_id": jnp.zeros(n_agents, dtype=jnp.int32),
    }


class IskhakovEtAl2017Solve:
    """Brute-force solve with EV1 taste shocks on the work/retire choice.

    `time_execution`/`peakmem_execution` were previously separate ASV-native
    benchmarks; each independently calls `setup()`, so measuring both paid
    for two independent build+solve cycles for the same underlying
    operation. `setup_cache` now collects one cold call and `_WARM_SAMPLES`
    warm calls in one isolated subprocess; the cheap `track_*` methods below
    read the shared result.
    """

    # Version bumped: setup_cache-based combined producer replaces the
    # separate ASV-native time_execution/peakmem_execution benchmarks.
    version = "3"
    timeout = 600
    factored = False

    def _build(self) -> None:
        self.model, self.model_params = _make_model_and_params(
            wealth_n_points=_SOLVE_WEALTH_N_POINTS,
            consumption_n_points=_SOLVE_CONSUMPTION_N_POINTS,
            factored=self.factored,
        )

    def setup_for_gpu_measurement(self) -> None:
        self._build()

    def execute_for_measurement(self) -> None:
        self.model.solve(
            params=self.model_params, log_level="off", runtime_checks=False
        )

    def setup_cache(self) -> dict[str, float | list[float]]:
        return _gpu_mem.measure_combined_with_warm_samples(
            bench_module="benchmarks.asv.bench_iskhakov_et_al_2017",
            bench_class="IskhakovEtAl2017Solve",
            warm_samples=_WARM_SAMPLES,
        )

    def setup(self, cache: dict[str, float | list[float]]) -> None:
        self._measurements = cache

    def track_execution_time(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return statistics.median(measurements["warm_samples"])

    track_execution_time.unit = "seconds"

    def track_peak_cpu_mem(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return measurements["peak_cpu_mem"]

    track_peak_cpu_mem.unit = "bytes"

    def track_compilation_time(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return measurements["compilation_time"]

    track_compilation_time.unit = "seconds"


class IskhakovEtAl2017SolveFactored(_gpu_mem.FactoredSolve, IskhakovEtAl2017Solve):
    """`IskhakovEtAl2017Solve` with `FactoredGridSearch`: the solve only."""

    version = "1"

    def setup_cache(self) -> dict[str, float | list[float]] | None:
        if not _gpu_mem.has_factored_grid_search():
            return None
        return _gpu_mem.measure_combined_with_warm_samples(
            bench_module="benchmarks.asv.bench_iskhakov_et_al_2017",
            bench_class="IskhakovEtAl2017SolveFactored",
            warm_samples=_WARM_SAMPLES,
        )


class IskhakovEtAl2017SolveGpuPeakMem(_gpu_mem.GpuPeakMem):
    bench_module = "benchmarks.asv.bench_iskhakov_et_al_2017"
    bench_class = "IskhakovEtAl2017Solve"
    version = "2"


class IskhakovEtAl2017DCEGMSolve:
    """DC-EGM solve of the same model: Euler inversion replaces the grid search.

    Reading the head-to-head: the upper-envelope refinement is a sequential
    `lax.scan` over the savings nodes with a fixed per-solve cost, whereas brute
    force is one vectorized parallel reduction. At matched value-function
    accuracy brute is therefore the faster solver on both CPU and the GPU
    benchmark runner — the GPU's parallelism widens the gap. DC-EGM's advantage
    here is memory and asymptotic scaling, not wall clock at these grid sizes; a
    speed win waits on the envelope GPU-performance work.
    """

    # Version bumped: setup_cache-based combined producer replaces the
    # separate ASV-native time_execution/peakmem_execution benchmarks.
    version = "3"
    timeout = 600

    def _build(self) -> None:
        self.model, self.model_params = _make_model_and_params(
            wealth_n_points=_SOLVE_WEALTH_N_POINTS,
            consumption_n_points=_SOLVE_CONSUMPTION_N_POINTS,
            solver="dcegm",
        )

    def setup_for_gpu_measurement(self) -> None:
        self._build()

    def execute_for_measurement(self) -> None:
        self.model.solve(
            params=self.model_params, log_level="off", runtime_checks=False
        )

    def setup_cache(self) -> dict[str, float | list[float]]:
        return _gpu_mem.measure_combined_with_warm_samples(
            bench_module="benchmarks.asv.bench_iskhakov_et_al_2017",
            bench_class="IskhakovEtAl2017DCEGMSolve",
            warm_samples=_WARM_SAMPLES,
        )

    def setup(self, cache: dict[str, float | list[float]]) -> None:
        self._measurements = cache

    def track_execution_time(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return statistics.median(measurements["warm_samples"])

    track_execution_time.unit = "seconds"

    def track_peak_cpu_mem(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return measurements["peak_cpu_mem"]

    track_peak_cpu_mem.unit = "bytes"

    def track_compilation_time(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return measurements["compilation_time"]

    track_compilation_time.unit = "seconds"


class IskhakovEtAl2017Simulate:
    """Simulate with Gumbel-max discrete choices from a pre-solved model."""

    # Version bumped: setup_cache-based combined producer replaces the
    # separate ASV-native time_execution/peakmem_execution benchmarks.
    version = "3"
    timeout = 600

    def _build(self) -> None:
        self.model, self.model_params = _make_model_and_params(
            wealth_n_points=_SIMULATE_WEALTH_N_POINTS,
            consumption_n_points=_SIMULATE_CONSUMPTION_N_POINTS,
        )
        self.period_to_regime_to_V_arr = self.model.solve(
            params=self.model_params, log_level="off", runtime_checks=False
        )
        self.initial_conditions = _make_initial_conditions(_N_AGENTS)

    def setup_for_gpu_measurement(self) -> None:
        self._build()

    def execute_for_measurement(self) -> None:
        self.model.simulate(
            params=self.model_params,
            initial_conditions=self.initial_conditions,
            solution=self.period_to_regime_to_V_arr,
            log_level="off",
            runtime_checks=False,
        )

    def setup_cache(self) -> dict[str, float | list[float]]:
        return _gpu_mem.measure_combined_with_warm_samples(
            bench_module="benchmarks.asv.bench_iskhakov_et_al_2017",
            bench_class="IskhakovEtAl2017Simulate",
            warm_samples=_WARM_SAMPLES,
        )

    def setup(self, cache: dict[str, float | list[float]]) -> None:
        self._measurements = cache

    def track_execution_time(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return statistics.median(measurements["warm_samples"])

    track_execution_time.unit = "seconds"

    def track_peak_cpu_mem(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return measurements["peak_cpu_mem"]

    track_peak_cpu_mem.unit = "bytes"

    def track_compilation_time(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return measurements["compilation_time"]

    track_compilation_time.unit = "seconds"


class IskhakovEtAl2017SimulateGpuPeakMem(_gpu_mem.GpuPeakMem):
    bench_module = "benchmarks.asv.bench_iskhakov_et_al_2017"
    bench_class = "IskhakovEtAl2017Simulate"
    version = "2"


class IskhakovEtAl2017DCEGMSimulate:
    """Simulate the DC-EGM variant from a pre-solved model.

    The simulate path is the standard per-agent grid argmax in both solver
    variants; the DC-EGM variant additionally synthesizes the intrinsic
    budget mask, so this benchmark measures the simulate-side overhead of a
    DC-EGM regime against `IskhakovEtAl2017Simulate`.
    """

    # Version bumped: setup_cache-based combined producer replaces the
    # separate ASV-native time_execution/peakmem_execution benchmarks.
    version = "2"
    timeout = 600

    def _build(self) -> None:
        self.model, self.model_params = _make_model_and_params(
            wealth_n_points=_SIMULATE_WEALTH_N_POINTS,
            consumption_n_points=_SIMULATE_CONSUMPTION_N_POINTS,
            solver="dcegm",
        )
        self.period_to_regime_to_V_arr = self.model.solve(
            params=self.model_params, log_level="off", runtime_checks=False
        )
        self.initial_conditions = _make_initial_conditions(_N_AGENTS)

    def setup_for_gpu_measurement(self) -> None:
        self._build()

    def execute_for_measurement(self) -> None:
        self.model.simulate(
            params=self.model_params,
            initial_conditions=self.initial_conditions,
            solution=self.period_to_regime_to_V_arr,
            log_level="off",
            runtime_checks=False,
        )

    def setup_cache(self) -> dict[str, float | list[float]]:
        return _gpu_mem.measure_combined_with_warm_samples(
            bench_module="benchmarks.asv.bench_iskhakov_et_al_2017",
            bench_class="IskhakovEtAl2017DCEGMSimulate",
            warm_samples=_WARM_SAMPLES,
        )

    def setup(self, cache: dict[str, float | list[float]]) -> None:
        self._measurements = cache

    def track_execution_time(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return statistics.median(measurements["warm_samples"])

    track_execution_time.unit = "seconds"

    def track_peak_cpu_mem(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return measurements["peak_cpu_mem"]

    track_peak_cpu_mem.unit = "bytes"

    def track_compilation_time(
        self, cache: dict[str, float | list[float]] | None = None
    ) -> float:
        measurements = self._measurements if cache is None else cache
        return measurements["compilation_time"]

    track_compilation_time.unit = "seconds"


class IskhakovEtAl2017DCEGMSimulateGpuPeakMem(_gpu_mem.GpuPeakMem):
    bench_module = "benchmarks.asv.bench_iskhakov_et_al_2017"
    bench_class = "IskhakovEtAl2017DCEGMSimulate"
