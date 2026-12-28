import dataclasses
import logging
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from fractions import Fraction
from pathlib import Path
from typing import Literal, Unpack, cast

import jax
import numpy as np
import pandas as pd
import pytest
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec
from numpy.typing import ArrayLike

from _lcm.execution.core_program import (
    CoreExecutionDisposition,
    MaterializedCoreProgram,
    SolveBuildContext,
    core_program_graph,
    materialize_core_program,
)
from _lcm.execution.liveness import PlannedInputLiveness
from _lcm.execution.scheduler import (
    BufferRegistry,
    PeriodTransferCache,
    release_closed_artifacts,
    shard_identities,
    shares_a_buffer,
)
from _lcm.execution.value_transfer import (
    MaterializedTransferObserver,
    ResolvedValueTransfer,
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
    ValueTransferKind,
    apply_value_transfer,
)
from _lcm.grids import categorical
from _lcm.params.edges import regime_kernel_params
from _lcm.solution import backward_induction, period_replay
from _lcm.solution.v_topology import (
    _build_V_arr_template,
    _get_regime_V_shapes_and_shardings,
)
from _lcm.typing import ArgumentTree, ValueTemplate
from _lcm.utils.logging import v_array_has_inf, v_array_has_nan
from lcm import (
    AgeRange,
    CollectiveUtility,
    DeterministicTransition,
    ExecutionConfig,
    Transition,
    fixed_transition,
)
from lcm.ages import AgeGrid
from lcm.exceptions import ExecutionPlanningError, PyLCMError
from lcm.grids import DiscreteGrid, LinSpacedGrid
from lcm.model import Model
from lcm.regime import Regime as UserRegime
from lcm.result import SimulationResult
from lcm.solver_api import SolutionResult
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    RegimeName,
    ScalarFloat,
    ScalarInt,
    StateName,
)
from tests import conftest as test_config
from tests.conftest import AttachResolvedOutputLayoutKwargs
from tests.simulation._profile_comparison import (
    assert_values_agree as assert_agrees_to_ulp,
)
from tests.solution._callback_types import RunPeriodKernelKwargs, RunPeriodKernelResult
from tests.solution._period_lifetime import (
    observe_period_lifetimes,
    shared_view_model,
    unread_pair_model,
)

_STAY_AGES = AgeRange(exclusive_stop=4)
_EXIT_AGES = AgeRange(exclusive_stop=5)


def _two_source_edges(
    *,
    to_retirement: Callable[..., ScalarInt],
    to_retirement_b: Callable[..., ScalarInt],
) -> dict[str, Transition]:
    return {
        "working_life": Transition(
            targets={"retirement": _EXIT_AGES, "working_life": _STAY_AGES},
            law=DeterministicTransition(func=to_retirement),
        ),
        "working_life_b": Transition(
            targets={"retirement": _EXIT_AGES, "working_life_b": _STAY_AGES},
            law=DeterministicTransition(func=to_retirement_b),
        ),
    }


# Run these tests on a four-CPU-device topology. The pin only applies in a
# process whose JAX backends are not yet initialized (a serial run importing
# this module early); otherwise the tests skip. The device-count update is
# attempted FIRST because it is the one that raises after initialization —
# this keeps the pin atomic. The reverse order would flip the default
# platform to CPU (that update succeeds at any time) and then skip, leaving
# every later model build in the process compiled for CPU while arrays from
# earlier accelerator computations stay committed to their device.
try:
    jax.config.update("jax_num_cpu_devices", 4)
    jax.config.update("jax_platform_name", "cpu")
    _PYTEST_PARALLEL = False
except RuntimeError:
    _PYTEST_PARALLEL = True

_skip_pytest_parallel = pytest.mark.skipif(
    _PYTEST_PARALLEL, reason="Can't set num cpus in pytest paralellel"
)


def test_importing_this_module_after_jax_init_leaves_the_platform_unpinned() -> None:
    """The CPU-topology pin is atomic: all of it applies, or none of it.

    Once any JAX backend is initialized, this module's four-CPU-device pin
    can no longer apply and its tests skip. The platform default must then
    stay untouched: a partially applied pin (platform flipped to CPU, device
    count unchanged) would silently retarget every model built later in the
    process onto the CPU, while arrays produced by earlier accelerator
    computations stay committed to their device — a sharding mismatch at the
    first compiled call that mixes them.
    """
    code = (
        "import jax; jax.numpy.zeros(1); "
        "import tests.test_distributed; "
        "print(repr(jax.config.read('jax_platform_name')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).parent.parent,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "''"


def _log_consumption_utility(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    type1: DiscreteState,
    type2: DiscreteState,
) -> ScalarFloat:
    return (jnp.log(consumption) + wealth * 0.001) * type1 * type2


def _spend_consumption(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ScalarFloat:
    return wealth - consumption


def _flip_type2(*, type2: DiscreteState) -> ScalarInt:
    return 1 - type2


def _half_wealth_utility(*, wealth: ContinuousState) -> ScalarFloat:
    return wealth * 0.5


def _half_wealth_by_types_utility(
    *, wealth: ContinuousState, type1: DiscreteState, type2: DiscreteState
) -> ScalarFloat:
    return (wealth * 0.5) * type1 * type2


def _make_correct_distributed_model(
    *,
    distributed: bool = True,
    distribute_type2: bool | None = None,
    retirement_reads_type2: bool = True,
    move_type2: bool = False,
    cell_width: int | None = None,
    agent_width: int | None = None,
    exact_layout: bool = False,
    one_regime_per_period: bool = False,
) -> Model:
    @categorical(ordered=False)
    class RegimeId:
        working_life: ScalarInt
        retirement: ScalarInt

    def next_regime(*, age: ScalarFloat) -> ScalarInt:
        return jnp.where(age >= 4, RegimeId.retirement, RegimeId.working_life)

    if distribute_type2 is False:

        @categorical(ordered=True)
        class Type:
            lowest: ScalarInt
            low: ScalarInt
            high: ScalarInt
            highest: ScalarInt

    else:

        @categorical(ordered=True)
        class Type:
            low: ScalarInt
            high: ScalarInt

    working_life = UserRegime(
        functions={
            "utility": _calculate_exact_layout_utility
            if exact_layout
            else _log_consumption_utility,
        },
        states={
            "wealth": LinSpacedGrid(start=8, stop=72, n_points=9)
            if exact_layout
            else LinSpacedGrid(start=1, stop=100, n_points=10)
        },
        state_transitions={"wealth": _spend_consumption},
        actions={
            "consumption": LinSpacedGrid(start=1, stop=9, n_points=9)
            if exact_layout
            else LinSpacedGrid(start=1, stop=50, n_points=10)
        },
    )

    def retirement_utility_without_type2(
        *, wealth: ContinuousState, type1: DiscreteState
    ) -> ScalarFloat:
        return (wealth * 0.5) * type1

    retirement_utility = (
        _half_wealth_by_types_utility
        if retirement_reads_type2
        else retirement_utility_without_type2
    )

    retirement = UserRegime(
        functions={"utility": retirement_utility},
        states={
            "wealth": LinSpacedGrid(start=8, stop=72, n_points=9)
            if exact_layout
            else LinSpacedGrid(start=1, stop=100, n_points=10)
        },
    )

    return Model(
        regimes={"working_life": working_life, "retirement": retirement},
        ages=AgeGrid(start=0, inclusive_stop=5, step="Y"),
        regime_id_class=RegimeId,
        states={
            "type1": DiscreteGrid(category_class=Type),
            "type2": DiscreteGrid(category_class=Type),
        },
        state_transitions={
            "type1": fixed_transition("type1"),
            "type2": _flip_type2 if move_type2 else fixed_transition("type2"),
        },
        execution_config=ExecutionConfig(
            axis_widths={
                **({"cell": cell_width} if cell_width is not None else {}),
                **({"agent": agent_width} if agent_width is not None else {}),
            },
            sharded_states=(
                *(("type1",) if distributed else ()),
                *(
                    ("type2",)
                    if (distributed if distribute_type2 is None else distribute_type2)
                    else ()
                ),
            ),
        ),
        initial_nodes={0: "working_life"},
        edges={
            "working_life": {"working_life": _STAY_AGES, "retirement": 4}
            if one_regime_per_period
            else Transition(
                targets={"working_life": _STAY_AGES, "retirement": _EXIT_AGES},
                law=DeterministicTransition(func=next_regime),
            )
        },
    )


def _calculate_exact_layout_utility(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    type1: DiscreteState,
    type2: DiscreteState,
) -> ScalarFloat:
    """Keep layout witnesses independent of floating-point contraction choices."""
    return (wealth + consumption) * type1 * type2


def _get_exact_layout_values(
    *, retirement_reads_type2: bool, n_types: int = 4, move_type2: bool = False
) -> dict[int, dict[str, np.ndarray]]:
    """Enumerate the affine Bellman solution with rational arithmetic.

    For each dated type pair, V(w) = slope * w + intercept. The moving type's
    continuation uses its destination type, not its current type. Consumption
    affects the intercept only, so enumerating the nine actions solves each
    period at every wealth. Grid spacing eight, integer actions, and discount
    one-half keep both the reference and the implementation representable.

    Stored values have denominator dividing 64 and magnitude below 1296. The
    extrapolation weights have denominator dividing 8 and absolute sum at most
    13/4. Including discounting and integer utility, all arithmetic lies on the
    1/1024 lattice with magnitude at most 729 + (13/8)*1296 = 2835. Numerators
    stay below 2**22, so separate or fused multiply-add evaluation is exact.

    Even expanding both coordinate weights gives an absolute coefficient sum
    at most 1 + 2*(72/8 + 9/8 + 1) + 2*7 = 149/4. Next-period inputs have
    denominator dividing 32, so expanded partial sums lie on the 1/512 lattice
    and have magnitude at most 729 + (149/8)*1296 = 24867. Their numerators
    stay below 2**24, within float32's significand under reassociation as well.

    Each value carries the trailing member axis of the regime's one member.
    """
    if move_type2 and n_types != 2:
        raise ValueError("The moving type is the binary permutation 1 - type2.")
    values: dict[int, dict[str, np.ndarray]] = {
        period: {"working_life": np.empty((n_types, n_types, 9))} for period in range(5)
    }
    # `working_life`'s declared support names `retirement` at every source age, so
    # the terminal value is solved at every period after the first; it does not
    # depend on the period.
    terminal_shape = (n_types, n_types, 9) if retirement_reads_type2 else (n_types, 9)
    terminal_value = np.empty(terminal_shape)
    values[5] = {}
    continuation: dict[tuple[int, int], tuple[Fraction, Fraction]] = {}
    for type1 in range(n_types):
        for type2 in range(n_types):
            slope = Fraction(type1 * (type2 if retirement_reads_type2 else 1), 2)
            continuation[type1, type2] = (slope, Fraction(0))
            terminal = [float(slope * wealth) for wealth in range(8, 73, 8)]
            index = (type1, type2) if retirement_reads_type2 else type1
            terminal_value[index] = terminal
    for period in reversed(range(5)):
        current: dict[tuple[int, int], tuple[Fraction, Fraction]] = {}
        for type1 in range(n_types):
            for type2 in range(n_types):
                next_type2 = 1 - type2 if move_type2 else type2
                slope, intercept = continuation[type1, next_type2]
                intercept = intercept / 2 + max(
                    (type1 * type2 - slope / 2) * consumption
                    for consumption in range(1, 10)
                )
                slope = type1 * type2 + slope / 2
                current[type1, type2] = (slope, intercept)
                values[period]["working_life"][type1, type2] = [
                    float(slope * wealth + intercept) for wealth in range(8, 73, 8)
                ]
        continuation = current
    for period in range(1, 6):
        values[period]["retirement"] = terminal_value
    return {
        period: {regime: value[..., None] for regime, value in by_regime.items()}
        for period, by_regime in values.items()
    }


def _assert_exact_layout_values(
    *,
    values: Mapping[int, Mapping[str, ArrayLike]],
    retirement_reads_type2: bool,
    n_types: int = 4,
    move_type2: bool = False,
) -> None:
    """Check every state and period against the independent rational solution."""
    expected = _get_exact_layout_values(
        retirement_reads_type2=retirement_reads_type2,
        n_types=n_types,
        move_type2=move_type2,
    )
    assert values.keys() == expected.keys()
    for period, by_regime in values.items():
        assert by_regime.keys() == expected[period].keys()
        for regime, value in by_regime.items():
            np.testing.assert_array_equal(value, expected[period][regime])


# A GridSearch core sums its empty-action and other-Inf counts over every
# state cell, so a state-sharded core reduces that one scalar pair across devices.
_COUNTER_HLO_DTYPE = "s64" if jax.config.x64_enabled else "s32"
_COUNTER_ALL_REDUCE = re.compile(
    rf"(%all-reduce[.\d]*) = \({_COUNTER_HLO_DTYPE}\[\], "
    rf"{_COUNTER_HLO_DTYPE}\[\]\) all-reduce\("
)
_COLLECTIVES = (
    "all-gather",
    "all-reduce",
    "all-to-all",
    "collective-permute",
    "reduce-scatter",
)


def _collectives_beyond_feasibility_counts(*, hlo: str) -> list[str]:
    """Return every HLO line with a collective other than the scalar count pair."""
    counter_names = set(_COUNTER_ALL_REDUCE.findall(hlo))
    return [
        line
        for line in hlo.splitlines()
        if any(collective in line for collective in _COLLECTIVES)
        and not _COUNTER_ALL_REDUCE.search(line)
        and not any(f"get-tuple-element({name})" in line for name in counter_names)
    ]


@pytest.mark.parametrize(
    "line",
    [
        "%all-reduce.3 = f64[] all-reduce(%x), to_apply=%add",
        (
            f"%all-reduce.4 = ({_COUNTER_HLO_DTYPE}[], {_COUNTER_HLO_DTYPE}[], "
            f"{_COUNTER_HLO_DTYPE}[]) all-reduce(%a, %b, %c)"
        ),
        "%all-gather.1 = f64[8] all-gather(%v), dimensions={0}",
        (
            f"%all-reduce.5 = ({_COUNTER_HLO_DTYPE}[1], "
            f"{_COUNTER_HLO_DTYPE}[1]) all-reduce(%a, %b)"
        ),
        "%all-reduce.6 = (s32[], s64[]) all-reduce(%a, %b)",
        "%all-reduce.7 = (s32[], s32[]) all-reduce(%a, %b)"
        if jax.config.x64_enabled
        else "%all-reduce.7 = (s64[], s64[]) all-reduce(%a, %b)",
    ],
)
def test_the_collective_check_reports_anything_but_the_count_pair(line: str) -> None:
    """Only the configured scalar count pair and its unpacking are exempt."""
    counter = (
        f"%all-reduce.2 = ({_COUNTER_HLO_DTYPE}[], {_COUNTER_HLO_DTYPE}[]) "
        "all-reduce(%e, %o), to_apply=%sum"
    )
    unpack = (
        f"%get-tuple-element.7 = {_COUNTER_HLO_DTYPE}[] "
        "get-tuple-element(%all-reduce.2), index=0"
    )

    assert _collectives_beyond_feasibility_counts(
        hlo=f"{counter}\n{unpack}\n{line}"
    ) == [line]


def _assert_exact_layout_grids(*, model: Model) -> None:
    """Check the realized inputs on which the rational reference depends."""
    for regime in model._regimes.values():
        np.testing.assert_array_equal(
            regime.solution.grids["wealth"].to_jax(), np.arange(8, 73, 8)
        )
    np.testing.assert_array_equal(
        model._regimes["working_life"].solution.grids["consumption"].to_jax(),
        np.arange(1, 10),
    )


@pytest.mark.parametrize("retirement_reads_type2", [True, False])
@pytest.mark.parametrize("move_type2", [False, True])
@pytest.mark.parametrize("mutation", ["type1", "type2", "value"])
def test_exact_layout_reference_rejects_misaligned_or_changed_values(
    *, retirement_reads_type2: bool, move_type2: bool, mutation: str
) -> None:
    """Every type axis and an adjacent represented value remain observable."""
    n_types = 2 if move_type2 else 4
    values = _get_exact_layout_values(
        retirement_reads_type2=retirement_reads_type2,
        n_types=n_types,
        move_type2=move_type2,
    )
    _assert_exact_layout_values(
        values=values,
        retirement_reads_type2=retirement_reads_type2,
        n_types=n_types,
        move_type2=move_type2,
    )
    working = values[0]["working_life"]
    if mutation == "value":
        working[1, 1, 0] = np.nextafter(working[1, 1, 0], np.inf)
    else:
        values[0]["working_life"] = np.roll(
            working, 1, axis=0 if mutation == "type1" else 1
        )
    with pytest.raises(AssertionError):
        _assert_exact_layout_values(
            values=values,
            retirement_reads_type2=retirement_reads_type2,
            n_types=n_types,
            move_type2=move_type2,
        )


def _make_one_axis_collective_model(
    *, distributed: bool, enable_jit: bool = True
) -> Model:
    """Tiny collective GridSearch model with one four-device fixed-state axis."""

    @categorical(ordered=False)
    class RegimeId:
        working: ScalarInt
        retired: ScalarInt

    @categorical(ordered=True)
    class Type:
        lowest: ScalarInt
        low: ScalarInt
        high: ScalarInt
        highest: ScalarInt

    def utility_f(
        *, wealth: ContinuousState, consumption: ContinuousAction, type1: DiscreteState
    ) -> ScalarFloat:
        return jnp.log(consumption) + 0.01 * wealth + 0.1 * type1

    def utility_m(
        *, wealth: ContinuousState, consumption: ContinuousAction, type1: DiscreteState
    ) -> ScalarFloat:
        return 1.1 * jnp.log(consumption) + 0.02 * wealth + 0.2 * type1

    def terminal_f(*, wealth: ContinuousState, type1: DiscreteState) -> ScalarFloat:
        return 0.5 * wealth + 0.1 * type1

    def terminal_m(*, wealth: ContinuousState, type1: DiscreteState) -> ScalarFloat:
        return 0.4 * wealth + 0.2 * type1

    return Model(
        regimes={
            "working": UserRegime(
                states={"wealth": LinSpacedGrid(start=1, stop=4, n_points=4)},
                state_transitions={"wealth": _spend_consumption},
                actions={"consumption": LinSpacedGrid(start=0.5, stop=1, n_points=2)},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": utility_m, "f": utility_f}, tie_order=("f", "m")
                    )
                },
            ),
            "retired": UserRegime(
                states={"wealth": LinSpacedGrid(start=1, stop=4, n_points=4)},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": terminal_m, "f": terminal_f},
                        tie_order=("f", "m"),
                    )
                },
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=RegimeId,
        enable_jit=enable_jit,
        states={"type1": DiscreteGrid(category_class=Type)},
        execution_config=ExecutionConfig(
            sharded_states=("type1",) if distributed else ()
        ),
        state_transitions={"type1": fixed_transition("type1")},
        initial_nodes={0: "working"},
        edges={"working": {"retired": 0}},
    )


@pytest.fixture
def correct_distributed_model() -> Model:
    return _make_correct_distributed_model()


def _make_wrong_distributed_model() -> Model:
    """A model whose two distributed grids need nine devices, not four."""

    @categorical(ordered=False)
    class RegimeId:
        working_life: ScalarInt
        retirement: ScalarInt

    def next_regime(*, age: ScalarFloat) -> ScalarInt:
        return jnp.where(age >= 4, RegimeId.retirement, RegimeId.working_life)

    @categorical(ordered=True)
    class Type:
        low: ScalarInt
        medium: ScalarInt
        high: ScalarInt

    working_life = UserRegime(
        functions={
            "utility": _log_consumption_utility,
        },
        states={
            "wealth": LinSpacedGrid(
                start=1,
                stop=100,
                n_points=10,
            ),
        },
        state_transitions={"wealth": _spend_consumption},
        actions={"consumption": LinSpacedGrid(start=1, stop=50, n_points=10)},
    )

    retirement = UserRegime(
        functions={"utility": _half_wealth_by_types_utility},
        states={
            "wealth": LinSpacedGrid(start=1, stop=100, n_points=10),
        },
    )

    return Model(
        regimes={"working_life": working_life, "retirement": retirement},
        ages=AgeGrid(start=0, inclusive_stop=5, step="Y"),
        regime_id_class=RegimeId,
        states={
            "type1": DiscreteGrid(category_class=Type),
            "type2": DiscreteGrid(category_class=Type),
        },
        execution_config=ExecutionConfig(sharded_states=("type1", "type2")),
        state_transitions={
            "type1": fixed_transition("type1"),
            "type2": fixed_transition("type2"),
        },
        initial_nodes={0: "working_life"},
        edges={
            "working_life": Transition(
                targets={"working_life": _STAY_AGES, "retirement": _EXIT_AGES},
                law=DeterministicTransition(func=next_regime),
            )
        },
    )


@_skip_pytest_parallel
def test_solution_running_on_multiple_cpus(correct_distributed_model: Model) -> None:
    """Test that distribution over multiple CPU's works for solution."""

    period_to_regime_to_V_arr = correct_distributed_model.solve(
        log_level="debug",
        params={"discount_factor": 0.95},
    )

    assert period_to_regime_to_V_arr.values[0]["working_life"].sharding.num_devices == 4


@_skip_pytest_parallel
def test_distributed_solve_matches_single_device_per_type() -> None:
    """Keep each type's values within one ULP at the array's scale.

    Sharding the permanent type axes changes the compiled program's shape.
    The per-type continuation read preserves coordinates and dtype exactly;
    published values can carry one ULP of rounding at the array's scale.
    """
    params = {"discount_factor": 0.95}
    sharded = (
        _make_correct_distributed_model(distributed=True)
        .solve(log_level="debug", params=params)
        .values
    )
    single = (
        _make_correct_distributed_model(distributed=False)
        .solve(log_level="debug", params=params)
        .values
    )

    assert sharded.keys() == single.keys()
    for period, regime_to_V_arr in sharded.items():
        assert regime_to_V_arr.keys() == single[period].keys()
        for regime_name, V_arr in regime_to_V_arr.items():
            got = np.asarray(V_arr)
            expected = np.asarray(single[period][regime_name])
            assert (got.shape, got.dtype) == (expected.shape, expected.dtype)
            test_config.assert_agrees_to_ulp(
                got=got,
                expected=expected,
                n_ulp=1,
                operand_magnitude=float(np.abs(expected).max(initial=0.0)),
                err_msg=f"regime {regime_name!r}, period {period}",
            )


def _compiled_solve_kernel_hlo(
    *, model: Model, regime_name: RegimeName, period: int, cell_width: int | None = None
) -> str:
    """Lower and compile a regime's period kernel exactly as backward induction does.

    Reproduces the AOT lowering args (sharded states, sharded continuation-V
    template, flat params) so the optimized HLO reflects the real solve, then
    returns its text for collective inspection.
    """
    flat_params = model._process_params(params={"discount_factor": 0.95})
    regimes = model._regimes
    topology = _get_regime_V_shapes_and_shardings(
        regimes=regimes, flat_params=flat_params
    )
    templates = {
        name: _build_V_arr_template(topology=topo) for name, topo in topology.items()
    }
    next_regime_to_V_arr = frozendict(
        {
            name: jnp.zeros(t.shape, dtype=t.dtype, device=t.sharding)
            for name, t in templates.items()
        }
    )
    regime = regimes[regime_name]
    period_kernel = regime.solution.period_kernels[period]
    # Materialize and resolve every native program exactly as backward induction
    # does (GridSearch carries the sole `"main"` program), so the optimized HLO
    # reflects the real sharded continuation read and planner-owned tile width.
    texts: list[str] = []
    for core_key, declaration in core_program_graph(kernel=period_kernel).items():
        materialized = materialize_core_program(
            program=declaration,
            context=SolveBuildContext(
                state_action_space=regime.solution.state_action_space(
                    regime_params=regime_kernel_params(
                        flat_params=flat_params, regime_name=regime_name
                    )
                ),
                next_regime_to_V_arr=next_regime_to_V_arr,
                next_regime_to_continuation=frozendict({}),
                flat_params=flat_params,
                period=period,
                ages=model._time,
            ),
        )
        resolved = backward_induction._resolve_program_for_execution(
            program=materialized,
            tile_widths=frozendict(
                {
                    axis.name: (
                        cell_width
                        if axis.name == "cell" and cell_width
                        else axis.extent
                    )
                    for axis in materialized.requirements.axes
                }
            ),
            source_value_template=next_regime_to_V_arr[regime_name],
            source=(regime_name, period, core_key),
        )
        text = (
            jax.jit(
                resolved.function,
                static_argnames=tuple(resolved.static_kwargs),
            )
            .lower(**resolved.arguments, **resolved.static_kwargs)
            .compile()
            .as_text()
        )
        assert text is not None
        texts.append(text)
    hlo = "\n".join(texts)
    assert hlo
    return hlo


@_skip_pytest_parallel
@pytest.mark.parametrize("cell_width", [1, 3])
def test_distributed_solve_kernel_does_not_all_gather_continuation_v(
    *, cell_width: int
) -> None:
    """The backward-induction kernel reads only its device-local continuation V.

    `type1`/`type2` never transition, so a regime's continuation depends only on
    its own type slice of the next-period V-array. Sharded on those axes, the
    interpolation must run device-locally — the optimized kernel contains no
    `all-gather` collective assembling the full continuation V on every device.
    """
    model = _make_correct_distributed_model(distributed=True)
    hlo = _compiled_solve_kernel_hlo(
        model=model, regime_name="working_life", period=0, cell_width=cell_width
    )
    assert "all-gather" not in hlo


@_skip_pytest_parallel
@pytest.mark.parametrize("regime_name", ["working_life", "retirement"])
def test_sharded_coordinates_are_outside_the_cell_product(
    *, regime_name: RegimeName
) -> None:
    """Both terminal and mixed fixed/moving state axes keep native placement."""
    model = _make_correct_distributed_model(move_type2=True, cell_width=3)
    kernel = next(iter(model._regimes[regime_name].solution.period_kernels.values()))
    program = core_program_graph(kernel=kernel)["main"]
    assert tuple(
        (axis.state_names, axis.extent) for axis in program.requirements.tiled_axes
    ) == ((("wealth",), 10),)


@_skip_pytest_parallel
@pytest.mark.parametrize("cell_width", [1, 3, None])
def test_terminal_cell_tiling_does_not_gather_coordinates_or_outputs(
    *, cell_width: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_correct_distributed_model(
        distribute_type2=False, cell_width=cell_width
    )
    observed = []
    original_attach = backward_induction._attach_resolved_output_layout

    def capture_terminal(
        **kwargs: Unpack[AttachResolvedOutputLayoutKwargs],
    ) -> backward_induction.PlannedCore:
        core = original_attach(**kwargs)
        if "action_product" not in core.tile_widths:
            hlo = cast("jax.stages.Compiled", core.compiled).as_text()
            if hlo is None:
                raise AssertionError("Compiled terminal program has no HLO.")
            observed.append(hlo.lower())
        return core

    monkeypatch.setattr(
        backward_induction, "_attach_resolved_output_layout", capture_terminal
    )
    model.solve(log_level="off", params={"discount_factor": 0.95})
    assert (bool(observed), all("all-gather" not in hlo for hlo in observed)) == (
        True,
        True,
    )


@_skip_pytest_parallel
@pytest.mark.parametrize("cell_width", [1, 3])
@pytest.mark.parametrize("exact_layout", [False, True], ids=["nonlinear", "exact"])
def test_mixed_outer_state_axes_preserve_values(
    *, cell_width: int, exact_layout: bool
) -> None:
    """A moving sharded axis and a co-mapped fixed axis retain their state order."""
    models = tuple(
        _make_correct_distributed_model(
            distributed=distributed,
            move_type2=True,
            cell_width=cell_width,
            exact_layout=exact_layout,
        )
        for distributed in (True, False)
    )
    if exact_layout:
        for model in models:
            _assert_exact_layout_grids(model=model)
    candidate, reference = (
        model.solve(
            log_level="off",
            params={"discount_factor": 0.5 if exact_layout else 0.95},
        )
        for model in models
    )
    if exact_layout:
        for solution in (candidate, reference):
            _assert_exact_layout_values(
                values=solution.values,
                retirement_reads_type2=True,
                n_types=2,
                move_type2=True,
            )
    else:
        actual = np.asarray(candidate.values[0]["working_life"])
        expected = np.asarray(reference.values[0]["working_life"])
        assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype)
        test_config.assert_agrees_to_ulp(
            got=actual,
            expected=expected,
            n_ulp=4,
            operand_magnitude=float(max(np.abs(actual).max(), np.abs(expected).max())),
        )


@_skip_pytest_parallel
def test_planned_solve_rejects_a_replicated_output_injected_after_kernel_call(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A planned V cannot be repaired after the GridSearch adapter returns.

    The injection happens after the adapter's full-output assertion.  The
    generic publication seam therefore checks the actual ``KernelOutput`` too
    and fails closed instead of silently device-putting it into place.
    """
    model = _make_correct_distributed_model(distribute_type2=False)
    original_run_period_kernel = backward_induction._run_period_kernel
    replicated_outputs: list[str] = []

    def emit_replicated_V(
        **kwargs: Unpack[RunPeriodKernelKwargs],
    ) -> RunPeriodKernelResult:
        output = original_run_period_kernel(**kwargs)
        value = jnp.asarray(output.value)
        if isinstance(value.sharding, NamedSharding):
            replicated_outputs.append(kwargs["regime"].name)
            return dataclasses.replace(
                output,
                value=jax.device_put(
                    value, NamedSharding(value.sharding.mesh, PartitionSpec())
                ),
            )
        return output

    monkeypatch.setattr(backward_induction, "_run_period_kernel", emit_replicated_V)

    with pytest.raises(
        AssertionError, match=r"An assembled period value.*is not its template"
    ):
        model.solve(
            log_level="off",
            params={"discount_factor": 0.95},
        )

    assert replicated_outputs, "no kernel output was replicated; test is inert"


@_skip_pytest_parallel
def test_grid_search_aot_output_layout_is_native_local_and_deduplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real AOT GridSearch outputs are born sharded without repair or collectives."""
    model = _make_correct_distributed_model(distribute_type2=False, exact_layout=True)
    working_kernels = model._regimes["working_life"].solution.period_kernels
    assert working_kernels
    assert all(
        core_program_graph(kernel=kernel)["main"].disposition
        is CoreExecutionDisposition.PLANNED
        for kernel in working_kernels.values()
    )
    assert all(
        core_program_graph(kernel=kernel)["main"].disposition_reason is None
        for kernel in working_kernels.values()
    )
    single_model = _make_correct_distributed_model(
        distributed=False, distribute_type2=False, exact_layout=True
    )
    _assert_exact_layout_grids(model=model)
    _assert_exact_layout_grids(model=single_model)
    single = single_model.solve(log_level="off", params={"discount_factor": 0.5}).values
    captured = []
    original_attach = backward_induction._attach_resolved_output_layout

    def capture_planned_core(
        **kwargs: Unpack[AttachResolvedOutputLayoutKwargs],
    ) -> backward_induction.PlannedCore:
        core = original_attach(**kwargs)
        if hasattr(core, "layout"):
            captured.append(core)
        return core

    monkeypatch.setattr(
        backward_induction, "_attach_resolved_output_layout", capture_planned_core
    )

    distributed = model.solve(log_level="off", params={"discount_factor": 0.5}).values

    assert captured
    assert len({id(core.compiled) for core in captured}) < len(captured)
    transfers = tuple(
        transfer for core in captured for transfer in core.input_transfer_plan
    )
    assert transfers
    assert {transfer.kind for transfer in transfers} == {
        ValueTransferKind.ALIGNED_LOCAL
    }
    assert len({transfer.source for transfer in transfers}) == len(transfers)
    for transfer in transfers:
        assert transfer.target.kind is ValueArtifactKind.REGIME_VALUE
        assert transfer.target.period == transfer.source.source_period + 1
        assert transfer.source.path[0] == transfer.target.regime
        assert isinstance(transfer.stored_sharding, NamedSharding)
        assert transfer.source_sharding == transfer.stored_sharding
    for core in captured:
        assert core.compiled.output_shardings == core.layout.out_shardings
    hlo = "\n".join(core.compiled.as_text().lower() for core in captured)
    assert _COUNTER_ALL_REDUCE.search(hlo)
    assert _collectives_beyond_feasibility_counts(hlo=hlo) == []

    assert model._regimes["working_life"].solution.state_names == (
        "type1",
        "type2",
        "wealth",
    )
    for period, regime_to_value in distributed.items():
        for regime_name, value in regime_to_value.items():
            assert isinstance(value.sharding, NamedSharding)
            assert value.sharding.spec == PartitionSpec("type1", None, None)
            np.testing.assert_array_equal(value, single[period][regime_name])

    _assert_exact_layout_values(values=single, retirement_reads_type2=True)
    _assert_exact_layout_values(values=distributed, retirement_reads_type2=True)


@_skip_pytest_parallel
def test_grid_search_same_mesh_rank_specific_value_input_stays_aligned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A target keeps its own rank-specific spec on a shared execution mesh."""
    model = _make_correct_distributed_model(
        distribute_type2=False,
        retirement_reads_type2=False,
        exact_layout=True,
    )
    captured = []
    original_attach = backward_induction._attach_resolved_output_layout

    def capture_planned_core(
        **kwargs: Unpack[AttachResolvedOutputLayoutKwargs],
    ) -> backward_induction.PlannedCore:
        core = original_attach(**kwargs)
        if hasattr(core, "layout"):
            captured.append(core)
        return core

    monkeypatch.setattr(
        backward_induction, "_attach_resolved_output_layout", capture_planned_core
    )
    params = {"discount_factor": 0.5}
    distributed = model.solve(log_level="off", params=params).values

    assert model._regimes["working_life"].solution.state_names == (
        "type1",
        "type2",
        "wealth",
    )
    assert model._regimes["retirement"].solution.state_names == ("type1", "wealth")
    matching = [
        (core, transfer)
        for core in captured
        for transfer in core.input_transfer_plan
        if transfer.source.source_period == 4
        and transfer.source.source_regime == "working_life"
        and transfer.target.period == 5
        and transfer.target.regime == "retirement"
    ]
    assert len(matching) == 1
    core, transfer = matching[0]
    assert transfer.kind is ValueTransferKind.ALIGNED_LOCAL

    target_sharding = distributed[5]["retirement"].sharding
    source_output_sharding = distributed[4]["working_life"].sharding
    assert isinstance(target_sharding, NamedSharding)
    assert isinstance(source_output_sharding, NamedSharding)
    assert target_sharding.mesh == source_output_sharding.mesh
    assert target_sharding.spec == PartitionSpec("type1", None)
    assert source_output_sharding.spec == PartitionSpec("type1", None, None)
    assert transfer.stored_sharding == target_sharding
    assert transfer.source_sharding == target_sharding

    single_model = _make_correct_distributed_model(
        distributed=False,
        distribute_type2=False,
        retirement_reads_type2=False,
        exact_layout=True,
    )
    _assert_exact_layout_grids(model=model)
    _assert_exact_layout_grids(model=single_model)
    single = single_model.solve(log_level="off", params=params).values
    for period, regime_to_value in distributed.items():
        for regime_name, value in regime_to_value.items():
            np.testing.assert_array_equal(value, single[period][regime_name])

    _assert_exact_layout_values(values=single, retirement_reads_type2=False)
    _assert_exact_layout_values(values=distributed, retirement_reads_type2=False)

    hlo = core.compiled.as_text().lower()
    assert _COUNTER_ALL_REDUCE.search(hlo)
    assert _collectives_beyond_feasibility_counts(hlo=hlo) == []


def _make_two_source_distributed_model() -> Model:
    """Two working regimes of one period reading one `retirement` value.

    `working_life` and `working_life_b` are active over the same ages and both
    transition into `retirement` at the same age, so at the last working period
    two source cores read the one stored `retirement` value. The distributed
    `type1` state puts both sources and the target on the same four-device mesh.
    """

    @categorical(ordered=False)
    class RegimeId:
        working_life: ScalarInt
        working_life_b: ScalarInt
        retirement: ScalarInt

    @categorical(ordered=True)
    class Type:
        lowest: ScalarInt
        low: ScalarInt
        high: ScalarInt
        highest: ScalarInt

    def working_utility(
        *, wealth: ContinuousState, consumption: ContinuousAction, type1: DiscreteState
    ) -> ScalarFloat:
        return (jnp.log(consumption) + wealth * 0.001) * type1

    def next_wealth(
        *, wealth: ContinuousState, consumption: ContinuousAction
    ) -> ScalarFloat:
        return wealth - consumption

    def to_retirement(age: ScalarInt) -> ScalarInt:
        return jnp.where(age >= 4, RegimeId.retirement, RegimeId.working_life)

    def to_retirement_b(age: ScalarInt) -> ScalarInt:
        return jnp.where(age >= 4, RegimeId.retirement, RegimeId.working_life_b)

    def retirement_utility(
        *, wealth: ContinuousState, type1: DiscreteState
    ) -> ScalarFloat:
        return (wealth * 0.5) * type1

    working = UserRegime(
        functions={"utility": working_utility},
        states={"wealth": LinSpacedGrid(start=1, stop=100, n_points=10)},
        state_transitions={"wealth": next_wealth},
        actions={"consumption": LinSpacedGrid(start=1, stop=50, n_points=10)},
    )
    return Model(
        regimes={
            "working_life": working,
            "working_life_b": working,
            "retirement": UserRegime(
                functions={"utility": retirement_utility},
                states={"wealth": LinSpacedGrid(start=1, stop=100, n_points=10)},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=5, step="Y"),
        regime_id_class=RegimeId,
        states={"type1": DiscreteGrid(category_class=Type)},
        execution_config=ExecutionConfig(sharded_states=("type1",)),
        state_transitions={"type1": fixed_transition("type1")},
        initial_nodes={0: ("working_life", "working_life_b")},
        edges=_two_source_edges(
            to_retirement=to_retirement, to_retirement_b=to_retirement_b
        ),
    )


@_skip_pytest_parallel
def test_two_sources_reading_one_target_share_one_planned_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One target value read by two source regimes of a period is marked shared."""
    model = _make_two_source_distributed_model()
    captured = []
    original_attach = backward_induction._attach_resolved_output_layout

    def capture_planned_core(
        **kwargs: Unpack[AttachResolvedOutputLayoutKwargs],
    ) -> backward_induction.PlannedCore:
        core = original_attach(**kwargs)
        if hasattr(core, "layout"):
            captured.append(core)
        return core

    monkeypatch.setattr(
        backward_induction, "_attach_resolved_output_layout", capture_planned_core
    )
    model.solve(log_level="off", params={"discount_factor": 0.95})
    shared = [
        transfer
        for core in captured
        for transfer in core.input_transfer_plan
        if transfer.reused_by_several_consumers
    ]

    assert len({transfer.source.source_regime for transfer in shared}) == 2


@_skip_pytest_parallel
def test_one_source_reading_a_target_leaves_its_transfer_unshared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A value each period reads from one source core alone is not marked shared."""
    model = _make_correct_distributed_model(distribute_type2=False)
    captured = []
    original_attach = backward_induction._attach_resolved_output_layout

    def capture_planned_core(
        **kwargs: Unpack[AttachResolvedOutputLayoutKwargs],
    ) -> backward_induction.PlannedCore:
        core = original_attach(**kwargs)
        if hasattr(core, "layout"):
            captured.append(core)
        return core

    monkeypatch.setattr(
        backward_induction, "_attach_resolved_output_layout", capture_planned_core
    )
    model.solve(log_level="off", params={"discount_factor": 0.95})
    transfers = [transfer for core in captured for transfer in core.input_transfer_plan]

    assert transfers, "no transfer was planned; the test is inert"
    assert not any(transfer.reused_by_several_consumers for transfer in transfers)


@_skip_pytest_parallel
def test_value_transfer_copies_a_named_target_onto_a_single_device_source() -> None:
    """A sharded value read by a single-device core is copied onto that device."""
    # A regime that prunes a sharded state runs on one device, so a model does
    # reach this direction. This check pins the catalogue entry itself, so the
    # pair stays classified independently of which models produce it.
    target_sharding = NamedSharding(
        jax.make_mesh((4,), ("type1",)),
        PartitionSpec("type1"),
    )
    source_sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])

    resolved = backward_induction._resolve_value_transfer_layout(
        stored_sharding=target_sharding,
        source_execution_sharding=source_sharding,
    )

    assert resolved == (ValueTransferKind.COPY_TO_SOURCE_LAYOUT, source_sharding)


@_skip_pytest_parallel
@pytest.mark.parametrize("enable_jit", [True, False])
def test_collective_grid_search_value_has_planned_state_layout(
    *, enable_jit: bool
) -> None:
    """Collective V keeps its member axis replicated, compiled or eager.

    Values agree across differently fused device topologies to dtype-scale rounding;
    layout remains exact.
    """
    distributed_model = _make_one_axis_collective_model(
        distributed=True, enable_jit=enable_jit
    )
    working_kernels = distributed_model._regimes["working"].solution.period_kernels
    assert working_kernels
    assert all(
        core_program_graph(kernel=kernel)["main"].disposition
        is CoreExecutionDisposition.PLANNED
        for kernel in working_kernels.values()
    )
    assert all(
        core_program_graph(kernel=kernel)["main"].disposition_reason is None
        for kernel in working_kernels.values()
    )
    single_model = _make_one_axis_collective_model(distributed=False)

    distributed_values = distributed_model.solve(
        log_level="off",
        params={"discount_factor": 0.95},
    )
    single_values = single_model.solve(
        log_level="off",
        params={"discount_factor": 0.95},
    )

    for period, regime_to_value in distributed_values.values.items():
        for regime_name, value in regime_to_value.items():
            assert value.shape == (4, 4, 2)
            # The state axis is split over the devices, the member axis is whole.
            assert isinstance(value.sharding, NamedSharding)
            assert value.sharding.is_equivalent_to(
                NamedSharding(value.sharding.mesh, PartitionSpec("type1", None)),
                value.ndim,
            )
            reference = single_values.values[period][regime_name]
            eps = np.finfo(np.asarray(value).dtype).eps
            np.testing.assert_allclose(value, reference, rtol=2 * eps, atol=2 * eps)


@_skip_pytest_parallel
def test_solve_returns_eagerly_materialised_V_arrs(
    correct_distributed_model: Model,
) -> None:
    """Every V_arr shard is materialised before `solve()` returns.

    Backward induction must drain the device-side compute graph before
    the simulate phase consumes the V_arrs, so V stays sharded but no
    pending kernels leak from solve to simulate.
    """
    period_to_regime_to_V_arr = correct_distributed_model.solve(
        log_level="debug",
        params={"discount_factor": 0.95},
    )
    for regime_to_V_arr in period_to_regime_to_V_arr.values.values():
        for V_arr in regime_to_V_arr.values():
            for shard in V_arr.addressable_shards:
                assert shard.data.is_ready()


@_skip_pytest_parallel
def test_simulate_returns_eagerly_materialised_V_arrs(
    correct_distributed_model: Model,
) -> None:
    """Every V_arr in the `SimulationResult` is materialised before `simulate()`
    returns.

    Forward simulation must drain its lazy compute graph before returning so
    downstream consumers (`to_dataframe`, `save`, anything that reads from
    `raw_results`) start with concrete arrays rather than pending kernels.
    """
    res = correct_distributed_model.simulate(
        log_level="debug",
        params={"discount_factor": 0.95},
        initial_conditions={
            "age": jnp.full(36, 0),
            "wealth": jnp.full(36, 100.0),
            "type1": jnp.full(36, 1),
            "type2": jnp.full(36, 1),
            "regime_id": jnp.zeros(36, dtype=jnp.int32),
        },
        seed=12345,
    )
    for regime_period_data in res._raw_results.values():
        for period_data in regime_period_data.values():
            for shard in period_data.V_arr.addressable_shards:
                assert shard.data.is_ready()


@_skip_pytest_parallel
def test_simulation_running_on_multiple_cpus(correct_distributed_model: Model) -> None:
    """Test that distribution over multiple CPU's works for simulation."""

    res = correct_distributed_model.simulate(
        log_level="debug",
        params={"discount_factor": 0.95},
        initial_conditions={
            "age": jnp.full(36, 0),
            "wealth": jnp.full(36, 100.0),
            "type1": jnp.full(36, 1),
            "type2": jnp.full(36, 1),
            "regime_id": jnp.zeros(36, dtype=jnp.int32),
        },
        seed=12345,
    )

    assert res._raw_results["working_life"][2].states["type1"].sharding.num_devices == 4
    assert res._raw_results["working_life"][2].states["type2"].sharding.num_devices == 4
    assert (
        res._raw_results["working_life"][2].states["wealth"].sharding.num_devices == 4
    )


@_skip_pytest_parallel
def test_save_load_preserves_sharding_and_dataframe(
    *, correct_distributed_model: Model, tmp_path: Path
) -> None:
    """`save` / `load` round-trip preserves per-shard data and DataFrame output.

    Arrays must travel through the on-disk format without an implicit
    gather: each shard is written and restored on the same device mesh,
    and the `to_dataframe()` projection is byte-identical to the
    in-memory result.
    """
    res = correct_distributed_model.simulate(
        log_level="debug",
        params={"discount_factor": 0.95},
        initial_conditions={
            "age": jnp.full(36, 0),
            "wealth": jnp.full(36, 100.0),
            "type1": jnp.full(36, 1),
            "type2": jnp.full(36, 1),
            "regime_id": jnp.zeros(36, dtype=jnp.int32),
        },
        seed=12345,
    )

    save_dir = tmp_path / "result"
    res.save(directory=save_dir)
    loaded = SimulationResult.load(directory=save_dir)

    for period, regime_dict in res._step_to_regime_to_V_arr.items():
        for regime_name, V_arr in regime_dict.items():
            loaded_V = loaded._step_to_regime_to_V_arr[period][regime_name]
            assert loaded_V.sharding.num_devices == V_arr.sharding.num_devices
            for original_shard, loaded_shard in zip(
                V_arr.addressable_shards,
                loaded_V.addressable_shards,
                strict=True,
            ):
                assert loaded_shard.data.shape == original_shard.data.shape

    pd.testing.assert_frame_equal(loaded.to_dataframe(), res.to_dataframe())


@_skip_pytest_parallel
def test_compiled_simulation_running_on_multiple_cpus() -> None:
    """Compiled simulate functions run on multi-device-sharded inputs.

    With distributed grids the
    runtime state and value-function arrays are device-sharded, so the
    compiled programs must be lowered with shardings matching what runtime
    dispatches rather than single-device defaults.
    """
    model = _make_correct_distributed_model()

    res = model.simulate(
        log_level="debug",
        params={"discount_factor": 0.95},
        initial_conditions={
            "age": jnp.full(36, 0),
            "wealth": jnp.full(36, 100.0),
            "type1": jnp.full(36, 1),
            "type2": jnp.full(36, 1),
            "regime_id": jnp.zeros(36, dtype=jnp.int32),
        },
        seed=12345,
    )

    assert (
        res._raw_results["working_life"][2].states["wealth"].sharding.num_devices == 4
    )


@_skip_pytest_parallel
def test_model_error_if_grid_product_exceeds_devices() -> None:
    """Building the model raises when its distributed grids outnumber the devices.

    The planner assigns every regime its devices while the model is built, so a
    product of extents no device set can carry is named there rather than at
    the first solve.
    """
    with pytest.raises(PyLCMError, match="must not exceed the number"):
        _make_wrong_distributed_model()


@_skip_pytest_parallel
def test_simulation_pads_non_device_multiple_agent_count(
    correct_distributed_model: Model,
) -> None:
    """An agent count that is not a multiple of the device count simulates cleanly.

    Distributed grids shard agents across devices, which needs the leading axis to
    divide evenly. pylcm pads internally (duplicating the last agent up to the next
    device multiple) and trims the pad rows back out, so 5 agents on 4 devices
    yields a result with exactly 5 agents.
    """
    result = correct_distributed_model.simulate(
        log_level="debug",
        params={"discount_factor": 0.95},
        initial_conditions={
            "age": jnp.full(5, 0),
            "wealth": jnp.full(5, 100.0),
            "type1": jnp.full(5, 1),
            "type2": jnp.full(5, 1),
            "regime_id": jnp.zeros(5, dtype=jnp.int32),
        },
        seed=12345,
    )

    assert result.n_agents == 5
    assert result.to_dataframe()["agent_id"].nunique() == 5


@_skip_pytest_parallel
@pytest.mark.parametrize("agent_batch_size", [3, 4])
def test_distributed_simulation_with_agent_batching_matches_single_pass(
    *,
    correct_distributed_model: Model,
    agent_batch_size: int,
) -> None:
    """Chunked simulate under distributed grids equals the single-pass result.

    The value-function arrays stay sharded across the devices throughout; each
    agent chunk is placed onto the agent mesh axis before its period loop, so
    chunking bounds the per-chunk device workspace without gathering anything onto
    one device. A batch size that does not divide the device count (3 on 4
    devices) is rounded up to the next device multiple.
    """
    initial_conditions = {
        "age": jnp.full(8, 0),
        "wealth": jnp.linspace(50.0, 120.0, 8),
        "type1": jnp.ones(8, dtype=jnp.int32),
        "type2": jnp.ones(8, dtype=jnp.int32),
        "regime_id": jnp.zeros(8, dtype=jnp.int32),
    }
    single_pass = correct_distributed_model.simulate(
        log_level="off",
        params={"discount_factor": 0.95},
        initial_conditions=initial_conditions,
        seed=12345,
    )
    chunked = _make_correct_distributed_model(agent_width=agent_batch_size).simulate(
        log_level="off",
        params={"discount_factor": 0.95},
        initial_conditions=initial_conditions,
        seed=12345,
    )
    pd.testing.assert_frame_equal(chunked.to_dataframe(), single_pass.to_dataframe())


@_skip_pytest_parallel
def test_distributed_simulation_pads_agents_to_a_chunk_multiple() -> None:
    """A chunk size that does not divide the agent count simulates cleanly.

    Under distributed grids the chunk size is rounded up to a device multiple
    and every chunk must match the compiled shape, so the agent axis is
    padded up to a chunk multiple (duplicating the last agent) and the pad
    rows are trimmed back out — the result holds exactly the real agents and
    equals the single-pass result.
    """
    model = _make_correct_distributed_model()
    initial_conditions = {
        "age": jnp.full(12, 0),
        "wealth": jnp.linspace(50.0, 120.0, 12),
        "type1": jnp.ones(12, dtype=jnp.int32),
        "type2": jnp.ones(12, dtype=jnp.int32),
        "regime_id": jnp.zeros(12, dtype=jnp.int32),
    }
    single_pass = model.simulate(
        log_level="off",
        params={"discount_factor": 0.95},
        initial_conditions=initial_conditions,
        seed=12345,
    )
    chunked = _make_correct_distributed_model(agent_width=8).simulate(
        log_level="off",
        params={"discount_factor": 0.95},
        initial_conditions=initial_conditions,
        seed=12345,
    )
    assert chunked.n_agents == 12
    pd.testing.assert_frame_equal(chunked.to_dataframe(), single_pass.to_dataframe())


def _make_partially_distributed_model(*, distributed: bool) -> Model:
    """Model where one regime has distributed grids and the other does not."""

    @categorical(ordered=False)
    class RegimeId:
        working_life: ScalarInt
        retirement: ScalarInt

    def next_regime(*, age: ScalarFloat) -> ScalarInt:
        return jnp.where(age >= 4, RegimeId.retirement, RegimeId.working_life)

    @categorical(ordered=True)
    class Type:
        low: ScalarInt
        high: ScalarInt

    working_life = UserRegime(
        functions={
            "utility": _log_consumption_utility,
        },
        states={
            "wealth": LinSpacedGrid(start=1, stop=100, n_points=10),
        },
        state_transitions={"wealth": _spend_consumption},
        actions={"consumption": LinSpacedGrid(start=1, stop=50, n_points=10)},
    )

    retirement = UserRegime(
        functions={"utility": _half_wealth_utility},
        states={"wealth": LinSpacedGrid(start=1, stop=100, n_points=10)},
    )

    return Model(
        regimes={"working_life": working_life, "retirement": retirement},
        ages=AgeGrid(start=0, inclusive_stop=5, step="Y"),
        regime_id_class=RegimeId,
        states={
            "type1": DiscreteGrid(category_class=Type),
            "type2": DiscreteGrid(category_class=Type),
        },
        execution_config=ExecutionConfig(
            sharded_states=("type1", "type2") if distributed else (),
            # The values are compared step by step, also where they are zero up to
            # rounding.
            arithmetic="exact",
        ),
        state_transitions={
            "type1": fixed_transition("type1"),
            "type2": fixed_transition("type2"),
        },
        initial_nodes={0: "working_life"},
        edges={
            "working_life": Transition(
                targets={"working_life": _STAY_AGES, "retirement": _EXIT_AGES},
                law=DeterministicTransition(func=next_regime),
            )
        },
    )


@pytest.fixture
def partially_distributed_model() -> Model:
    """Return the mixed-layout model used by solve and transfer tests."""
    return _make_partially_distributed_model(distributed=True)


@_skip_pytest_parallel
def test_solve_with_partial_distribution_returns_correct_shardings(
    *,
    partially_distributed_model: Model,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single-device target is copied as a replicated source-mesh input."""
    captured = []
    original_attach = backward_induction._attach_resolved_output_layout

    def capture_planned_core(
        **kwargs: Unpack[AttachResolvedOutputLayoutKwargs],
    ) -> backward_induction.PlannedCore:
        core = original_attach(**kwargs)
        if hasattr(core, "layout"):
            captured.append(core)
        return core

    monkeypatch.setattr(
        backward_induction, "_attach_resolved_output_layout", capture_planned_core
    )
    params = {"discount_factor": 0.95}
    distributed = partially_distributed_model.solve(
        log_level="debug",
        params=params,
    ).values

    assert distributed[0]["working_life"].sharding.num_devices == 4
    assert distributed[5]["retirement"].sharding.num_devices == 1
    period_four_copies = [
        transfer
        for core in captured
        for transfer in core.input_transfer_plan
        if transfer.kind is ValueTransferKind.COPY_TO_SOURCE_LAYOUT
        and transfer.source.source_period == 4
        and transfer.source.source_regime == "working_life"
        and transfer.target.period == 5
        and transfer.target.regime == "retirement"
    ]
    assert len(period_four_copies) == 1
    transfer = period_four_copies[0]
    assert transfer.target.kind is ValueArtifactKind.REGIME_VALUE
    assert transfer.target.target_regime is None
    assert transfer.source.core_key == "main"
    assert transfer.source.channel is ValueInputChannel.NEXT_REGIME_VALUE
    assert transfer.source.path == ("retirement",)
    assert jax.sharding.is_single_device_sharding(transfer.stored_sharding)
    assert isinstance(transfer.source_sharding, NamedSharding)
    assert transfer.source_sharding.spec == PartitionSpec()
    assert transfer.source_sharding.is_fully_replicated

    source_output_sharding = distributed[4]["working_life"].sharding
    assert isinstance(source_output_sharding, NamedSharding)
    assert transfer.source_sharding.mesh == source_output_sharding.mesh
    assert transfer.source_sharding.spec != source_output_sharding.spec

    single = (
        _make_partially_distributed_model(distributed=False)
        .solve(
            log_level="debug",
            params=params,
        )
        .values
    )
    # The sharded and single-device solves are independently compiled programs that
    # reduce in different orders, and the gap grows toward earlier periods: up to
    # four ULP in `working_life` at period 0 on CPU with four host devices. A
    # reduction-order effect, not a value change, within the default allowance.
    for period, regime_to_value in distributed.items():
        for regime_name, value in regime_to_value.items():
            assert_agrees_to_ulp(
                got=np.asarray(value),
                expected=np.asarray(single[period][regime_name]),
                err_msg=f"regime {regime_name!r}, period {period}",
            )


def test_execution_config_cannot_shard_an_action() -> None:
    """The model rejects an action name as a requested state device axis."""

    @categorical(ordered=False)
    class Choice:
        a: ScalarInt
        b: ScalarInt

    @categorical(ordered=False)
    class RegimeId:
        alive: ScalarInt
        dead: ScalarInt

    def utility(*, wealth: ContinuousState, choice: DiscreteAction) -> ScalarFloat:
        return wealth + choice

    def next_wealth(*, wealth: ContinuousState, choice: DiscreteAction) -> ScalarFloat:
        return wealth - choice

    def dead_utility() -> ScalarFloat:
        return jnp.asarray(0.0)

    regime = UserRegime(
        functions={"utility": utility},
        states={"wealth": LinSpacedGrid(start=1, stop=100, n_points=10)},
        state_transitions={"wealth": next_wealth},
        actions={
            "choice": DiscreteGrid(category_class=Choice),
        },
    )
    with pytest.raises(ExecutionPlanningError, match="choice"):
        Model(
            regimes={
                "alive": regime,
                "dead": UserRegime(functions={"utility": dead_utility}),
            },
            ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
            regime_id_class=RegimeId,
            execution_config=ExecutionConfig(sharded_states=("choice",)),
            initial_nodes={0: "alive"},
            edges={"alive": {"dead": 0}},
        )


@_skip_pytest_parallel
def test_v_array_has_nan_keeps_reduction_sharded_on_distributed_input() -> None:
    """`v_array_has_nan` returns a mesh-replicated scalar, not a single-device one.

    The reduction stays inside `@jax.jit` so XLA partitions it across the V-array's
    devices (per-device any → all-reduce → replicated scalar) instead of gathering
    the full V-array onto the default device first.
    """
    mesh = jax.make_mesh((4,), ("dev",))
    sharded = jax.device_put(
        jnp.zeros((8,), dtype=jnp.float32),
        NamedSharding(mesh, PartitionSpec("dev")),
    )

    result = v_array_has_nan(sharded)

    assert bool(result) is False
    assert result.sharding.num_devices == 4
    assert result.sharding.is_fully_replicated


@_skip_pytest_parallel
def test_v_array_has_inf_keeps_reduction_sharded_on_distributed_input() -> None:
    """`v_array_has_inf` returns a mesh-replicated scalar, not a single-device one."""
    mesh = jax.make_mesh((4,), ("dev",))
    sharded = jax.device_put(
        jnp.array([0.0, jnp.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        NamedSharding(mesh, PartitionSpec("dev")),
    )

    result = v_array_has_inf(sharded)

    assert bool(result) is True
    assert result.sharding.num_devices == 4
    assert result.sharding.is_fully_replicated


def _make_two_source_partially_distributed_model() -> Model:
    """Two distributed working regimes reading one single-device `retirement` value.

    `retirement` reads `wealth` only, so the model-level distributed `type1` is
    pruned from it and its value lives on one device; both sources read that
    value as a replicated input on their four-device mesh, one copy per period.
    """

    @categorical(ordered=False)
    class RegimeId:
        working_life: ScalarInt
        working_life_b: ScalarInt
        retirement: ScalarInt

    @categorical(ordered=True)
    class Type:
        lowest: ScalarInt
        low: ScalarInt
        high: ScalarInt
        highest: ScalarInt

    def working_utility(
        *, wealth: ContinuousState, consumption: ContinuousAction, type1: DiscreteState
    ) -> ScalarFloat:
        return (jnp.log(consumption) + wealth * 0.001) * type1

    def next_wealth(
        *, wealth: ContinuousState, consumption: ContinuousAction
    ) -> ScalarFloat:
        return wealth - consumption

    def to_retirement(age: ScalarInt) -> ScalarInt:
        return jnp.where(age >= 4, RegimeId.retirement, RegimeId.working_life)

    def to_retirement_b(age: ScalarInt) -> ScalarInt:
        return jnp.where(age >= 4, RegimeId.retirement, RegimeId.working_life_b)

    def retirement_utility(*, wealth: ContinuousState) -> ScalarFloat:
        return wealth * 0.5

    working = UserRegime(
        functions={"utility": working_utility},
        states={"wealth": LinSpacedGrid(start=1, stop=100, n_points=10)},
        state_transitions={"wealth": next_wealth},
        actions={"consumption": LinSpacedGrid(start=1, stop=50, n_points=10)},
    )
    return Model(
        regimes={
            "working_life": working,
            "working_life_b": working,
            "retirement": UserRegime(
                functions={"utility": retirement_utility},
                states={"wealth": LinSpacedGrid(start=1, stop=100, n_points=10)},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=5, step="Y"),
        regime_id_class=RegimeId,
        states={"type1": DiscreteGrid(category_class=Type)},
        execution_config=ExecutionConfig(sharded_states=("type1",)),
        state_transitions={"type1": fixed_transition("type1")},
        initial_nodes={0: ("working_life", "working_life_b")},
        edges=_two_source_edges(
            to_retirement=to_retirement, to_retirement_b=to_retirement_b
        ),
    )


@pytest.fixture(scope="module")
def shared_transfer_executions() -> list[tuple[int, ValueArtifactAddress]]:
    """Solve the partially distributed model once, recording each shared-transfer copy.

    Module-scoped so the two tests reading this fixture's result do not each
    pay for a separate solve of the same model. The solve loop makes the shared
    copies; a transfer that delivers the stored buffer makes none.
    """
    from _lcm.execution import value_transfer  # noqa: PLC0415

    executed: list[tuple[int, ValueArtifactAddress]] = []
    real = value_transfer.apply_value_transfer

    def count(
        *,
        value: ArgumentTree,
        transfer: value_transfer.ResolvedValueTransfer,
        on_materialized: MaterializedTransferObserver | None = None,
    ) -> jax.Array:
        if transfer.reused_by_several_consumers and not transfer.delivers_stored_buffer:
            executed.append((transfer.source.source_period, transfer.target))
        return real(value=value, transfer=transfer, on_materialized=on_materialized)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(value_transfer, "apply_value_transfer", count)
        _make_two_source_partially_distributed_model().solve(
            log_level="off", params={"discount_factor": 0.95}
        )
    return executed


@_skip_pytest_parallel
def test_a_shared_transfer_is_copied_for_at_least_one_dispatch(
    shared_transfer_executions: list[tuple[int, ValueArtifactAddress]],
) -> None:
    """The `retirement` value two sources share is copied at least once."""
    assert shared_transfer_executions


@_skip_pytest_parallel
def test_a_transfer_two_sources_share_is_copied_once_per_period(
    shared_transfer_executions: list[tuple[int, ValueArtifactAddress]],
) -> None:
    """The shared copy of `retirement`'s value is made once, not once per source."""
    assert len(shared_transfer_executions) == len(set(shared_transfer_executions))


@_skip_pytest_parallel
def test_no_commit_keeps_a_buffer_sharing_copy_into_the_next_period() -> None:
    """The replicated copy sharing a stored shard is gone at the next turnover.

    Releasing it would free a buffer its source still occupies, so only its last
    reference ends it.
    """
    lifetimes = observe_period_lifetimes(
        model=_make_two_source_partially_distributed_model(),
        params={"discount_factor": 0.95},
    )

    assert len(lifetimes.copy_periods) > 1
    assert all(alive == 0 for _, alive in lifetimes.copies_alive_at_turnover)


@_skip_pytest_parallel
@pytest.mark.parametrize("storage", ["host", "device"])
def test_no_four_device_output_outlives_an_empty_period_unless_stored_there(
    *, storage: Literal["device", "host"]
) -> None:
    """No snapshot of a period's outputs crosses an empty age on four devices."""
    lifetimes = observe_period_lifetimes(
        model=unread_pair_model(storage=storage, devices=(0, 1, 2, 3)),
        params={},
    )

    ((period, alive),) = lifetimes.outputs_alive_at_turnover[1:]
    assert period == 0
    assert set(alive) == (
        {(2, "first"), (2, "second")} if storage == "device" else set()
    )


@_skip_pytest_parallel
def test_no_distributed_diagnostic_row_outlives_its_materialization() -> None:
    """Once a period's sharded rows reach the host, none of its native rows remains."""
    lifetimes = observe_period_lifetimes(
        model=_make_two_source_partially_distributed_model(),
        params={"discount_factor": 0.95},
        log_level="warning",
    )

    assert lifetimes.rows_folded
    assert all(alive == 0 for _, alive in lifetimes.rows_alive_after_materialization)


@_skip_pytest_parallel
def test_no_four_device_block_output_outlives_the_next_block() -> None:
    """A written invariant block is gone before its unit runs the next block."""
    lifetimes = observe_period_lifetimes(
        model=shared_view_model(enable_jit=True, devices=(0, 1, 2, 3)),
        params={"discount_factor": 0.9},
    )

    assert lifetimes.blocks_alive_at_next_block
    assert all(alive == 0 for alive in lifetimes.blocks_alive_at_next_block)


def _disjoint_device_shared_transfer() -> tuple[
    BufferRegistry,
    PeriodTransferCache,
    tuple[ValueArtifactAddress, jax.sharding.Sharding],
    jax.Array,
]:
    """Drive a two-consumer shared transfer whose copy shares no source buffer.

    Drives the exact `PeriodTransferCache` / `BufferRegistry` /
    `apply_value_transfer` machinery a solve dispatches through, by hand,
    with a stored value placed on this file's fourth real CPU device and a
    required layout replicated over the other three — disjoint device sets, so
    the copy shares no buffer with its source. A solve reaches the same shape
    whenever a reader's mesh leaves out the device its target was placed on;
    this states the machinery's contract without one.
    """
    devices = jax.devices()
    stored = jax.device_put(jnp.arange(4.0), devices[3])
    required_sharding = NamedSharding(
        jax.make_mesh((3,), ("d",), devices=devices[:3]), PartitionSpec()
    )
    transfer = ResolvedValueTransfer(
        target=ValueArtifactAddress(
            kind=ValueArtifactKind.REGIME_VALUE, period=1, regime="target"
        ),
        source=ValueConsumerAddress(
            source_period=0,
            source_regime="source",
            core_key="main",
            channel=ValueInputChannel.NEXT_REGIME_VALUE,
            path=("target",),
        ),
        kind=ValueTransferKind.COPY_TO_SOURCE_LAYOUT,
        stored_sharding=stored.sharding,
        source_sharding=required_sharding,
        expected_shape=stored.shape,
        expected_dtype=stored.dtype,
        reused_by_several_consumers=True,
    )
    key = (transfer.target, transfer.source_sharding)
    registry = BufferRegistry()
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 2}))
    copy = apply_value_transfer(value=stored, transfer=transfer)
    cache = cache.with_copy(transfer=transfer, array=copy, stored=stored)
    return cache.registered_into(registry=registry), cache, key, copy


@_skip_pytest_parallel
def test_a_disjoint_device_shared_copy_is_registered_with_the_buffer_registry() -> None:
    """A genuinely new shared copy is tracked, unlike the same-mesh case."""
    registry, _cache, _key, copy = _disjoint_device_shared_transfer()

    assert registry.artifacts_sharing(array=copy)


@_skip_pytest_parallel
def test_a_disjoint_device_shared_copy_survives_its_first_consumers_commit() -> None:
    """The copy stays alive while a second declared consumer has not yet committed."""
    _registry, cache, key, copy = _disjoint_device_shared_transfer()

    cache.with_committed_consumer(
        key=key,
        pending_outputs=(),
        registry=cache.registered_into(registry=BufferRegistry()),
    )

    assert not copy.is_deleted()


@_skip_pytest_parallel
def test_a_disjoint_device_shared_copy_is_deleted_after_its_last_consumers_commit() -> (
    None
):
    """The copy is released once every declared consumer has committed."""
    _registry, cache, key, copy = _disjoint_device_shared_transfer()
    cache = cache.with_committed_consumer(
        key=key,
        pending_outputs=(),
        registry=cache.registered_into(registry=BufferRegistry()),
    ).cache

    cache.with_committed_consumer(
        key=key,
        pending_outputs=(),
        registry=cache.registered_into(registry=BufferRegistry()),
    )

    assert copy.is_deleted()


def _single_device_value_and_wider_replicated_copy() -> tuple[jax.Array, jax.Array]:
    """Return a one-device value and a replicated copy that reuses its buffer.

    `device_put` onto a wider replicated sharding keeps the source's own device
    buffer for the shard it already owns and allocates the rest, so the two
    arrays share one buffer while their whole-array identities differ.
    """
    stored = jax.device_put(jnp.arange(8.0), jax.devices()[0])
    wider = jax.device_put(
        stored, NamedSharding(jax.make_mesh((4,), ("device",)), PartitionSpec())
    )
    return stored, wider


@_skip_pytest_parallel
def test_a_wider_replicated_copy_shares_a_buffer_with_its_source() -> None:
    """A replicated copy still occupies the device buffer its source occupies."""
    stored, wider = _single_device_value_and_wider_replicated_copy()

    assert shares_a_buffer(first=wider, second=stored)


@_skip_pytest_parallel
def test_a_wider_replicated_copy_of_a_declared_array_is_not_produced() -> None:
    """Declaring an array also covers a wider copy that reused one of its shards."""
    stored, wider = _single_device_value_and_wider_replicated_copy()
    registry = BufferRegistry()
    registry = registry.with_not_produced(tree=stored)

    assert registry.is_not_produced(array=wider)


@_skip_pytest_parallel
def test_a_wider_replicated_output_of_a_declared_input_is_not_produced() -> None:
    """An output reusing one shard of an input is not a buffer a dispatch produced."""
    stored, wider = _single_device_value_and_wider_replicated_copy()
    registry = BufferRegistry()
    registry = registry.with_passed_through(inputs=stored, outputs=wider)

    assert registry.is_not_produced(array=wider)


@_skip_pytest_parallel
def test_two_keys_on_one_shared_shard_are_partners() -> None:
    """A key on any shard of a buffer is a partner of every key on that shard."""
    stored, wider = _single_device_value_and_wider_replicated_copy()
    registry = BufferRegistry()
    registry = registry.with_registered(array=stored, artifact="stored")
    registry = registry.with_registered(array=wider, artifact="wider")

    assert registry.artifacts_sharing(array=stored) == frozenset({"stored", "wider"})


@_skip_pytest_parallel
@pytest.mark.parametrize(
    "order",
    [("stored", "wider"), ("wider", "stored")],
    ids=["narrow first", "wide first"],
)
def test_a_release_frees_every_shard_of_two_sharing_keys_exactly_once(
    *, order: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The freed shards are the union of the eligible buffers', each freed once.

    `release_closed_artifacts` forgets a buffer immediately before deleting it,
    so the shards recorded there are exactly the ones the release hands back to
    the runtime, in the order it frees them.
    """
    stored, wider = _single_device_value_and_wider_replicated_copy()
    expected = sorted(shard_identities(array=stored) | shard_identities(array=wider))
    freed: list[tuple[int, int]] = []
    without_buffer = BufferRegistry.without_buffer

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def recording_without_buffer(
        self: BufferRegistry, *, array: jax.Array
    ) -> BufferRegistry:
        freed.extend(sorted(shard_identities(array=array)))
        return without_buffer(self, array=array)

    monkeypatch.setattr(BufferRegistry, "without_buffer", recording_without_buffer)
    registry = BufferRegistry()
    registry = registry.with_registered(array=stored, artifact="stored")
    registry = registry.with_registered(array=wider, artifact="wider")
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"d": ("stored", "wider")})
    )
    ledger, _ = ledger.with_committed(dispatch="d")

    release_closed_artifacts(
        ledger=ledger,
        registry=registry,
        artifacts=order,
        arrays_by_artifact=frozendict({"stored": stored, "wider": wider}),
        pending_outputs=(),
        closing_dispatch="d",
        logger=logging.getLogger("lcm.tests.distributed"),
    )

    assert freed == expected


@_skip_pytest_parallel
def test_a_shard_two_eligible_keys_share_is_released_once() -> None:
    """Two keys on one shard name one release, not one release each."""
    stored, wider = _single_device_value_and_wider_replicated_copy()
    registry = BufferRegistry()
    registry = registry.with_registered(array=stored, artifact="stored")
    registry = registry.with_registered(array=wider, artifact="wider")
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"d": ("stored", "wider")})
    )
    ledger, _ = ledger.with_committed(dispatch="d")

    records = release_closed_artifacts(
        ledger=ledger,
        registry=registry,
        artifacts=("stored", "wider"),
        arrays_by_artifact=frozendict({"stored": stored, "wider": wider}),
        pending_outputs=(),
        closing_dispatch="d",
        logger=logging.getLogger("lcm.tests.distributed"),
    ).records

    assert tuple(record.artifact for record in records) == ("stored", "wider")


@categorical(ordered=False)
class _FlipRegimeId:
    alive: ScalarInt
    done: ScalarInt


@categorical(ordered=True)
class _FourCodes:
    lowest: ScalarInt
    low: ScalarInt
    high: ScalarInt
    highest: ScalarInt


def _code_flow(*, z: DiscreteState) -> ScalarFloat:
    return jnp.asarray(z, dtype=float)


def _flip_code(*, z: DiscreteState) -> ScalarInt:
    return 3 - z


def _code_model(*, flipped: bool, budget: int | None = None) -> Model:
    """One sharded discrete axis `z`, one code per device; `flipped` reverses it."""
    return Model(
        regimes={
            "alive": UserRegime(functions={"utility": _code_flow}),
            "done": UserRegime(functions={"utility": _code_flow}),
        },
        states={"z": DiscreteGrid(category_class=_FourCodes)},
        state_transitions={"z": _flip_code if flipped else fixed_transition("z")},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_FlipRegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"alive": 0, "done": 1}},
        execution_config=ExecutionConfig(
            sharded_states=("z",), device_memory_bytes=budget
        ),
    )


def _code_and_wealth_utility(
    *, z: DiscreteState, wealth: ContinuousState
) -> ScalarFloat:
    return z + wealth


# Per precision (keyed by x64), a budget between the smallest one that admitted
# `_code_and_wealth_model` with flipped codes while its read was planned as local
# (2036 B fp32, 3652 B fp64) and the smallest one that admits it with the gather
# charged (2548 B, 5012 B), found by bisection. The fixed model needs 1524 B, 2780 B.
_GATHER_REFUSAL_BUDGET = frozendict({False: 2304, True: 4096})


def _code_and_wealth_model(*, flipped: bool, budget: int) -> Model:
    """`_code_model` with an unsharded wealth line, so the gather is not negligible."""
    return Model(
        regimes={
            "alive": UserRegime(functions={"utility": _code_and_wealth_utility}),
            "done": UserRegime(functions={"utility": _code_and_wealth_utility}),
        },
        states={
            "z": DiscreteGrid(category_class=_FourCodes),
            "wealth": LinSpacedGrid(start=0, stop=1, n_points=32),
        },
        state_transitions={
            "z": _flip_code if flipped else fixed_transition("z"),
            "wealth": fixed_transition("wealth"),
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_FlipRegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"alive": 0, "done": 1}},
        execution_config=ExecutionConfig(
            sharded_states=("z",),
            device_memory_bytes=budget,
            # `_GATHER_REFUSAL_BUDGET` was measured with this arithmetic.
            arithmetic="exact",
        ),
    )


def _self_read_plan(
    *,
    model: Model,
    core: tuple[RegimeName, int, str],
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[backward_induction._ProgramExecutionMetadata, SolutionResult]:
    """Solve `model`; return the selected metadata of `core` and the solution."""
    seen: list[backward_induction._ProgramExecutionMetadata] = []
    real = backward_induction._execution_metadata

    def observe(
        *,
        programs: frozendict[
            backward_induction._CoreTriple, backward_induction.ResolvedCoreProgram
        ],
    ) -> frozendict[
        backward_induction._CoreTriple, backward_induction._ProgramExecutionMetadata
    ]:
        result = real(programs=programs)
        if core in result:
            seen.append(result[core])
        return result

    monkeypatch.setattr(backward_induction, "_execution_metadata", observe)
    solution = model.solve(params={"discount_factor": 0.5}, log_level="off")
    assert seen
    return seen[-1], solution


def _reads_of_next_self(
    *,
    metadata: backward_induction._ProgramExecutionMetadata,
    core: tuple[RegimeName, int, str],
) -> tuple[ResolvedValueTransfer, ...]:
    regime, period, _ = core
    return tuple(
        transfer
        for transfer in metadata.input_transfer_plan
        if transfer.target.regime == regime and transfer.target.period == period + 1
    )


@_skip_pytest_parallel
@pytest.mark.parametrize("flipped", [False, True], ids=["fixed", "flipped"])
def test_a_tiled_read_across_a_flipped_discrete_shard_is_a_planned_gather(
    *, flipped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`type2` flips between periods: its read gathers that axis only.

    With the fixed law the read stays local (the control). Values are the
    exact rational solution either way.
    """
    core = ("working_life", 3, "main")
    metadata, solution = _self_read_plan(
        model=_make_correct_distributed_model(
            move_type2=flipped, exact_layout=True, cell_width=1
        ),
        core=core,
        monkeypatch=monkeypatch,
    )
    reads = _reads_of_next_self(metadata=metadata, core=core)
    assert metadata.disposition is CoreExecutionDisposition.PLANNED
    assert reads
    if flipped:
        # Gathering one axis of the two-axis mesh is a reshard, not a replica.
        assert {read.kind for read in reads} == {ValueTransferKind.RESHARD}
        assert all(read.cost.per_device_bytes > 0 for read in reads)
        assert all(
            read.source_sharding
            == NamedSharding(
                read.source_sharding.mesh, PartitionSpec("type1", None, None)
            )
            for read in reads
            if isinstance(read.source_sharding, NamedSharding)
        )
        assert all(isinstance(read.source_sharding, NamedSharding) for read in reads)
    else:
        assert {read.kind for read in reads} == {ValueTransferKind.ALIGNED_LOCAL}
        assert all(read.cost.temporary_bytes == 0 for read in reads)
    _assert_exact_layout_values(
        values=solution.values,
        retirement_reads_type2=True,
        n_types=2,
        move_type2=flipped,
    )


@_skip_pytest_parallel
@pytest.mark.parametrize("flipped", [False, True], ids=["fixed", "flipped"])
def test_a_dense_read_across_a_flipped_discrete_shard_is_planned_as_a_gather(
    *, flipped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dense core whose read crosses `z` shards is promoted to planned.

    Value at code z: flow z plus half the next value at 3 - z, exact in binary.
    """
    core = ("alive", 0, "main")
    metadata, solution = _self_read_plan(
        model=_code_model(flipped=flipped), core=core, monkeypatch=monkeypatch
    )
    reads = _reads_of_next_self(metadata=metadata, core=core)
    z = np.arange(4.0)
    if flipped:
        assert metadata.disposition is CoreExecutionDisposition.PLANNED
        assert {read.kind for read in reads} == {ValueTransferKind.ALL_GATHER}
        assert all(read.cost.per_device_bytes > 0 for read in reads)
        expected = 1.5 + 0.75 * z
    else:
        assert metadata.disposition is CoreExecutionDisposition.DENSE
        assert reads == ()
        expected = 1.75 * z
    np.testing.assert_array_equal(
        np.asarray(solution.values[0]["alive"]).ravel(), expected
    )


@_skip_pytest_parallel
def test_a_budget_without_room_for_the_flipped_gather_is_refused() -> None:
    """The fixed model fits; the flipped one, with its gather charged, is refused."""
    budget = _GATHER_REFUSAL_BUDGET[jax.config.x64_enabled]
    _code_and_wealth_model(flipped=False, budget=budget).solve(
        params={"discount_factor": 0.5}, log_level="off"
    )
    with pytest.raises(ExecutionPlanningError, match="transfer operators reserve"):
        _code_and_wealth_model(flipped=True, budget=budget).solve(
            params={"discount_factor": 0.5}, log_level="off"
        )


def _planned_transfers(
    *, monkeypatch: pytest.MonkeyPatch
) -> list[ResolvedValueTransfer]:
    """Record every read transfer the solve plans, in planning order."""
    planned: list[ResolvedValueTransfer] = []
    real = backward_induction._prepare_abstract_program

    def observe(
        *,
        program: MaterializedCoreProgram,
        source_value_template: ValueTemplate,
        source: backward_induction._CoreTriple,
        require_full_next_value: bool = False,
        moving_axes: frozendict[RegimeName, frozenset[StateName]] = frozendict({}),
        value_axis_names: frozendict[RegimeName, tuple[StateName, ...]] = frozendict(
            {}
        ),
    ) -> tuple[MaterializedCoreProgram, tuple[ResolvedValueTransfer, ...]]:
        result = real(
            program=program,
            source_value_template=source_value_template,
            source=source,
            require_full_next_value=require_full_next_value,
            moving_axes=moving_axes,
            value_axis_names=value_axis_names,
        )
        planned.extend(result[1])
        return result

    monkeypatch.setattr(backward_induction, "_prepare_abstract_program", observe)
    return planned


def _assert_values_match(
    *, got: SolutionResult, expected: SolutionResult, regimes: tuple[RegimeName, ...]
) -> None:
    """Compare the named regimes' values with a one-device solve of the model."""
    for period, by_regime in expected.values.items():
        for name in regimes:
            if name in by_regime:
                np.testing.assert_array_almost_equal(
                    np.asarray(got.values[period][name]),
                    np.asarray(by_regime[name]),
                    decimal=test_config.DECIMAL_PRECISION,
                )


@_skip_pytest_parallel
@pytest.mark.parametrize("level_into_mate", ["fixed", "reversed"])
def test_a_gated_continuation_across_a_reversed_shard_is_a_planned_gather(
    *,
    level_into_mate: Literal["fixed", "reversed"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`pair` reads the fold of its gated edge into `mate` through `level`'s law.

    The fold belongs to `pair`, but the coordinates come from the law into
    `mate`: reversed, the read crosses `level` shards and is gathered; kept, it
    stays local (the control).
    """
    # Its module builds grids at import, which would initialise JAX before the pin.
    from tests.test_sharded_state_across_gated_edge import (  # noqa: PLC0415
        _PARAMS,
        build_model,
    )

    planned = _planned_transfers(monkeypatch=monkeypatch)
    solution = build_model(
        devices=(0, 1, 2, 3), sharded=("level",), level_into_mate=level_into_mate
    ).solve(params=_PARAMS, log_level="off")
    monkeypatch.undo()
    reads = [
        transfer
        for transfer in planned
        if transfer.target.kind is ValueArtifactKind.GATED_CONTINUATION
    ]
    assert reads
    if level_into_mate == "reversed":
        assert {read.kind for read in reads} == {ValueTransferKind.ALL_GATHER}
        assert all(read.cost.per_device_bytes > 0 for read in reads)
    else:
        assert {read.kind for read in reads} == {ValueTransferKind.ALIGNED_LOCAL}
    reference = build_model(
        devices=(0,), sharded=(), level_into_mate=level_into_mate
    ).solve(params=_PARAMS, log_level="off")
    _assert_values_match(got=solution, expected=reference, regimes=("pair", "mate"))


@_skip_pytest_parallel
@pytest.mark.parametrize("solo_level", ["absent", "identity", "reversed"])
def test_an_edge_reference_on_the_reading_mesh_is_a_planned_gather(
    *,
    solo_level: Literal["absent", "identity", "reversed"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fallback reads `solo` at coordinates its projection computes.

    A projection is a user function, so no law proves the read local: a
    reference value on the reading mesh is gathered along `level`, whether the
    projection keeps or reverses it. A `solo` without `level` lies on another
    mesh and is copied whole, as before (the control).
    """
    # Its module builds grids at import, which would initialise JAX before the pin.
    from tests.test_sharded_state_across_gated_edge import (  # noqa: PLC0415
        _PARAMS,
        build_model,
    )

    planned = _planned_transfers(monkeypatch=monkeypatch)
    solution = build_model(
        devices=(0, 1, 2, 3), sharded=("level",), solo_level=solo_level
    ).solve(params=_PARAMS, log_level="off")
    monkeypatch.undo()
    reads = [
        transfer
        for transfer in planned
        if transfer.source.channel is ValueInputChannel.EDGE_REFERENCE_VALUE
    ]
    assert reads
    assert all(read.cost.per_device_bytes > 0 for read in reads)
    if solo_level == "absent":
        assert {read.kind for read in reads} == {
            ValueTransferKind.COPY_TO_SOURCE_LAYOUT
        }
    else:
        assert {read.kind for read in reads} == {ValueTransferKind.ALL_GATHER}
    reference = build_model(devices=(0,), sharded=(), solo_level=solo_level).solve(
        params=_PARAMS, log_level="off"
    )
    _assert_values_match(got=solution, expected=reference, regimes=("pair", "mate"))


@_skip_pytest_parallel
@pytest.mark.parametrize("kind_law", ["fixed", "reversed"])
def test_a_continuation_read_across_a_reversed_shard_is_a_planned_gather(
    *, kind_law: Literal["fixed", "reversed"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """NB-EGM reads the next continuation of `alive` through `kind`'s law."""
    # Its module builds grids at import, which would initialise JAX before the pin.
    from tests.test_models import nbegm_ride_along_toy  # noqa: PLC0415

    def model(*, distributed: bool) -> Model:
        return nbegm_ride_along_toy.build_model(
            variant="nbegm",
            n_periods=3,
            n_liquid=12,
            n_savings=12,
            distributed_kind=distributed,
            kind_law=kind_law,
            execution_config=ExecutionConfig(devices=(0, 1) if distributed else (0,)),
        )

    params = nbegm_ride_along_toy.build_params()
    planned = _planned_transfers(monkeypatch=monkeypatch)
    solution = model(distributed=True).solve(params=params, log_level="off")
    monkeypatch.undo()
    reads = [
        transfer
        for transfer in planned
        if transfer.source.channel is ValueInputChannel.CONTINUATION_LEAF
        and transfer.target.regime == "alive"
    ]
    # Only a leaf laid out along `kind` can cross its shards.
    along_kind = [
        read
        for read in reads
        if isinstance(read.stored_sharding, NamedSharding)
        and "kind" in read.stored_sharding.spec
    ]
    assert along_kind
    if kind_law == "reversed":
        assert {read.kind for read in along_kind} == {ValueTransferKind.ALL_GATHER}
        assert all(read.cost.per_device_bytes > 0 for read in along_kind)
    else:
        assert {read.kind for read in reads} == {ValueTransferKind.ALIGNED_LOCAL}
    reference = model(distributed=False).solve(params=params, log_level="off")
    _assert_values_match(got=solution, expected=reference, regimes=("alive",))


@_skip_pytest_parallel
def test_a_replay_without_a_recorded_layout_reads_everything_on_one_device(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A logical replay lowers on the default device, so no read crosses a shard.

    Its captured arrays all land on the one device unpickling chooses, so a
    reversed sharded state of the solve has no shard left to cross; the replay
    reproduces the solve's value.
    """

    monkeypatch.setenv("LCM_CAPTURE_PERIOD", "alive@0")
    monkeypatch.setenv("LCM_CAPTURE_DIR", str(tmp_path))
    solution = _code_model(flipped=True).solve(
        params={"discount_factor": 0.5}, log_level="off"
    )
    planned: list[ResolvedValueTransfer] = []
    real = period_replay._resolve_value_input_transfer_plan

    def observe(
        *,
        program: MaterializedCoreProgram,
        source_value_template: ValueTemplate,
        source: backward_induction._CoreTriple,
        require_full_next_value: bool = False,
        moving_axes: frozendict[RegimeName, frozenset[StateName]] = frozendict({}),
        value_axis_names: frozendict[RegimeName, tuple[StateName, ...]] = frozendict(
            {}
        ),
    ) -> tuple[ResolvedValueTransfer, ...]:
        result = real(
            program=program,
            source_value_template=source_value_template,
            source=source,
            require_full_next_value=require_full_next_value,
            moving_axes=moving_axes,
            value_axis_names=value_axis_names,
        )
        planned.extend(result)
        return result

    monkeypatch.setattr(period_replay, "_resolve_value_input_transfer_plan", observe)
    replay = period_replay.replay_period(directory=tmp_path / "alive@0")
    assert planned
    assert all(len(read.source_sharding.device_set) == 1 for read in planned)
    np.testing.assert_array_equal(
        np.asarray(replay.output.value).ravel(),
        np.asarray(solution.values[0]["alive"]).ravel(),
    )
