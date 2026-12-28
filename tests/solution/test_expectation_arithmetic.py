"""The two ways to compute an expectation, `ExecutionConfig.arithmetic`.

Both agree to rounding on ordinary models and treat impossible, infinite and NaN
outcomes alike. Only `"exact"` handles values near the limits of the dtype.
"""

import itertools
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

from _lcm.zero_safe import Arithmetic, exactly_rounded_sum, joint_weight
from lcm import (
    AgeGrid,
    CertaintyEquivalent,
    DiscreteGrid,
    ExecutionConfig,
    LinearExpectation,
    Model,
    PowerMean,
    QuasiArithmeticMean,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import InvalidValueFunctionError
from lcm.persistence import load_solution, save_solution
from lcm.solver_api import SolutionResult
from lcm.typing import (
    BoolND,
    DiscreteAction,
    DiscreteState,
    FloatND,
    IntND,
    ScalarInt,
    UserParams,
)
from tests.conftest import X64_ENABLED
from tests.solution.test_factored_grid_search import (
    CASES,
    _assert_agree,
    _assert_simulations_agree,
    _factored_regimes,
    _initial_conditions,
    _simulate,
    _values,
)

BOTH: tuple[Arithmetic, ...] = ("fast", "exact")

# A probability whose square lies below the smallest number of the dtype.
_RARE = 1e-200 if X64_ENABLED else 1e-30
_MAX = float(np.finfo(np.float64 if X64_ENABLED else np.float32).max)
# Digits of the dtype's significand.
_PRECISION = 53 if X64_ENABLED else 24

_PARAMS: UserParams = {"source": {"koopmans_aggregator": {"discount_factor": 1.0}}}


@categorical(ordered=False)
class Choice:
    safe: ScalarInt
    risky: ScalarInt


@categorical(ordered=False)
class Coin:
    heads: ScalarInt
    tails: ScalarInt


@categorical(ordered=False)
class RegimeId:
    source: ScalarInt
    target: ScalarInt


@categorical(ordered=False)
class FiveTargetsId:
    source: ScalarInt
    first: ScalarInt
    second: ScalarInt
    third: ScalarInt
    fourth: ScalarInt
    fifth: ScalarInt


_FIVE = ("first", "second", "third", "fourth", "fifth")


@categorical(ordered=False)
class TwoTargetsId:
    source: ScalarInt
    small: ScalarInt
    large: ScalarInt


def _table(values: tuple[float, ...]) -> FloatND:
    return jnp.asarray(values, dtype=jnp.zeros(()).dtype)


def _two_coins_model(
    *,
    payoffs: tuple[tuple[float, float], tuple[float, float]],
    tails_probability: float,
    arithmetic: Arithmetic,
    excess_mass: float = 0.0,
    certainty_equivalent: CertaintyEquivalent | None = None,
) -> Model:
    """One decision before a payoff that depends on two independent coins.

    The safe action gives heads twice. The risky action gives tails with
    `tails_probability` for each coin, and `excess_mass` is added to its probability
    of heads. Current utility is zero.
    """

    def coin_probabilities(choice: DiscreteAction) -> FloatND:
        return jnp.where(
            choice == 1,
            _table((1.0 - tails_probability + excess_mass, tails_probability)),
            _table((1.0, 0.0)),
        )

    def payoff(*, first: DiscreteState, second: DiscreteState) -> FloatND:
        return jnp.stack([_table(row) for row in payoffs])[first, second]

    def no_utility(choice: DiscreteAction) -> FloatND:
        return 0.0 * choice

    coin = StochasticTransition(func=coin_probabilities)
    return Model(
        regimes={
            "source": Regime(
                actions={"choice": DiscreteGrid(category_class=Choice)},
                state_transitions={
                    "first": {"target": coin},
                    "second": {"target": coin},
                },
                functions={"utility": no_utility},
                certainty_equivalent=certainty_equivalent,
            ),
            "target": Regime(
                states={
                    "first": DiscreteGrid(category_class=Coin),
                    "second": DiscreteGrid(category_class=Coin),
                },
                functions={"utility": payoff},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "source"},
        edges={"source": {"target": 0}},
        execution_config=ExecutionConfig(arithmetic=arithmetic),
    )


def _values_by_choice(
    *,
    values: tuple[float, float, float, float],
    tails_probability: float,
    arithmetic: Arithmetic,
    certainty_equivalent: CertaintyEquivalent | None = None,
) -> float:
    """Solve the two-coin model and return the value of its only decision."""
    a, b, c, d = values
    solution = _two_coins_model(
        payoffs=((a, b), (c, d)),
        tails_probability=tails_probability,
        arithmetic=arithmetic,
        certainty_equivalent=certainty_equivalent,
    ).solve(params=_PARAMS, log_level="off", runtime_checks=False)
    return float(np.asarray(solution.values[0]["source"]).squeeze())


def _simulated_choice(*, model: Model, solution: SolutionResult | None) -> str:
    simulated = model.simulate(
        params=_PARAMS,
        initial_conditions={
            "age": jnp.zeros(1),
            "regime_id": jnp.zeros(1, dtype=jnp.int32),
        },
        solution=solution,
        log_level="off",
        seed=0,
    ).to_dataframe()
    return str(simulated.query("age == 0")["choice"].iloc[0])


def test_the_default_is_the_fast_arithmetic() -> None:
    """Exact arithmetic has to be asked for."""
    assert ExecutionConfig().arithmetic == "fast"


def test_an_unknown_arithmetic_is_refused() -> None:
    """Only the two documented names are accepted."""
    with pytest.raises(ValueError, match="arithmetic"):
        ExecutionConfig(arithmetic="quick")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "case",
    [
        "couple_pareto_weights",
        "current_shocks_two",
        "divorce_weight_stay",
        "epstein_zin_power_mean",
        "joint_transition_callable",
        "normal_mixture_ar1",
        "stochastic",
        "two_targets",
    ],
)
def test_both_arithmetics_agree_on_ordinary_models(case: str) -> None:
    """Solved values agree to rounding, and simulated agents choose the same."""
    results = []
    for arithmetic in BOTH:
        with _factored_regimes(
            execution_config=ExecutionConfig(arithmetic=arithmetic), only=frozenset()
        ):
            model, params = CASES[case]()
        assert model._execution.arithmetic == arithmetic
        results.append(
            (
                _values(model=model, params=params),
                _simulate(
                    model=model,
                    params=params,
                    initial_conditions=_initial_conditions(model),
                ),
            )
        )
    (fast_values, fast_panel), (exact_values, exact_panel) = results

    _assert_agree(got=fast_values, expected=exact_values)
    _assert_simulations_agree(got=fast_panel, expected=exact_panel)


@pytest.mark.parametrize("arithmetic", BOTH)
def test_an_infeasible_outcome_of_tiny_probability_rules_the_action_out(
    arithmetic: Arithmetic,
) -> None:
    """The product of two tiny probabilities is not a probability of zero.

    Two tails end in an infeasible state, so the risky action is worth `-inf`
    although every other outcome of it pays more than the safe action.
    """
    model = _two_coins_model(
        payoffs=((1.0, 2.0), (2.0, -np.inf)),
        tails_probability=_RARE,
        arithmetic=arithmetic,
    )

    solution = model.solve(params=_PARAMS, log_level="off")

    assert float(np.asarray(solution.values[0]["source"]).squeeze()) == 1.0
    assert _simulated_choice(model=model, solution=solution) == "safe"


@pytest.mark.parametrize("arithmetic", BOTH)
@pytest.mark.parametrize("certainty_equivalent", [None, PowerMean()])
def test_an_impossible_outcome_is_ignored_whatever_its_value(
    *, arithmetic: Arithmetic, certainty_equivalent: CertaintyEquivalent | None
) -> None:
    """`-inf`, `+inf` and NaN at probability zero leave the expectation alone."""
    params: UserParams = (
        _PARAMS
        if certainty_equivalent is None
        else {
            "source": {
                "koopmans_aggregator": {"discount_factor": 1.0},
                "certainty_equivalent": {"risk_aversion": 2.0},
            }
        }
    )
    solution = _two_coins_model(
        payoffs=((3.0, -np.inf), (np.inf, np.nan)),
        tails_probability=0.0,
        arithmetic=arithmetic,
        certainty_equivalent=certainty_equivalent,
    ).solve(params=params, log_level="off", runtime_checks=False)

    np.testing.assert_allclose(
        np.asarray(solution.values[0]["source"]).squeeze(), 3.0, rtol=1e-6
    )


@pytest.mark.parametrize("arithmetic", BOTH)
@pytest.mark.parametrize("probability", [_RARE, 0.5])
@pytest.mark.parametrize(
    ("special", "expected"), [(np.inf, np.inf), (np.nan, np.nan)], ids=["inf", "nan"]
)
def test_a_possible_infinity_or_nan_reaches_the_value(
    *, arithmetic: Arithmetic, probability: float, special: float, expected: float
) -> None:
    """Any positive probability keeps `+inf` and NaN."""
    got = _values_by_choice(
        values=(1.0, 1.0, 1.0, special),
        tails_probability=probability,
        arithmetic=arithmetic,
    )

    np.testing.assert_equal(got, expected)


@pytest.mark.parametrize("arithmetic", BOTH)
def test_infinities_of_both_signs_have_no_mean(arithmetic: Arithmetic) -> None:
    """`+inf` beside `-inf` is NaN."""
    got = _values_by_choice(
        values=(1.0, np.inf, 1.0, -np.inf),
        tails_probability=0.5,
        arithmetic=arithmetic,
    )

    assert np.isnan(got)


def _overflowing_model(arithmetic: Arithmetic) -> Model:
    """Every outcome is worth the largest number, and the mass is just above one.

    Probabilities may miss one by rounding. The sum of the weighted payoffs then
    leaves the dtype before it is divided by the mass; the mean itself does not.
    """
    return _two_coins_model(
        payoffs=((_MAX, _MAX), (_MAX, _MAX)),
        tails_probability=0.5,
        excess_mass=2.0 ** (3 - _PRECISION),
        arithmetic=arithmetic,
    )


def test_an_overflow_in_the_fast_solve_names_the_exact_option() -> None:
    """A mean of finite values that leaves the dtype is an error, not `inf`."""
    with pytest.raises(InvalidValueFunctionError, match='arithmetic="exact"'):
        _overflowing_model("fast").solve(params=_PARAMS, log_level="off")


def test_an_overflow_in_the_fast_simulation_names_the_exact_option(
    tmp_path: Path,
) -> None:
    """Simulation computes the same expectation and refuses the same way.

    The solution comes from the exact model through a file, which either arithmetic
    can load.
    """
    exact = _overflowing_model("exact")
    path = save_solution(
        solution=exact.solve(params=_PARAMS, log_level="off"),
        path=tmp_path / "exact.lcm",
    )

    assert _simulated_choice(model=exact, solution=load_solution(path=path)) == "safe"
    with pytest.raises(InvalidValueFunctionError, match='arithmetic="exact"'):
        _simulated_choice(
            model=_overflowing_model("fast"),
            solution=load_solution(path=path),
        )


def test_the_exact_arithmetic_does_not_overflow() -> None:
    """The mean of equal values is that value, up to the largest number."""
    solution = _overflowing_model("exact").solve(params=_PARAMS, log_level="off")

    np.testing.assert_allclose(
        np.asarray(solution.values[0]["source"]).squeeze() / _MAX, 1.0, rtol=1e-6
    )


def _identity(value: FloatND) -> FloatND:
    return value


def _bounded_inverse(value: FloatND) -> FloatND:
    """Map every number, infinities included, to a finite one."""
    return jnp.arctan(value)


def test_an_overflow_of_transformed_values_is_not_hidden_by_the_inverse() -> None:
    """The mean of the transformed values is NaN before `inverse` sees it."""
    mean = QuasiArithmeticMean(transform=_identity, inverse=_bounded_inverse)

    got = mean.aggregate(
        values=_table((_MAX, _MAX)),
        weights=_table((0.5 + 2.0 ** (3 - _PRECISION), 0.5)),
        params=frozendict(),
    )

    assert bool(jnp.isnan(got))


def _probability_of(
    *, target: int, safe: tuple[float, ...], risky: tuple[float, ...]
) -> Callable[..., FloatND]:
    def probability(choice: DiscreteAction) -> FloatND:
        return jnp.where(choice == 1, _table(risky)[target], _table(safe)[target])

    return probability


def _constant_payoff(payoff: float) -> Callable[[], FloatND]:
    def utility() -> FloatND:
        return _table((payoff,))[0]

    return utility


def _five_targets_model(
    *,
    payoffs: tuple[float, ...],
    safe: tuple[float, ...],
    risky: tuple[float, ...],
    current_utility: tuple[float, float],
    arithmetic: Arithmetic,
    enable_jit: bool = True,
    koopmans_aggregator: Callable[..., FloatND] | None = None,
) -> Model:
    """One decision that sets the probabilities of five terminal regimes."""

    def utility(choice: DiscreteAction) -> FloatND:
        return _table(current_utility)[choice]

    source = Regime(
        actions={"choice": DiscreteGrid(category_class=Choice)},
        functions={"utility": utility},
    )
    if koopmans_aggregator is not None:
        source = source.replace(koopmans_aggregator=koopmans_aggregator)
    return Model(
        regimes={
            "source": source,
            **{
                name: Regime(functions={"utility": _constant_payoff(payoff)})
                for name, payoff in zip(_FIVE, payoffs, strict=True)
            },
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=FiveTargetsId,
        initial_nodes={0: "source"},
        edges={
            "source": Transition(
                targets=dict.fromkeys(_FIVE, 0),
                law={
                    name: StochasticTransition(
                        func=_probability_of(target=i, safe=safe, risky=risky)
                    )
                    for i, name in enumerate(_FIVE)
                },
            )
        },
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(arithmetic=arithmetic),
    )


_EIGHTHS = (0.125, 0.125, 0.125, 0.125, 0.5)
_BIG = 2.0**55 if X64_ENABLED else 2.0**26
_CANCELLING_PAYOFFS = (-8 * _BIG**2, 8 * _BIG**2, -8 * _BIG, 8 * _BIG, 2.0)


@pytest.mark.parametrize("enable_jit", [True, False], ids=["jit", "eager"])
def test_exact_keeps_a_gain_between_regimes_whose_payoffs_cancel(
    *, enable_jit: bool
) -> None:
    """The risky mixture is worth exactly one, twice the safe action's value.

    Its contributions are `(-A, A, -B, B, 1)` with `A = B**2`, so the deciding one
    lies far below the last digit of the others.
    """
    model = _five_targets_model(
        payoffs=_CANCELLING_PAYOFFS,
        safe=(0.0, 0.0, 0.0, 0.0, 1.0),
        risky=_EIGHTHS,
        current_utility=(-1.5, 0.0),
        arithmetic="exact",
        enable_jit=enable_jit,
    )

    solution = model.solve(params=_PARAMS, log_level="off")

    assert float(np.asarray(solution.values[0]["source"]).squeeze()) == 1.0
    assert _simulated_choice(model=model, solution=solution) == "risky"


def test_the_exact_sum_does_not_depend_on_the_order_of_the_regimes() -> None:
    """All 120 orders of the five contributions sum to one."""
    contributions = np.asarray(_CANCELLING_PAYOFFS) * np.asarray(_EIGHTHS)
    orders = np.asarray(list(itertools.permutations(contributions)))

    got = jax.jit(_sum_columns)(jnp.asarray(orders, dtype=jnp.zeros(()).dtype))

    np.testing.assert_array_equal(np.asarray(got), 1.0)


def _sum_columns(rows: FloatND) -> FloatND:
    return exactly_rounded_sum(terms=tuple(rows[:, i] for i in range(rows.shape[1])))


def _exact_rounding(row: npt.NDArray[np.floating]) -> np.floating:
    """Return the float nearest to the exact sum, by rational arithmetic."""
    total = sum((Fraction(float(x)) for x in row), start=Fraction(0))
    if X64_ENABLED:
        return np.float64(total.numerator / total.denominator)
    # Round once to 24 digits; a detour through a double could round twice.
    if total == 0:
        return np.float32(0.0)
    exponent = 0
    scaled = abs(total)
    while scaled >= 2**_PRECISION:
        scaled, exponent = scaled / 2, exponent + 1
    while scaled < 2 ** (_PRECISION - 1):
        scaled, exponent = scaled * 2, exponent - 1
    magnitude = np.float32(np.ldexp(float(round(scaled)), exponent))
    return magnitude if total > 0 else np.float32(-magnitude)


@pytest.mark.parametrize("n_terms", [3, 5, 8])
def test_the_exact_sum_is_rounded_once(n_terms: int) -> None:
    """The sum equals rational arithmetic rounded once, cancellation included."""
    dtype = np.float64 if X64_ENABLED else np.float32
    rng = np.random.default_rng(701 + n_terms)
    spread = rng.integers(-30, 30, size=(400, n_terms))
    rows = (rng.standard_normal((400, n_terms)) * 2.0**spread).astype(dtype)
    # Half of the rows nearly cancel, and small integers produce exact ties.
    rows[::2, 0] = -rows[::2, 1]
    ties = rng.integers(-3, 4, size=(400, n_terms)) * 2.0 ** (
        _PRECISION * rng.integers(-1, 2, size=(400, n_terms))
    )
    rows = np.concatenate([rows, ties.astype(dtype)])

    got = jax.jit(_sum_columns)(jnp.asarray(rows))

    np.testing.assert_array_equal(
        np.asarray(got), np.asarray([_exact_rounding(row) for row in rows])
    )


def _bonus_above_one(*, utility: FloatND, CE: FloatND) -> FloatND:
    """Current utility plus one if the continuation exceeds one."""
    return utility + jnp.where(CE > 1.0, 1.0, 0.0)


def test_exact_decides_a_threshold_just_above_the_midpoint_of_two_floats() -> None:
    """The risky continuation is `1 + u + h`, which rounds to the float above one.

    A sum that loses `h` rounds the tie down to one, and the bonus is not paid.
    """
    u = 2.0**-_PRECISION
    h = u * u / 16
    model = _five_targets_model(
        payoffs=(8 * h, 1.0, 1 + 4 * u, 2 + 8 * u, 1 - u),
        safe=(1.0, 0.0, 0.0, 0.0, 0.0),
        risky=_EIGHTHS,
        current_utility=(0.5, 0.0),
        arithmetic="exact",
        koopmans_aggregator=_bonus_above_one,
    )

    solution = model.solve(params={}, log_level="off")

    assert float(np.asarray(solution.values[0]["source"]).squeeze()) == 1.0


class _ForwardingExpectation(CertaintyEquivalent):
    """A user's certainty equivalent that hands both reductions on unchanged."""

    @property
    def param_names(self) -> frozenset[str]:
        return frozenset()

    def aggregate(
        self,
        *,
        values: FloatND,
        weights: FloatND,
        params: frozendict[str, FloatND],
    ) -> FloatND:
        return LinearExpectation().aggregate(
            values=values, weights=weights, params=params
        )

    def aggregate_scaled(
        self,
        *,
        values: FloatND,
        coefficients: FloatND,
        shifts: IntND,
        params: frozendict[str, FloatND],
    ) -> FloatND:
        return LinearExpectation().aggregate_scaled(
            values=values, coefficients=coefficients, shifts=shifts, params=params
        )


def _half() -> FloatND:
    return _table((0.5,))[0]


def _fair_coin() -> FloatND:
    return _table((0.5, 0.5))


def _small_gain_model(
    *,
    z: int,
    certainty_equivalent: CertaintyEquivalent,
    enable_jit: bool,
) -> tuple[Model, float]:
    """A gain of `8c` with some probability beside payoffs of `+H` and `-H`."""
    unit = 2.0**-81 if X64_ENABLED else 2.0**-61
    large = 2.0**1000 if X64_ENABLED else 2.0**100

    def utility(choice: DiscreteAction) -> FloatND:
        return _table((unit,))[0] * (z - choice)

    def gain_probabilities(choice: DiscreteAction) -> FloatND:
        return jnp.where(choice == 1, _table((0.5, 0.5)), _table((0.0, 1.0)))

    def gain(coin: DiscreteState) -> FloatND:
        return _table((8 * unit, 0.0))[coin]

    def loss_or_gain(coin: DiscreteState) -> FloatND:
        return _table((large, -large))[coin]

    coin = {"coin": DiscreteGrid(category_class=Coin)}
    even_odds = StochasticTransition(func=_half)
    model = Model(
        regimes={
            "source": Regime(
                actions={"choice": DiscreteGrid(category_class=Choice)},
                state_transitions={
                    "coin": {
                        "small": StochasticTransition(func=gain_probabilities),
                        "large": StochasticTransition(func=_fair_coin),
                    }
                },
                functions={"utility": utility},
                certainty_equivalent=certainty_equivalent,
            ),
            "small": Regime(states=coin, functions={"utility": gain}),
            "large": Regime(states=coin, functions={"utility": loss_or_gain}),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=TwoTargetsId,
        initial_nodes={0: "source"},
        edges={
            "source": Transition(
                targets={"small": 0, "large": 0},
                law={"small": even_odds, "large": even_odds},
            )
        },
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(arithmetic="exact"),
    )
    return model, unit


@pytest.mark.parametrize("z", [0, 1])
@pytest.mark.parametrize("enable_jit", [True, False], ids=["jit", "eager"])
@pytest.mark.parametrize(
    "certainty_equivalent",
    [LinearExpectation(), _ForwardingExpectation()],
    ids=["inherited", "forwarding"],
)
def test_exact_keeps_a_small_gain_beside_large_payoffs_that_cancel(
    *, certainty_equivalent: CertaintyEquivalent, enable_jit: bool, z: int
) -> None:
    """In units of the gain the risky action is worth `z + 1`, the safe one `z`."""
    model, unit = _small_gain_model(
        z=z,
        certainty_equivalent=certainty_equivalent,
        enable_jit=enable_jit,
    )

    solution = model.solve(params=_PARAMS, log_level="off")

    assert float(np.asarray(solution.values[0]["source"]).squeeze()) / unit == z + 1


@pytest.mark.parametrize("arithmetic", BOTH)
def test_a_user_defined_certainty_equivalent_gets_the_expected_value(
    arithmetic: Arithmetic,
) -> None:
    """A user's subclass is called in both modes, with the same result."""
    got = _values_by_choice(
        values=(1.0, 2.0, 3.0, 8.0),
        tails_probability=0.5,
        arithmetic=arithmetic,
        certainty_equivalent=_ForwardingExpectation(),
    )

    np.testing.assert_allclose(got, 3.5, rtol=1e-6)


def test_the_two_arithmetics_never_share_a_program() -> None:
    """The program identity names the arithmetic; the model's identity does not.

    A solution belongs to the model, so either arithmetic can read it back.
    """
    fast, exact = (
        _two_coins_model(
            payoffs=((1.0, 2.0), (3.0, 4.0)),
            tails_probability=0.5,
            arithmetic=arithmetic,
        )
        for arithmetic in BOTH
    )
    flat_params = fast._process_params(params=_PARAMS)

    assert fast._program_fingerprint(
        flat_params=flat_params
    ) != exact._program_fingerprint(flat_params=flat_params)
    assert fast._model_fingerprint(flat_params=flat_params) == exact._model_fingerprint(
        flat_params=flat_params
    )


@pytest.mark.parametrize("arithmetic", BOTH)
def test_the_joint_weight_is_zero_only_if_a_factor_is(arithmetic: Arithmetic) -> None:
    """A node is impossible if one factor is zero, not if the product underflows."""
    weights, _ = joint_weight(
        factors=jnp.asarray([[0.5, _RARE, 0.0], [0.5, _RARE, 0.5]]),
        arithmetic=arithmetic,
    )
    can_occur: BoolND = jnp.asarray(weights) > 0

    np.testing.assert_array_equal(np.asarray(can_occur), [True, True, False])
