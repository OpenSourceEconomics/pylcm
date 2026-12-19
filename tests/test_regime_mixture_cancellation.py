"""A regime mixture keeps a residual that cancellation exposes.

Both solvers sum a regime mixture, and the mass it is divided by, in value order
so that neither the regime ids nor the names reach the order of the sum. A plain
fold in that order puts the most negative terms first: four terms of about
`-max / 4` overflow to `-inf` on the way, and `(-L, 0, 1, L)` folds to `0`
instead of `1`. The sum is therefore compensated: every rounding error of the
fold is carried exactly and added back once.

What the tests assert, against the exact rational sum of the stored terms:

- in the reviewer's two witnesses the result is the exact sum rounded once to
  nearest, bit for bit;
- in sums built to cancel the result is within `u |S| + K**2 u**2 sum |x|` of
  the exact sum `S` of `K` terms, `u = 2**-p` the unit roundoff. The first part
  is one rounding of the result; the second bounds the rounding of the folded
  error terms, each at most `u` times a partial sum. It is reached only when
  the terms cancel by more than a factor `1 / (K**2 u)`;
- non-negative probabilities whose exact sum is one sum to exactly one, also
  where an ascending plain fold loses round-to-even midpoints on the way
  (`1/8 + h, 1/8 + h, 1/8 + 2h, 1/8, 1/2 - 4h` folds to `1 - 4h`).

Infinities and NaN keep the plain value-ordered fold, as before.
"""

import functools
import operator
from collections.abc import Callable
from fractions import Fraction
from itertools import permutations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.bellman_compiler.primitives import tables
from _lcm.zero_safe import sum_terms_in_value_order
from lcm import (
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    Model,
    Periods,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.solver_api import ResultRetention
from lcm.solvers import FactoredGridSearch, GridSearch, Solver
from lcm.typing import DiscreteAction, DiscreteState, FloatND, ScalarInt

_NAMES = ("left", "right", "third", "fourth")


def _dtype() -> type[np.floating]:
    return np.float64 if jax.config.jax_enable_x64 else np.float32


def _precision() -> int:
    return 53 if jax.config.jax_enable_x64 else 24


def _exact(terms: tuple[float, ...]) -> Fraction:
    return sum((Fraction(float(t)) for t in terms), Fraction(0))


def _rounded(exact: Fraction) -> float:
    """Round an exact sum once to the nearest value of the format, ties to even."""
    if exact == 0:
        return 0.0
    finfo = np.finfo(_dtype())
    magnitude = abs(exact)
    k = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < Fraction(2) ** k:
        k -= 1
    step = Fraction(2) ** (max(k, int(finfo.minexp)) - finfo.nmant)
    value = round(magnitude / step) * step
    if value >= Fraction(2) ** int(finfo.maxexp):
        return np.inf if exact > 0 else -np.inf
    return float(value) if exact > 0 else -float(value)


def _witnesses() -> dict[str, tuple[tuple[float, ...], float]]:
    """The reviewer's two witnesses as summed terms, with their rounded sums."""
    p = _precision()
    dtype = _dtype()
    big = dtype(np.finfo(dtype).max)
    d = 2.0**-p
    risk = (0.25 - d / 4, 0.25 - d / 4, 0.25, 0.25 + d / 2)
    overflow = tuple(float(dtype(-big * dtype(w))) for w in risk)
    x = 2.0 ** (p + 2)
    cancellation = (-x, x, 1.0, 0.0)
    return {
        "overflow": (overflow, _rounded(_exact(overflow))),
        "cancellation": (cancellation, 1.0),
    }


def _summed(*, terms: tuple[float, ...], enable_jit: bool) -> np.ndarray:
    dtype = _dtype()

    def run(*arrays: FloatND) -> FloatND:
        return sum_terms_in_value_order(terms=arrays)

    fn = jax.jit(run) if enable_jit else run
    return np.asarray(fn(*(jnp.asarray(t, dtype=dtype) for t in terms)))


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("witness", ["overflow", "cancellation"])
def test_value_ordered_sum_rounds_the_exact_sum_once(
    *, witness: str, enable_jit: bool
) -> None:
    terms, exact = _witnesses()[witness]
    assert exact == _rounded(_exact(terms))
    assert np.isfinite(exact)
    for order in permutations(terms):
        got = _summed(terms=order, enable_jit=enable_jit)
        assert got.item() == exact


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("k", [3, 4, 8])
def test_value_ordered_sum_is_within_the_compensated_bound(
    *, k: int, enable_jit: bool
) -> None:
    """Sums that cancel stay within the stated bound of the exact sum."""
    dtype = _dtype()
    u = Fraction(1, 2 ** _precision())
    rng = np.random.default_rng(20261218 + k)
    for _ in range(200):
        head = rng.standard_normal(k - 1) * np.ldexp(1.0, rng.integers(-30, 30, k - 1))
        head = head.astype(dtype)
        last = dtype(-np.sum(head, dtype=dtype) + dtype(rng.standard_normal()))
        terms = tuple(float(t) for t in (*head, last))
        exact = _exact(terms)
        got = Fraction(float(_summed(terms=terms, enable_jit=enable_jit).item()))
        bound = u * abs(exact) + k**2 * u**2 * sum(abs(Fraction(t)) for t in terms)
        assert abs(got - exact) <= bound, (terms, float(got), float(exact))


def _unit_vectors(*, k: int, n: int, seed: int) -> tuple[np.ndarray, ...]:
    """`n` vectors of `k` non-negative floats that sum to exactly one in binary.

    Each entry is an integer multiple of `2**-g`, `g` a little above the
    precision, cut at random points of `[0, 2**g]`; a vector with an entry the
    format cannot hold is drawn again. The low bits are arbitrary, so an
    ascending fold meets rounding midpoints often.
    """
    p = _precision()
    rng = np.random.default_rng(seed)
    rows: list[tuple[float, ...]] = []
    while len(rows) < n:
        top = 2 ** (p + int(rng.integers(k.bit_length())))
        cuts = sorted(int(c) for c in rng.integers(top + 1, size=k - 1))
        numerators = [b - a for a, b in zip([0, *cuts], [*cuts, top], strict=True)]
        if all(_holds(numerator=m, precision=p) for m in numerators):
            rows.append(tuple(float(Fraction(m, top)) for m in numerators))
    dtype = _dtype()
    return tuple(np.asarray(column, dtype=dtype) for column in zip(*rows, strict=True))


def _holds(*, numerator: int, precision: int) -> bool:
    if numerator == 0:
        return True
    odd = numerator >> ((numerator & -numerator).bit_length() - 1)
    return odd.bit_length() <= precision


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7, 8])
def test_probabilities_that_sum_to_one_sum_to_exactly_one(
    *, k: int, enable_jit: bool
) -> None:
    columns = _unit_vectors(k=k, n=1000, seed=20261218 + k)
    assert all(
        sum((Fraction(float(c[i])) for c in columns), Fraction(0)) == 1
        for i in range(columns[0].size)
    )

    def run(*arrays: FloatND) -> FloatND:
        return sum_terms_in_value_order(terms=arrays)

    fn = jax.jit(run) if enable_jit else run
    got = np.asarray(fn(*(jnp.asarray(c) for c in columns)))
    np.testing.assert_array_equal(got, np.ones_like(got))


def _plain_value_ordered_fold(terms: tuple[float, ...]) -> float:
    """The former reduction: ascending order, NaN last, left fold."""
    with np.errstate(invalid="ignore", over="ignore"):
        ordered = np.sort(np.asarray(terms, dtype=_dtype()))
        return float(functools.reduce(operator.add, ordered))


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    "terms",
    [
        (1.0, -np.inf, 2.0),
        (np.inf, 1.0, -3.0, 2.0),
        (np.inf, -np.inf, 1.0),
        (np.nan, 1.0, 2.0),
        (-np.inf, -np.inf, 5.0, np.inf),
        ("-max", "-max", np.inf),
        (0.0, 0.0, 0.0),
        (-0.0, -0.0, -0.0),
        (-0.0, 0.0, -0.0, 0.0),
    ],
)
def test_value_ordered_sum_keeps_its_extended_real_semantics(
    *, terms: tuple[float | str, ...], enable_jit: bool
) -> None:
    """Infinities, NaN and signed zeros give what the plain fold gave."""
    big = float(np.finfo(_dtype()).max)
    values = tuple(-big if t == "-max" else float(t) for t in terms)
    got = _summed(terms=values, enable_jit=enable_jit)
    expected = np.asarray(_plain_value_ordered_fold(values), dtype=_dtype())
    if np.isnan(expected):
        assert np.isnan(got)
    else:
        assert got.tobytes() == expected.tobytes()


# ------------------------------------------------------------------ public models


@categorical(ordered=False)
class _Id:
    source: ScalarInt
    left: ScalarInt
    right: ScalarInt
    third: ScalarInt
    fourth: ScalarInt


@categorical(ordered=True)
class _Decision:
    safe: ScalarInt
    risk: ScalarInt


# One state per ordering of the four targets, so that every target order meets
# the compiled reduction whichever order the compiler picks.
@categorical(ordered=True)
class _Assignment:
    r00: ScalarInt
    r01: ScalarInt
    r02: ScalarInt
    r03: ScalarInt
    r04: ScalarInt
    r05: ScalarInt
    r06: ScalarInt
    r07: ScalarInt
    r08: ScalarInt
    r09: ScalarInt
    r10: ScalarInt
    r11: ScalarInt
    r12: ScalarInt
    r13: ScalarInt
    r14: ScalarInt
    r15: ScalarInt
    r16: ScalarInt
    r17: ScalarInt
    r18: ScalarInt
    r19: ScalarInt
    r20: ScalarInt
    r21: ScalarInt
    r22: ScalarInt
    r23: ScalarInt


def _mixture_case(
    *, endpoint: bool
) -> tuple[tuple[tuple[tuple[float, ...], ...], ...], tuple[float, float], float]:
    """The reviewer's two witnesses, with the exact value of the source regime.

    `signed`: values `(-4L, 4L, 4, 0)` with the risky weights a quarter each
    and the safe weight on the zero; the risky action is worth exactly
    `0 + (-L + L + 1 + 0) = 1`, the safe one `1/2`. `endpoint`: every value is
    `-max`, the risky weights sum to one exactly, and the risky action is worth
    `max / 2 - max = -max / 2`, the safe one `-max`.
    """
    dtype = _dtype()
    p = _precision()
    big = float(np.finfo(dtype).max)
    d = 2.0**-p
    if endpoint:
        values = (-big,) * 4
        risk = (0.25 - d / 4, 0.25 - d / 4, 0.25, 0.25 + d / 2)
        flow = (0.0, big / 2)
    else:
        large = 2.0 ** (p + 2)
        values = (-4 * large, 4 * large, 4.0, 0.0)
        risk = (0.25,) * 4
        flow = (0.5, 0.0)
    safe = (0.0, 0.0, 0.0, 1.0)
    exact_risk = Fraction(flow[1]) + sum(
        (Fraction(w) * Fraction(v) for w, v in zip(risk, values, strict=True)),
        Fraction(0),
    )
    exact_safe = Fraction(flow[0]) + Fraction(values[3])
    exact = max(exact_risk, exact_safe)
    assert Fraction(float(exact)) == exact
    rows = tuple(permutations(range(4)))
    columns = tuple(
        tuple(tuple(xs[row[j]] for row in rows) for xs in (values, safe, risk))
        for j in range(4)
    )
    return columns, flow, float(exact)


def _terminal(values: tuple[float, ...]) -> Callable[..., FloatND]:
    def payoff(*, z: DiscreteState) -> FloatND:
        return jnp.asarray(values)[z]

    return payoff


def _target_probability(
    *, safe: tuple[float, ...], risk: tuple[float, ...]
) -> Callable[..., FloatND]:
    def probability(*, z: DiscreteState, action: DiscreteAction) -> FloatND:
        return jnp.where(action == 0, jnp.asarray(safe)[z], jnp.asarray(risk)[z])

    return probability


def _unit_discount() -> FloatND:
    return jnp.asarray(1.0)


def _flow_utility(flow: tuple[float, float]) -> Callable[..., FloatND]:
    def utility(*, action: DiscreteAction) -> FloatND:
        return jnp.where(action == 0, flow[0], flow[1])

    return utility


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("endpoint", [False, True], ids=["signed", "endpoint"])
@pytest.mark.parametrize(
    "solver", [GridSearch(), FactoredGridSearch()], ids=["gs", "fgs"]
)
def test_regime_mixture_keeps_the_deciding_residual(
    *, solver: Solver, endpoint: bool, enable_jit: bool
) -> None:
    columns, flow, exact = _mixture_case(endpoint=endpoint)
    grid = DiscreteGrid(category_class=_Assignment)
    source = Regime(
        states={"z": grid},
        actions={"action": DiscreteGrid(category_class=_Decision)},
        functions={"utility": _flow_utility(flow), "discount_factor": _unit_discount},
        state_transitions={"z": fixed_transition("z")},
        solver=solver,
    )
    targets = {
        name: Regime(states={"z": grid}, functions={"utility": _terminal(values)})
        for name, (values, _, _) in zip(_NAMES, columns, strict=True)
    }
    law = {
        name: StochasticTransition(func=_target_probability(safe=safe, risk=risk))
        for name, (_, safe, risk) in zip(_NAMES, columns, strict=True)
    }
    model = Model(
        n_periods=2,
        regime_id_class=_Id,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        regimes={"source": source, **targets},
        edges={
            "source": Transition(
                targets={name: Periods(values=(0,)) for name in _NAMES}, law=law
            )
        },
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )
    got = np.asarray(
        model.solve(
            params={}, log_level="off", retention=ResultRetention.VALUES
        ).values[0]["source"]
    ).reshape(-1)
    assert got.dtype == _dtype()
    np.testing.assert_array_equal(got, np.full(24, exact, dtype=_dtype()))


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("endpoint", [False, True], ids=["signed", "endpoint"])
def test_factored_regime_mixture_primitive_keeps_the_deciding_residual(
    *, endpoint: bool, enable_jit: bool
) -> None:
    columns, flow, exact = _mixture_case(endpoint=endpoint)
    values = tuple(jnp.asarray(v, dtype=_dtype()) for v, _, _ in columns)
    weights = tuple(
        jnp.stack((jnp.asarray(s, dtype=_dtype()), jnp.asarray(r, dtype=_dtype())), -1)
        for _, s, r in columns
    )

    def evaluate(
        *, vs: tuple[FloatND, ...], ws: tuple[FloatND, ...], u: FloatND
    ) -> FloatND:
        result = tables.regime_mixture(
            parts=tuple(tables.etable(v=v, axes=("z",)) for v in vs),
            probs=tuple(tables.Weight(w=w, axes=("z", "action")) for w in ws),
            order=("z", "action"),
            prescaled=(0, 0, 0, 0),
        )
        assert result.value is not None
        return result.value + u

    fn = jax.jit(evaluate) if enable_jit else evaluate
    q = np.asarray(fn(vs=values, ws=weights, u=jnp.asarray(flow, dtype=_dtype())))
    np.testing.assert_array_equal(np.max(q, axis=1), np.full(24, exact, _dtype()))


@categorical(ordered=False)
class _MassIds:
    source: ScalarInt
    a: ScalarInt
    b: ScalarInt
    c: ScalarInt
    d: ScalarInt
    e: ScalarInt


@categorical(ordered=False)
class _ReversedMassIds:
    source: ScalarInt
    e: ScalarInt
    d: ScalarInt
    c: ScalarInt
    b: ScalarInt
    a: ScalarInt


type _AnyMassIds = type[_MassIds | _ReversedMassIds]


def _gamble_utility(*, gamble: DiscreteAction) -> FloatND:
    return jnp.where(gamble == _Decision.safe, 0.5, 0.0)


def _threshold(*, utility: FloatND, CE: FloatND) -> FloatND:
    return utility + jnp.where(CE >= 1.0, 1.0, 0.0)


def _nothing() -> FloatND:
    return jnp.asarray(0.0)


def _constant(value: float) -> Callable[..., FloatND]:
    def payoff() -> FloatND:
        return jnp.asarray(value)

    return payoff


def _risky_probability(probability: float) -> Callable[..., FloatND]:
    def law(*, gamble: DiscreteAction) -> FloatND:
        return jnp.where(gamble == _Decision.safe, 0.0, probability)

    return law


def _safe_first_probability(probability: float) -> Callable[..., FloatND]:
    def law(*, gamble: DiscreteAction) -> FloatND:
        return jnp.where(gamble == _Decision.safe, 1.0, probability)

    return law


def _mass_model(
    *, solver: Solver, ids: _AnyMassIds, threshold: bool, enable_jit: bool
) -> tuple[Model, float]:
    """The second reviewer's mass witness: five probabilities that sum to one.

    The risky probabilities `1/8 + h, 1/8 + h, 1/8 + 2h, 1/8, 1/2 - 4h`,
    `h = 2**-(p + 2)`, sum to exactly one; an ascending plain fold loses three
    round-to-even midpoints and gives `1 - 4h`. Only `d` pays, `8 (1 - 4h)`, so
    the certainty equivalent of the risky action is exactly `1 - 4h`.
    """
    h = 2.0 ** (-_precision() - 2)
    expected = 1.0 - 4.0 * h
    risky = {"a": 0.125 + h, "b": 0.125 + h, "c": 0.125 + 2 * h, "d": 0.125}
    laws = {
        "a": _safe_first_probability(risky["a"]),
        **{name: _risky_probability(q) for name, q in risky.items() if name != "a"},
        "e": _risky_probability(0.5 - 4 * h),
    }
    model = Model(
        n_periods=2,
        regime_id_class=ids,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        regimes={
            "source": Regime(
                actions={"gamble": DiscreteGrid(category_class=_Decision)},
                functions={"utility": _gamble_utility},
                koopmans_aggregator=_threshold if threshold else None,
                solver=solver,
            ),
            **{
                name: Regime(
                    functions={
                        "utility": _constant(8 * expected) if name == "d" else _nothing
                    }
                )
                for name in laws
            },
        },
        edges={
            "source": Transition(
                targets={name: Periods(values=(0,)) for name in laws},
                law={
                    name: StochasticTransition(func=law) for name, law in laws.items()
                },
            )
        },
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )
    return model, expected


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("ids", [_MassIds, _ReversedMassIds], ids=["ids", "reversed"])
def test_a_mass_that_sums_to_one_keeps_the_safe_choice(
    *, ids: _AnyMassIds, enable_jit: bool
) -> None:
    model, expected = _mass_model(
        solver=GridSearch(), ids=ids, threshold=True, enable_jit=enable_jit
    )
    solution = model.solve(params={}, log_level="off")
    got = model.lookup_policy(
        params={},
        solution=solution,
        period=0,
        regime_name="source",
        states={},
        keep_intermediates=("Q", "CE"),
    )
    np.testing.assert_array_equal(np.asarray(got.CE).ravel(), [0.0, expected])
    np.testing.assert_array_equal(np.asarray(got.Q).ravel(), [0.5, 0.0])
    assert np.asarray(solution.values[0]["source"]).item() == 0.5


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("ids", [_MassIds, _ReversedMassIds], ids=["ids", "reversed"])
@pytest.mark.parametrize(
    "solver", [GridSearch(), FactoredGridSearch()], ids=["gs", "fgs"]
)
def test_a_mass_that_sums_to_one_divides_nothing(
    *, solver: Solver, ids: _AnyMassIds, enable_jit: bool
) -> None:
    model, expected = _mass_model(
        solver=solver, ids=ids, threshold=False, enable_jit=enable_jit
    )
    params = {"source": {"koopmans_aggregator": {"discount_factor": 1.0}}}
    got = np.asarray(model.solve(params=params, log_level="off").values[0]["source"])
    assert got.dtype == _dtype()
    assert got.item() == expected
