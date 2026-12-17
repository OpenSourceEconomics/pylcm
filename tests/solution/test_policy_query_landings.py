"""Canonical typed policy queries retain reached-landing diagnostics."""

from fractions import Fraction
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    CollectiveUtility,
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    LinSpacedGrid,
    Model,
    Periods,
    Regime,
    categorical,
)
from lcm.exceptions import OffGridStateError
from lcm.shocks import Normal, ShockGroup, UserNodes
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    FloatND,
    ScalarInt,
)
from tests.conftest import DECIMAL_PRECISION

type LandingCase = Literal[
    "on_grid",
    "infeasible_off_grid",
    "positive_mass_off_grid",
    "zero_mass_off_grid",
    "nonwinning_off_grid",
]

pytestmark = pytest.mark.coverage(backends=("cpu",), precisions="both")


class ReachedLandingError(ValueError):
    """A positive-mass admissible action reaches outside the declared grid."""


def reference_values(  # noqa: C901 - independent literal finite oracle keeps the original cases together
    *,
    case: LandingCase = "on_grid",
    nodes: tuple[int, ...] = (-1, 1),
    masses: tuple[Fraction, ...] = (Fraction(1, 2), Fraction(1, 2)),
) -> tuple[tuple[Fraction, Fraction], ...]:
    """Return the two source-wealth cells' common-policy member tuples.

    ``infeasible_off_grid`` drops action 1 before the reached-landing check.
    ``zero_mass_off_grid`` must be paired with zero mass on the positive shock.
    ``nonwinning_off_grid`` makes action 0 off-grid but value-dominated: it still
    counts because it is admissible, even though it is not the maximizing action.
    """
    if len(nodes) != len(masses) or sum(masses) != 1 or min(masses) < 0:
        raise ValueError("The oracle needs a normalized nonnegative finite law.")
    if case not in {
        "on_grid",
        "infeasible_off_grid",
        "positive_mass_off_grid",
        "zero_mass_off_grid",
        "nonwinning_off_grid",
    }:
        raise ValueError(case)
    output = []
    for wealth in (0, 1):
        total_f, total_m = Fraction(0), Fraction(0)
        for eps, mass in zip(nodes, masses, strict=True):
            if mass == 0:
                continue
            candidates = []
            for action in (0, 1):
                if case in {"infeasible_off_grid", "positive_mass_off_grid"}:
                    landing = 2 * action
                elif case == "zero_mass_off_grid":
                    landing = action + 2 * (eps > 0)
                elif case == "nonwinning_off_grid":
                    landing = -1 if action == 0 else 1
                else:
                    landing = action
                # beta=1/2, terminal member values=2*wealth.
                q_f = Fraction(wealth + action + eps + landing)
                q_m = Fraction(wealth + action - eps + landing)
                if case == "infeasible_off_grid" and action != 0:
                    continue
                if not 0 <= landing <= 1:
                    raise ReachedLandingError((wealth, eps, action, landing))
                candidates.append((q_f + q_m, action, q_f, q_m))
            # Stable lowest original action ID at an exact objective tie.
            _, _, value_f, value_m = max(candidates, key=lambda row: (row[0], -row[1]))
            total_f += mass * value_f
            total_m += mass * value_m
        output.append((total_f, total_m))
    return tuple(output)


@categorical(ordered=False)
class _Regimes:
    source: ScalarInt
    destination: ScalarInt


def _female(
    *, wealth: ContinuousState, action: DiscreteAction, eps: FloatND
) -> FloatND:
    return wealth + action + eps


def _male(*, wealth: ContinuousState, action: DiscreteAction, eps: FloatND) -> FloatND:
    return wealth + action - eps


def _terminal(wealth: ContinuousState) -> FloatND:
    return 2.0 * wealth


def _admit_zero(action: DiscreteAction) -> BoolND:
    return action == 0


def _on_grid(action: DiscreteAction) -> FloatND:
    return 1.0 * action


def _double(action: DiscreteAction) -> FloatND:
    return 2.0 * action


def _shock_tail(*, action: DiscreteAction, eps: FloatND) -> FloatND:
    return 1.0 * action + 2.0 * (eps > 0)


def _bad_loser(action: DiscreteAction) -> FloatND:
    return jnp.where(action == 0, -1.0, 1.0)


def _model(
    *,
    case: LandingCase,
    enable_jit: bool,
    reverse: bool = False,
    split_negative_mass: bool = False,
    checked: bool = True,
) -> Model:
    nodes = [-1.0, -1.0, 1.0] if split_negative_mass else [-1.0, 1.0]
    masses = [0.25, 0.25, 0.5] if split_negative_mass else [0.5, 0.5]
    if case == "zero_mass_off_grid":
        masses = [0.5, 0.5, 0.0] if split_negative_mass else [1.0, 0.0]
    if reverse:
        nodes.reverse()
        masses.reverse()
    landing = {
        "on_grid": _on_grid,
        "infeasible_off_grid": _double,
        "positive_mass_off_grid": _double,
        "zero_mass_off_grid": _shock_tail,
        "nonwinning_off_grid": _bad_loser,
    }[case]
    return Model(
        regimes={
            "source": Regime(
                states={"wealth": LinSpacedGrid(start=0, stop=1, n_points=2)},
                actions={"action": DiscreteGrid(values=jnp.asarray([0, 1]))},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _male, "f": _female}, tie_order=("f", "m")
                    )
                },
                constraints={"admissible_action": _admit_zero}
                if case == "infeasible_off_grid"
                else {},
                state_transitions={"wealth": landing},
                shocks=("innovation",),
            ),
            "destination": Regime(
                states={
                    "wealth": LinSpacedGrid(
                        start=0,
                        stop=1,
                        n_points=2,
                        off_grid="raise" if checked else "extrapolate",
                    )
                },
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _terminal, "f": _terminal}, tie_order=("f", "m")
                    )
                },
            ),
        },
        regime_id_class=_Regimes,
        n_periods=2,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={"source": {"destination": Periods(values=(0,))}},
        shocks={
            "innovation": ShockGroup(
                shocks={"eps": Normal(mu=0.0, sigma=1.0)},
                nodes=UserNodes(
                    nodes=np.asarray(nodes)[:, None], weights=np.asarray(masses)
                ),
            )
        },
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )


def _solve(*, model: Model) -> np.ndarray:
    solution = model.solve(
        params={"discount_factor": 0.5}, log_level="off", runtime_checks=False
    )
    return np.asarray(solution.values[0]["source"])


@pytest.mark.parametrize("enable_jit", [False, True])
def test_checked_on_grid_collective_iid_query_matches_affine_oracle(
    *, enable_jit: bool
) -> None:
    """The only change from the control is a raise-rule grid; all landings are valid."""
    expected = np.asarray(reference_values(), dtype=float)
    control = _solve(model=_model(case="on_grid", enable_jit=enable_jit, checked=False))
    np.testing.assert_array_almost_equal(control, expected, decimal=DECIMAL_PRECISION)
    checked = _solve(model=_model(case="on_grid", enable_jit=enable_jit))
    np.testing.assert_array_almost_equal(checked, expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("case", ["infeasible_off_grid", "zero_mass_off_grid"])
@pytest.mark.parametrize("enable_jit", [False, True])
def test_unreached_landings_do_not_poison_the_query(
    *, case: LandingCase, enable_jit: bool
) -> None:
    masses = (
        (Fraction(1), Fraction(0))
        if case == "zero_mass_off_grid"
        else (Fraction(1, 2), Fraction(1, 2))
    )
    expected = np.asarray(reference_values(case=case, masses=masses), dtype=float)
    actual = _solve(model=_model(case=case, enable_jit=enable_jit))
    np.testing.assert_array_almost_equal(actual, expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("case", ["positive_mass_off_grid", "nonwinning_off_grid"])
@pytest.mark.parametrize("enable_jit", [False, True])
def test_reached_landings_remain_mandatory_even_on_a_nonwinning_action(
    *, case: LandingCase, enable_jit: bool
) -> None:
    with pytest.raises(ReachedLandingError):
        reference_values(case=case)
    with pytest.raises(OffGridStateError):
        _solve(model=_model(case=case, enable_jit=enable_jit))


@pytest.mark.parametrize(
    "case", ["on_grid", "infeasible_off_grid", "zero_mass_off_grid"]
)
@pytest.mark.parametrize(
    ("reverse", "split_negative_mass"), [(True, False), (False, True)]
)
def test_original_row_reordering_and_equal_mass_splitting_preserve_checked_values(
    *, case: LandingCase, reverse: bool, split_negative_mass: bool
) -> None:
    masses = (
        (Fraction(1), Fraction(0))
        if case == "zero_mass_off_grid"
        else (Fraction(1, 2), Fraction(1, 2))
    )
    expected = np.asarray(reference_values(case=case, masses=masses), dtype=float)
    actual = _solve(
        model=_model(
            case=case,
            enable_jit=True,
            reverse=reverse,
            split_negative_mass=split_negative_mass,
        )
    )
    np.testing.assert_array_almost_equal(actual, expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("case", ["on_grid", "zero_mass_off_grid"])
def test_physical_replay_keeps_checked_landing_counts_after_query_reduction(
    *, case: LandingCase
) -> None:
    """Null quadrature mass does not excuse a realized positive physical landing."""
    model = _model(case=case, enable_jit=True)
    params = {"discount_factor": 0.5}
    solution = model.solve(params=params, log_level="off", runtime_checks=False)
    initial = {
        "period": jnp.zeros(64, dtype=jnp.int32),
        "regime_id": jnp.full(64, _Regimes.source, dtype=jnp.int32),
        "wealth": jnp.tile(jnp.asarray([0.0, 1.0]), 32),
    }
    if case == "zero_mass_off_grid":
        with pytest.raises(OffGridStateError, match="phase='realized'"):
            model.simulate(
                params=params,
                solution=solution,
                initial_conditions=initial,
                seed=3,
                log_level="off",
                runtime_checks=False,
            )
    else:
        frame = model.simulate(
            params=params,
            solution=solution,
            initial_conditions=initial,
            seed=3,
            log_level="off",
            runtime_checks=False,
        ).to_dataframe()
        source = frame.loc[frame["period"] == 0].sort_values("agent_id")
        destination = frame.loc[frame["period"] == 1].sort_values("agent_id")
        np.testing.assert_array_equal(source["action"], 1)
        np.testing.assert_array_equal(destination["wealth"], 1)
        np.testing.assert_array_almost_equal(
            source["value_f"] + source["value_m"],
            2 * source["wealth"] + 4,
            decimal=DECIMAL_PRECISION,
        )
