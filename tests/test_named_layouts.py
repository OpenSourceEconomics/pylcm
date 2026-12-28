"""Publication and runtime contracts for keyed values."""

from functools import partial

import jax.numpy as jnp
import pytest
from beartype.door import is_bearable

from _lcm.regime_building.processing import compute_merged_discrete_categories
from _lcm.regime_building.Q_and_F import _ComputeCE
from _lcm.solution import host_values
from _lcm.typing import EconFunctionArg
from lcm import DiscreteGrid, InitialNodes, Model, Regime, categorical
from lcm.typing import DiscreteState, FloatND, IntND, ScalarInt


@categorical(ordered=False)
class _Region:
    n: ScalarInt
    s: ScalarInt


@categorical(ordered=False)
class _North:
    north: ScalarInt


@categorical(ordered=False)
class _South:
    south: ScalarInt


def _utility(*, location: DiscreteState) -> FloatND:
    return 0.0 * location


@pytest.mark.parametrize("reverse", [True, False])
def test_publication_keeps_each_regimes_labels(*, reverse: bool) -> None:
    north = Regime(
        states={"location": DiscreteGrid(category_class=_North)},
        functions={"utility": _utility},
    )
    south = Regime(
        states={"location": DiscreteGrid(category_class=_South)},
        functions={"utility": _utility},
    )
    items = (("n", north), ("s", south))
    categories, ordered = compute_merged_discrete_categories(
        frozendict(items[::-1] if reverse else items)
    )
    assert categories["location"] == ("north", "south")
    assert not ordered["location"]
    model = Model(
        n_periods=1,
        regimes=dict(items[::-1] if reverse else items),
        regime_id_class=_Region,
        initial_nodes=InitialNodes(by_period={0: ("n", "s")}),
        edges={},
        enable_jit=False,
        durable_identity=False,
    )
    simulation = model.simulate(
        params={},
        initial_conditions={
            "period": jnp.array([0, 0]),
            "regime_id": jnp.array([_Region.n, _Region.s]),
            "location": jnp.array([0, 0]),
        },
        seed=42,
        log_level="off",
    )
    assert simulation.to_dataframe()["location"].tolist() == ["north", "south"]


def _reader(*, next_V_arr: FloatND, count: int) -> tuple[FloatND, IntND]:
    return next_V_arr, jnp.asarray([count], dtype=jnp.int32)


def _probabilities(
    *_args: EconFunctionArg, **_kwargs: EconFunctionArg
) -> frozendict[str, FloatND]:
    return frozendict()


@pytest.mark.parametrize("live", [True, False])
def test_landing_counts_follow_named_checks(*, live: bool) -> None:
    """The first recorded check belongs to z even when a is stored first."""
    compute = _ComputeCE(
        compute_regime_transition_probs=_probabilities,
        period_targets=(),
        scalar_targets=("z", "b", "a"),
        continuations=frozendict(),
        gated_scalar_readers=frozendict(
            {"a": partial(_reader, count=7), "z": partial(_reader, count=3)}
        ),
        gated_scalar_arg_names=frozendict({"a": (), "z": ()}),
        reduces_per_target=True,
        certainty_equivalent=None,
        arithmetic="fast",
        ce_flat_param_names=frozendict(),
        co_map_next_names=frozenset(),
        n_members=1,
        gated_scalar_landing_checks=(
            ("z", (("fallback", "wealth"),)),
            ("a", (("fallback", "wealth"),)),
        ),
    )
    _, counts = compute._read_gated_scalar_targets(
        next_regime_to_V_arr=frozendict.fromkeys(compute.scalar_targets, jnp.ones(1)),
        active_regime_probs=frozendict(
            {"a": jnp.asarray(float(live)), "z": jnp.asarray(1.0)}
        ),
        states_actions_params=frozendict(),
    )
    assert jnp.array_equal(jnp.concatenate(counts), jnp.asarray([3, 7 if live else 0]))


def test_lazy_views_do_not_accept_arbitrary_objects() -> None:
    for hint in (
        host_values.StoredValues,
        host_values.StoredPolicies,
        host_values.DeclaredValues,
        host_values._ViewPeriod,
    ):
        assert not is_bearable(object(), hint)
