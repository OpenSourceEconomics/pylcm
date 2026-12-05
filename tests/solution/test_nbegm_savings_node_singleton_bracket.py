"""A savings-node action feasible at a single liquid point stays on the envelope.

At the top liquid grid point a high-savings post-decision node can be the only
feasible one — its consumption is positive nowhere else — so its candidate is a
lone point. The link-based query envelope brackets a candidate only through a
consecutive same-segment pair, so a lone point needs its own zero-width segment
to stay visible. The merged value must weakly dominate every feasible
savings-node action at every liquid point, never collapsing a single-point
winner to a lower multi-point branch.
"""

import jax.numpy as jnp
import numpy as np

from _lcm.egm.nbegm_step import nbegm_multi_interval_step_savings
from _lcm.egm.upper_envelope.query import envelope_at_query
from lcm.typing import FloatND
from tests.solution._crra_preferences import crra_preferences

_CRRA = 2.0
_DISCOUNT = 0.95


def _utility_of_action(consumption: FloatND) -> FloatND:
    return consumption ** (1.0 - _CRRA) / (1.0 - _CRRA)


def _inverse_marginal_utility(marginal_continuation: FloatND) -> FloatND:
    return marginal_continuation ** (-1.0 / _CRRA)


def test_single_point_savings_node_action_stays_on_the_envelope() -> None:
    """Each liquid point's value is at least its best feasible savings-node action.

    A high-savings node feasible only at the top liquid point is a lone
    candidate; the envelope brackets it at its own abscissa rather than dropping
    it to a multi-point branch below. Here the top point's winner is the
    `savings = 3.0` node (value `6.6`), feasible at no lower liquid point.
    """
    liquid_grid = jnp.array([0.5, 1.5, 2.5, 4.0])
    savings_grid = jnp.array([0.0, 1.0, 2.0, 3.0, 3.9])
    breakpoints = jnp.array([], dtype=jnp.float32)
    coh_slopes = jnp.array([1.0])
    coh_intercepts = jnp.array([0.0])
    cont_marginal = jnp.array([2.0, 1.0, 0.5, 0.2, 0.1])
    cont_value = jnp.array([1.0, 3.0, 5.0, 8.0, 12.0])

    value, _, _ = nbegm_multi_interval_step_savings(
        cont_value=cont_value,
        cont_marginal=cont_marginal,
        liquid_grid=liquid_grid,
        savings_grid=savings_grid,
        discount_factor=jnp.asarray(_DISCOUNT),
        preferences=crra_preferences(crra=_CRRA),
        coh_slopes=coh_slopes,
        coh_intercepts=coh_intercepts,
        breakpoints=breakpoints,
    )

    coh = (
        np.asarray(coh_slopes)[0] * np.asarray(liquid_grid)
        + np.asarray(coh_intercepts)[0]
    )
    consumption = coh[:, None] - np.asarray(savings_grid)[None, :]
    feasible = consumption > 0.0
    action_value = np.where(
        feasible,
        np.asarray(_utility_of_action(jnp.where(feasible, consumption, 1.0)))
        + _DISCOUNT * np.asarray(cont_value)[None, :],
        -np.inf,
    )
    floor = action_value.max(axis=1)

    np.testing.assert_array_less(
        floor - 1e-5,
        np.asarray(value),
        err_msg="single-point savings-node winner dropped by the link-only envelope",
    )


def test_envelope_brackets_a_lone_candidate_at_its_own_abscissa() -> None:
    """A live candidate with no same-segment neighbour still wins at its abscissa.

    A lone point — a boundary-collapsed interior Euler candidate or any singleton
    segment — sitting exactly at a query abscissa with the highest value wins the
    envelope there rather than collapsing to a lower multi-point branch. Here a
    flat chain brackets `q = 4.0` at value `1.0`, while a lone higher point sits
    at `4.0` with value `5.0`; the envelope returns `5.0` and the lone point's
    policy.
    """
    endog_grid = jnp.array([0.0, 4.0, 4.0])
    value = jnp.array([1.0, 1.0, 5.0])
    policy = jnp.array([0.1, 0.1, 0.9])
    marginal = jnp.array([0.0, 0.0, 0.0])
    segment_id = jnp.array([0.0, 0.0, 1.0])

    env_value, env_policy, _ = envelope_at_query(
        endog_grid=endog_grid,
        policy=policy,
        value=value,
        marginal=marginal,
        segment_id=segment_id,
        x_query=jnp.array([4.0]),
    )

    np.testing.assert_allclose(float(env_value[0]), 5.0, atol=0.0)
    np.testing.assert_allclose(float(env_policy[0]), 0.9, atol=0.0)
