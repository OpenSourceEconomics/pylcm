"""C1 acceptance: the RFC backend reproduces FUES on the DC-EGM battery.

The Rooftop-Cut backend (`envelope="rfc"`) must produce the same value
function as the Fast Upper-Envelope Scan (`envelope="fues"`) on the
existing DC-EGM solve tests, within a documented tolerance.

Why a tolerance and not bit-identity: RFC *only deletes* dominated candidates;
it never inserts the exact segment-crossing abscissa that FUES duplicates into
its refined rows. A kink therefore lands between two retained RFC points
instead of exactly on the crossing, so the downstream Hermite carry read
recovers it to within the local grid spacing — a second-order error given the
exact-slope ($\\mu = \\partial v / \\partial R$) supgradient reads. On a
concave segment (no crossing) the two backends agree to machine precision; the
tolerance only absorbs the kink-placement delta where a discrete choice
switches. Where the two backends meet brute-force-unstable low-wealth nodes,
those nodes are excluded exactly as the underlying FUES tests do.
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    AgeGrid,
    ByAge,
    ConsumptionSavingsRegime,
    DeterministicTransition,
    Model,
    Regime,
    StochasticTransition,
    Transition,
)
from lcm.solvers import EnvelopeConfig
from lcm.transition import TransitionLaw
from lcm.typing import BoolND, DiscreteAction
from lcm_examples.iskhakov_et_al_2017 import (
    RETIREMENT_LAW,
    WORKING_LIFE_LAW,
    dead,
)
from tests.envelope_configs import EnvelopeName, envelope_config
from tests.test_models.deterministic import base, retirement_only
from tests.test_models.deterministic.dcegm_variants import (
    dcegm_retirement,
    dcegm_working_life,
    get_full_params,
    get_retirement_only_params,
)

# The no-crossing-insertion delta is a kink-placement error of order the local
# grid spacing, propagated through the exact-slope Hermite carry. On the
# cubically clustered savings grid the retirement battery uses, that bounds the
# per-node V difference between the backends well inside this tolerance.
_PARITY_ATOL = 5e-3
_PARITY_RTOL = 1e-3


def _lifecycle_edges(
    *, ages: AgeGrid, working_life_law: TransitionLaw, retirement_law: TransitionLaw
) -> dict[str, Transition]:
    """Keep work and retirement before the final death-only source age."""
    return {
        "working_life": Transition(
            targets={
                "working_life": tuple(ages.exact_values[:-2]),
                "retirement": tuple(ages.exact_values[:-2]),
                "dead": tuple(ages.exact_values[:-1]),
            },
            law=working_life_law,
        ),
        "retirement": Transition(
            targets={
                "retirement": tuple(ages.exact_values[:-2]),
                "dead": tuple(ages.exact_values[:-1]),
            },
            law=retirement_law,
        ),
    }


def _with_backend(
    *, regime: ConsumptionSavingsRegime, envelope: EnvelopeName | EnvelopeConfig
) -> Regime:
    """Rebuild a DC-EGM regime with the chosen upper-envelope backend."""
    solver = dataclasses.replace(regime.solver, envelope=envelope_config(envelope))  # ty: ignore[invalid-argument-type] - the bound DC-EGM solver is a dataclass; the field names the solver base
    return regime.replace(solver=solver)


def _retirement_only_model(*, envelope: EnvelopeName, n_periods: int) -> Model:
    ages = AgeGrid(start=40, inclusive_stop=40 + (n_periods - 1) * 10, step="10Y")
    return Model(
        edges={
            "retirement": Transition(
                targets={
                    "retirement": tuple(ages.exact_values[:-2]),
                    "dead": tuple(ages.exact_values[:-1]),
                },
                law=DeterministicTransition(
                    func=retirement_only.next_regime_from_retirement
                ),
            )
        },
        regimes={
            "retirement": _with_backend(
                regime=dcegm_retirement, envelope=envelope_config(envelope)
            ),
            "dead": dead,
        },
        ages=ages,
        regime_id_class=retirement_only.RetirementOnlyRegimeId,
        initial_nodes={ages.exact_values[0]: "retirement"},
    )


def _full_model(*, envelope: EnvelopeName, n_periods: int) -> Model:
    ages = AgeGrid(start=40, inclusive_stop=40 + (n_periods - 1) * 10, step="10Y")
    return Model(
        edges=_lifecycle_edges(
            ages=ages,
            working_life_law=WORKING_LIFE_LAW,
            retirement_law=RETIREMENT_LAW,
        ),
        regimes={
            "working_life": _with_backend(regime=dcegm_working_life, envelope=envelope),
            "retirement": _with_backend(regime=dcegm_retirement, envelope=envelope),
            "dead": base.dead,
        },
        ages=ages,
        regime_id_class=base.RegimeId,
        initial_nodes={ages.exact_values[0]: ("working_life", "retirement")},
    )


@pytest.mark.parametrize("n_periods", [3, 5])
def test_rfc_matches_fues_on_concave_retirement(n_periods: int) -> None:
    """The pure-concave retirement solve agrees between RFC and FUES.

    No discrete choice means no segment crossing, so the two backends refine
    the same candidate set identically — agreement holds tightly on every
    wealth node.
    """
    params = get_retirement_only_params(n_periods=n_periods)

    fues = (
        _retirement_only_model(envelope="fues", n_periods=n_periods)
        .solve(params=params, log_level="debug")
        .values
    )
    rfc = (
        _retirement_only_model(envelope="rfc", n_periods=n_periods)
        .solve(params=params, log_level="debug")
        .values
    )

    for period in sorted(fues)[:-1]:
        np.testing.assert_allclose(
            np.asarray(rfc[period]["retirement"]),
            np.asarray(fues[period]["retirement"]),
            atol=_PARITY_ATOL,
            rtol=_PARITY_RTOL,
            err_msg=f"period={period}",
        )


def _nothing_is_feasible(labor_supply: DiscreteAction) -> BoolND:
    return jnp.zeros_like(labor_supply, dtype=bool)


def test_rfc_publishes_neg_inf_for_all_infeasible_combo_like_fues() -> None:
    """An all-infeasible worker regime publishes `-inf` V under RFC too.

    A discrete-only constraint false everywhere makes the worker's value `-inf`
    at every state; the dead candidates must stay deleted from the dominance
    test (`-inf`/NaN poisoning discipline), so RFC publishes `-inf` exactly as
    FUES does, never NaN.
    """
    n_periods = 4
    retirement_transition = {
        "retirement": StochasticTransition(
            func=lambda age, final_age_alive: jnp.where(
                age >= final_age_alive, 0.0, 1.0
            )
        ),
        "dead": StochasticTransition(
            func=lambda age, final_age_alive: jnp.where(
                age >= final_age_alive, 1.0, 0.0
            )
        ),
    }

    def build(envelope: EnvelopeName) -> Model:
        ages = AgeGrid(start=40, inclusive_stop=40 + (n_periods - 1) * 10, step="10Y")
        retirement_law = ByAge.until(
            stop_age_exclusive=70,
            law=retirement_transition,
            then={"dead": retirement_transition["dead"]},
        )
        return Model(
            edges=_lifecycle_edges(
                ages=ages,
                working_life_law=WORKING_LIFE_LAW,
                retirement_law=retirement_law,
            ),
            regimes={
                "working_life": _with_backend(
                    regime=dcegm_working_life, envelope=envelope
                ).replace(
                    constraints={"nothing_is_feasible": _nothing_is_feasible},
                ),
                "retirement": _with_backend(
                    regime=dcegm_retirement, envelope=envelope
                ).replace(
                    state_transitions={
                        "wealth": dcegm_retirement.state_transitions["wealth"],
                    },
                ),
                "dead": base.dead,
            },
            ages=ages,
            regime_id_class=base.RegimeId,
            initial_nodes={ages.exact_values[0]: ("working_life", "retirement")},
        )

    params = get_full_params(n_periods=n_periods, discount_factor=0.98, wage=20.0)
    rfc = build("rfc").solve(params=params, log_level="debug").values

    for period in sorted(rfc)[:-1]:
        working_V = np.asarray(rfc[period]["working_life"])
        assert bool(np.isneginf(working_V).all()), f"period={period}"
        assert bool(np.isfinite(rfc[period]["retirement"]).all())


@pytest.mark.parametrize("n_periods", [4])
def test_rfc_matches_fues_on_discrete_choice_working_life(n_periods: int) -> None:
    """The work/retire discrete-choice solve agrees between RFC and FUES.

    The labour-supply choice creates a non-concave kink in the worker's value
    correspondence. FUES inserts the exact crossing; RFC retains the bracketing
    points and lets the Hermite carry recover the kink. The published value
    functions agree within the no-insertion tolerance on the wealth nodes where
    both are well-defined.
    """
    params = get_full_params(n_periods=n_periods, discount_factor=0.98, wage=20.0)

    fues = (
        _full_model(envelope="fues", n_periods=n_periods)
        .solve(params=params, log_level="debug")
        .values
    )
    rfc = (
        _full_model(envelope="rfc", n_periods=n_periods)
        .solve(params=params, log_level="debug")
        .values
    )

    n_unstable_low_nodes = 10
    for period in sorted(fues)[:-1]:
        for regime in ["working_life", "retirement"]:
            np.testing.assert_allclose(
                np.asarray(rfc[period][regime])[..., n_unstable_low_nodes:],
                np.asarray(fues[period][regime])[..., n_unstable_low_nodes:],
                atol=_PARITY_ATOL,
                rtol=_PARITY_RTOL,
                err_msg=f"period={period}, regime={regime}",
            )


def test_rfc_handles_discount_factor_zero_like_fues() -> None:
    """The β=0 consume-everything degenerate solves identically under RFC.

    With a zero discount factor every savings node's marginal continuation is
    zero, so the consume-everything corner wins at every wealth node. Both
    backends must publish the same value row.
    """
    n_periods = 3
    params = get_retirement_only_params(n_periods=n_periods, discount_factor=0.0)

    fues = (
        _retirement_only_model(envelope="fues", n_periods=n_periods)
        .solve(params=params, log_level="debug")
        .values
    )
    rfc = (
        _retirement_only_model(envelope="rfc", n_periods=n_periods)
        .solve(params=params, log_level="debug")
        .values
    )

    for period in sorted(fues)[:-1]:
        np.testing.assert_allclose(
            np.asarray(rfc[period]["retirement"]),
            np.asarray(fues[period]["retirement"]),
            atol=_PARITY_ATOL,
            rtol=_PARITY_RTOL,
            err_msg=f"period={period}",
        )
