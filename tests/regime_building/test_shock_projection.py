"""An observed shock has one law at the source and at the landing state."""

import importlib
import importlib.util
import re
from collections.abc import Callable
from fractions import Fraction
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

from _lcm.grids import Grid
from _lcm.shock_registry import ShockBinding, create_shock_registry
from _lcm.typing import DataclassInstance
from lcm import (
    CollectiveUtility,
    CompositionAction,
    Consent,
    Counterparty,
    Destination,
    DiscreteGrid,
    InitialNodes,
    IrregSpacedGrid,
    LinSpacedGrid,
    Model,
    MutualConsent,
    PCOnActions,
    PCOnWeight,
    Periods,
    Phased,
    Regime,
    Transfer,
    categorical,
)
from lcm.exceptions import RegimeInitializationError, ShockDeclarationError
from lcm.shocks import (
    Discrete,
    Law,
    Normal,
    Product,
    ShockGroup,
    UserNodes,
)
from lcm.typing import BoolND, ContinuousState, DiscreteState, FloatND, ScalarInt
from tests.conftest import DECIMAL_PRECISION


@categorical(ordered=True)
class _Outcome:
    low: ScalarInt
    high: ScalarInt


def _probabilities(state: ContinuousState) -> FloatND:
    high = 0.25 + state / 4
    return jnp.stack((1 - high, high))


def _discrete_probabilities(state: DiscreteState) -> FloatND:
    high = 0.25 + state / 4
    return jnp.stack((1 - high, high))


def _payoff(eps: ScalarInt) -> FloatND:
    return 1.0 * eps


def _identity(state: ContinuousState) -> FloatND:
    return state


def _changed(state: ContinuousState) -> FloatND:
    return state / 2


def _binding(
    *, grid: Grid | None = None, probabilities: Callable[..., FloatND] = _probabilities
) -> ShockBinding:
    regime = Regime(
        states={"state": grid or LinSpacedGrid(start=0, stop=1, n_points=2)},
        functions={"utility": _payoff},
        shocks=("innovation",),
    )
    return create_shock_registry(
        shocks=frozendict(
            {
                "innovation": ShockGroup(
                    shocks={"eps": Discrete(categories=_Outcome, probs=probabilities)},
                    nodes=Product(),
                )
            }
        ),
        regimes=frozendict({"alive": regime}),
        legacy_regimes=frozendict({"alive": regime}),
        model_states=frozendict(),
    ).bindings["alive", "solve", "innovation"]


def _validator() -> Callable[..., None]:
    assert importlib.util.find_spec("_lcm.shock_projection") is not None, (
        "Observed law admission must be implemented."
    )
    return cast(
        "Callable[..., None]",
        importlib.import_module("_lcm.shock_projection").validate_observed_laws,
    )


def test_formation_only_declaration_is_not_a_raw_read() -> None:
    """A raw stay problem ignores a partner law declared solely for formation."""
    binding = _binding()
    _validator()(
        source="home",
        target="alive",
        physical_inputs=frozenset(),
        source_physical_inputs=frozenset({"eps"}),
        projection=frozendict({"state": _changed}),
        source_bindings=frozendict({"innovation": binding}),
        target_bindings=frozendict({"innovation": binding}),
        source_domains=binding.state_domains,
        target_domains=binding.state_domains,
    )


def _off_grid_change(state: ContinuousState) -> FloatND:
    return jnp.where((state == 0) | (state == 1), state, state + 1)


def _discarded_computation(state: ContinuousState) -> FloatND:
    unused = state * 2  # noqa: F841 - discarded equation must not certify continuous identity
    return state


def _identity_through_helper(mapped: FloatND) -> FloatND:
    return mapped


def _finite_identity(state: DiscreteState) -> ScalarInt:
    return jnp.where(state == 0, jnp.int32(0), jnp.int32(1))


def _finite_swap(state: DiscreteState) -> ScalarInt:
    return jnp.int32(1) - state


def _parameter_probabilities(*, state: ContinuousState, p: FloatND) -> FloatND:
    high = p + state / 4
    return jnp.stack((1 - high, high))


@pytest.mark.parametrize("project", [_off_grid_change, _discarded_computation])
def test_continuous_identity_is_not_a_grid_node_comparison(
    project: Callable[..., FloatND],
) -> None:
    """Off-grid changes and discarded equations cannot prove continuous identity."""
    binding = _binding()
    with pytest.raises(ShockDeclarationError, match=r"'eps'.*'alive'.*state 'state'"):
        _validator()(
            source="home",
            target="alive",
            physical_inputs=frozenset({"eps"}),
            source_physical_inputs=frozenset({"eps"}),
            projection=frozendict({"state": project}),
            source_bindings=frozendict({"innovation": binding}),
            target_bindings=frozendict({"innovation": binding}),
            source_domains=binding.state_domains,
            target_domains=binding.state_domains,
        )


def test_effective_helper_composition_preserves_direct_return() -> None:
    """The complete effective projection, including helpers, is the proof agent."""
    binding = _binding()
    _validator()(
        source="home",
        target="alive",
        physical_inputs=frozenset({"eps"}),
        source_physical_inputs=frozenset({"eps"}),
        projection=frozendict({"state": _identity_through_helper}),
        projection_functions=frozendict({"mapped": _identity}),
        source_bindings=frozendict({"innovation": binding}),
        target_bindings=frozendict({"innovation": binding}),
        source_domains=binding.state_domains,
        target_domains=binding.state_domains,
    )


@pytest.mark.parametrize("preserves", [True, False])
def test_discrete_identity_checks_the_complete_code_domain(*, preserves: bool) -> None:
    """Every valid code must map to itself under the same physical-value codec."""
    binding = _binding(
        grid=DiscreteGrid(values=jnp.array([10.0, 20.0])),
        probabilities=_discrete_probabilities,
    )
    kwargs = {
        "source": "home",
        "target": "alive",
        "physical_inputs": frozenset({"eps"}),
        "source_physical_inputs": frozenset({"eps"}),
        "projection": frozendict(
            {"state": _finite_identity if preserves else _finite_swap}
        ),
        "source_bindings": frozendict({"innovation": binding}),
        "target_bindings": frozendict({"innovation": binding}),
        "source_domains": binding.state_domains,
        "target_domains": binding.state_domains,
    }
    if preserves:
        _validator()(**kwargs)
    else:
        with pytest.raises(
            ShockDeclarationError, match=r"'eps'.*'alive'.*state 'state'"
        ):
            _validator()(**kwargs)


def test_matching_codes_with_different_value_domains_are_refused() -> None:
    """Equal integer positions cannot hide different physical state domains."""
    source = _binding(
        grid=DiscreteGrid(values=jnp.array([10.0, 20.0])),
        probabilities=_discrete_probabilities,
    )
    target = _binding(
        grid=DiscreteGrid(values=jnp.array([10.0, 30.0])),
        probabilities=_discrete_probabilities,
    )
    with pytest.raises(
        ShockDeclarationError,
        match=r"'eps'.*'alive'.*(functions or parameters|state 'state')",
    ):
        _validator()(
            source="home",
            target="alive",
            physical_inputs=frozenset({"eps"}),
            source_physical_inputs=frozenset({"eps"}),
            projection=frozendict({"state": _finite_identity}),
            source_bindings=frozendict({"innovation": source}),
            target_bindings=frozendict({"innovation": target}),
            source_domains=source.state_domains,
            target_domains=target.state_domains,
        )


def test_matching_parameter_values_cannot_replace_binding_identity() -> None:
    """A shared partition needs the same runtime operand path, not a sampled value."""
    binding = _binding(probabilities=_parameter_probabilities)
    with pytest.raises(
        ShockDeclarationError, match=r"'eps'.*'alive'.*functions or parameters"
    ):
        _validator()(
            source="home",
            target="alive",
            physical_inputs=frozenset({"eps"}),
            source_physical_inputs=frozenset({"eps"}),
            projection=frozendict({"state": _identity}),
            source_bindings=frozendict({"innovation": binding}),
            target_bindings=frozendict({"innovation": binding}),
            source_domains=binding.state_domains,
            target_domains=binding.state_domains,
            source_parameter_paths=frozendict({"innovation__p": ("source", "p")}),
            target_parameter_paths=frozendict({"innovation__p": ("target", "p")}),
        )


def test_target_only_hidden_category_has_no_source_partition() -> None:
    """A permission to reference a group does not create a source category read."""
    binding = _binding()
    _validator()(
        source="home",
        target="alive",
        physical_inputs=frozenset({"eps"}),
        source_physical_inputs=frozenset(),
        projection=frozendict({"state": _changed}),
        source_bindings=frozendict({"innovation": binding}),
        target_bindings=frozendict({"innovation": binding}),
        source_domains=binding.state_domains,
        target_domains=binding.state_domains,
    )


def _helper_probabilities(share: FloatND) -> FloatND:
    return jnp.stack((1 - share, share))


def _share(state: ContinuousState) -> FloatND:
    return 0.25 + state / 4


def _different_share(state: ContinuousState) -> FloatND:
    return 0.25 + state / 8


def test_phase_specific_law_helper_bindings_must_match() -> None:
    """A shared group declaration does not equate different phase helper bodies."""
    from dataclasses import replace  # noqa: PLC0415

    base = _binding()
    group = ShockGroup(
        shocks={"eps": Discrete(categories=_Outcome, probs=_helper_probabilities)},
        nodes=Product(),
    )
    source = replace(base, group=group, functions=frozendict({"share": _share}))
    target = replace(
        base, group=group, functions=frozendict({"share": _different_share})
    )
    with pytest.raises(
        ShockDeclarationError, match=r"'eps'.*'alive'.*functions or parameters"
    ):
        _validator()(
            source="home",
            target="alive",
            physical_inputs=frozenset({"eps"}),
            source_physical_inputs=frozenset({"eps"}),
            projection=frozendict({"state": _identity}),
            source_bindings=frozendict({"innovation": source}),
            target_bindings=frozendict({"innovation": target}),
            source_domains=source.state_domains,
            target_domains=target.state_domains,
        )


def _effectful_identity(state: ContinuousState) -> FloatND:
    import jax  # noqa: PLC0415

    jax.debug.print("state={state}", state=state)
    return state


def test_effectful_projection_is_not_an_identity_proof() -> None:
    """An effectful staged projection cannot certify shared-partition identity."""
    binding = _binding()
    with pytest.raises(ShockDeclarationError, match=r"'eps'.*'alive'.*state 'state'"):
        _validator()(
            source="home",
            target="alive",
            physical_inputs=frozenset({"eps"}),
            source_physical_inputs=frozenset({"eps"}),
            projection=frozendict({"state": _effectful_identity}),
            source_bindings=frozendict({"innovation": binding}),
            target_bindings=frozendict({"innovation": binding}),
            source_domains=binding.state_domains,
            target_domains=binding.state_domains,
        )


def _failing_projection(state: ContinuousState) -> FloatND:
    del state
    raise RuntimeError("projection bug")


def test_a_failing_projection_names_its_error_instead_of_an_unproved_identity() -> None:
    """A projection that fails for a reason other than tracing surfaces the cause."""
    binding = _binding()
    with pytest.raises(
        ShockDeclarationError,
        match=r"'_failing_projection'.*RuntimeError: projection bug",
    ):
        _validator()(
            source="home",
            target="alive",
            physical_inputs=frozenset({"eps"}),
            source_physical_inputs=frozenset({"eps"}),
            projection=frozendict({"state": _failing_projection}),
            source_bindings=frozendict({"innovation": binding}),
            target_bindings=frozendict({"innovation": binding}),
            source_domains=binding.state_domains,
            target_domains=binding.state_domains,
        )


def _branching_identity(state: ContinuousState) -> FloatND:
    if state > 2:  # A Python branch refuses abstract tracing.
        return state + 1
    return state


def test_an_untraceable_projection_is_an_unproved_identity() -> None:
    """A projection JAX refuses to trace proves nothing and is refused as such."""
    binding = _binding()
    with pytest.raises(ShockDeclarationError, match=r"'eps'.*'alive'.*state 'state'"):
        _validator()(
            source="home",
            target="alive",
            physical_inputs=frozenset({"eps"}),
            source_physical_inputs=frozenset({"eps"}),
            projection=frozendict({"state": _branching_identity}),
            source_bindings=frozendict({"innovation": binding}),
            target_bindings=frozendict({"innovation": binding}),
            source_domains=binding.state_domains,
            target_domains=binding.state_domains,
        )


def _wide_probabilities(state: DiscreteState) -> FloatND:
    high = jnp.where(state == 0, 0.25, 0.5)
    return jnp.stack((1 - high, high))


def _bitwise_identity(state: DiscreteState) -> ScalarInt:
    return state | 0


@pytest.mark.parametrize("direct", [False, True])
def test_large_finite_domains_need_a_direct_identity_proof(*, direct: bool) -> None:
    """Bound exhaustive build-time work while admitting a direct return at any size."""
    import numpy as np  # noqa: PLC0415

    binding = _binding(
        grid=DiscreteGrid(values=np.arange(5000, dtype=np.int32)),
        probabilities=_wide_probabilities,
    )
    kwargs = {
        "source": "home",
        "target": "alive",
        "physical_inputs": frozenset({"eps"}),
        "source_physical_inputs": frozenset({"eps"}),
        "projection": frozendict({"state": _identity if direct else _bitwise_identity}),
        "source_bindings": frozendict({"innovation": binding}),
        "target_bindings": frozendict({"innovation": binding}),
        "source_domains": binding.state_domains,
        "target_domains": binding.state_domains,
    }
    if direct:
        _validator()(**kwargs)
    else:
        with pytest.raises(
            ShockDeclarationError, match=r"'eps'.*'alive'.*state 'state'"
        ):
            _validator()(**kwargs)


# A household `pair` (assets, skill) dissolves: each member lands alone with half the
# assets and keeps skill. The husband's destination draws group `bonuses` and pays
# assets + bonus. The pair draws `bonuses` too and his stay payoff reads it.
_ASSETS = np.array([2.0, 4.0, 6.0])
_SKILL = np.array([1.0, 2.0])
_Z = np.array([-1.5, 0.0, 1.0])
_W = np.array([0.25, 0.5, 0.25])


@categorical(ordered=False)
class _PairIds:
    pair: ScalarInt
    alone_f: ScalarInt
    alone_m: ScalarInt


@categorical(ordered=False)
class _FormationIds:
    single_f: ScalarInt
    single_m: ScalarInt
    couple: ScalarInt


@categorical(ordered=True)
class _Theta:
    low: ScalarInt
    high: ScalarInt


def _half(assets: ContinuousState) -> ContinuousState:
    return 0.5 * assets


def _keep_assets(assets: ContinuousState) -> ContinuousState:
    return assets


def _keep_skill(skill: ContinuousState) -> ContinuousState:
    return skill


def _wife_stay(assets: ContinuousState) -> FloatND:
    return 10.0 + 0.0 * assets


def _husband_stay(*, assets: ContinuousState, bonus: FloatND) -> FloatND:
    return 5.0 + 0.5 * bonus + 0.0 * assets


def _wife_stay_bargained(*, assets: ContinuousState, theta: DiscreteState) -> FloatND:
    return 10.0 + 0.0 * assets + 0.0 * theta


def _husband_stay_bargained(
    *, assets: ContinuousState, bonus: FloatND, theta: DiscreteState
) -> FloatND:
    return 5.0 + 0.5 * bonus + 0.0 * assets + 0.0 * theta


def _alone_f(*, assets: ContinuousState, skill: ContinuousState) -> FloatND:
    return 0.0 * assets + 0.0 * skill


def _alone_m(
    *, assets: ContinuousState, skill: ContinuousState, bonus: FloatND
) -> FloatND:
    return assets + bonus + 0.0 * skill


def _bonus_seen(bonus: FloatND) -> BoolND:
    return bonus > -100.0


def _mean_from_assets(assets: ContinuousState) -> FloatND:
    return assets


def _mean_from_skill(skill: ContinuousState) -> FloatND:
    return 2.0 * skill


def _spread_from_skill(skill: ContinuousState) -> FloatND:
    return skill


def _bonuses(law: Law) -> ShockGroup:
    return ShockGroup(
        shocks={"bonus": law}, nodes=UserNodes(nodes=_Z[:, None], weights=_W)
    )


def _dissolving_pair(*, law: Law, rule: str = "unilateral") -> Model:
    """The pair; `rule` adds a renegotiation or an availability reading the shock."""
    assets = IrregSpacedGrid(points=_ASSETS)
    skill = IrregSpacedGrid(points=_SKILL)
    landing = IrregSpacedGrid(points=_ASSETS / 2)
    projection = {"assets": _half, "skill": _keep_skill}
    bargained = rule == "renegotiate"
    return Model(
        regimes={
            "pair": Regime(
                states={
                    "assets": assets,
                    "skill": skill,
                    **(
                        {"theta": DiscreteGrid(category_class=_Theta)}
                        if bargained
                        else {}
                    ),
                },
                functions={
                    "utility": CollectiveUtility(
                        utilities={
                            "m": _husband_stay_bargained
                            if bargained
                            else _husband_stay,
                            "f": _wife_stay_bargained if bargained else _wife_stay,
                        },
                        tie_order=("f", "m"),
                    )
                },
                composition_action=CompositionAction(
                    destinations={
                        "f": Destination(regime="alone_f", projection=projection),
                        "m": Destination(regime="alone_m", projection=projection),
                    },
                    rule=PCOnWeight(state="theta", tie="leave", increasing_favours="f")
                    if bargained
                    else PCOnActions(tie="leave"),
                    available=_bonus_seen if rule == "available" else None,
                ),
                shocks=("bonuses",),
            ),
            "alone_f": Regime(
                states={"skill": skill, "assets": landing},
                functions={"utility": _alone_f},
            ),
            "alone_m": Regime(
                states={"skill": skill, "assets": landing},
                functions={"utility": _alone_m},
                shocks=("bonuses",),
            ),
        },
        edges={},
        shocks={"bonuses": _bonuses(law)},
        n_periods=1,
        regime_id_class=_PairIds,
        initial_nodes=InitialNodes(by_period={0: ("pair",)}),
    )


def _single(*, assets: ContinuousState, skill: ContinuousState) -> FloatND:
    return 1.0 + 0.0 * assets + 0.0 * skill


def _single_seeing_bonus(
    *, assets: ContinuousState, skill: ContinuousState, bonus: FloatND
) -> FloatND:
    return 1.0 + 0.5 * bonus + 0.0 * assets + 0.0 * skill


def _couple_f(
    *, assets: ContinuousState, skill: ContinuousState, bonus: FloatND
) -> FloatND:
    return 3.0 + 0.0 * assets + 0.0 * skill + 0.0 * bonus


def _formation(*, law: Law) -> Model:
    """A single man marries by consent into a couple that draws `bonuses`."""
    assets = IrregSpacedGrid(points=_ASSETS)
    skill = IrregSpacedGrid(points=_SKILL)
    return Model(
        regimes={
            "single_f": Regime(
                states={"skill": skill, "assets": assets},
                functions={"utility": _single},
            ),
            "single_m": Regime(
                states={"skill": skill, "assets": assets},
                functions={"utility": _single_seeing_bonus},
                shocks=("bonuses",),
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="couple",
                            role="m",
                            projection={"assets": _half, "skill": _keep_skill},
                        )
                    },
                    rule=Consent(
                        counterparty=Counterparty(
                            regime="single_f",
                            role="f",
                            projection={"assets": _keep_assets, "skill": _keep_skill},
                        )
                    ),
                ),
            ),
            "couple": Regime(
                states={"skill": skill, "assets": IrregSpacedGrid(points=_ASSETS / 2)},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _alone_m, "f": _couple_f}, tie_order=("f", "m")
                    )
                },
                shocks=("bonuses",),
            ),
        },
        edges={},
        shocks={"bonuses": _bonuses(law)},
        n_periods=1,
        regime_id_class=_FormationIds,
        initial_nodes=InitialNodes(by_period={0: ("single_m", "single_f", "couple")}),
    )


def _model(*, law: Law, rule: str) -> Model:
    if rule == "consent":
        return _formation(law=law)
    return _dissolving_pair(law=law, rule=rule)


_MEAN_FROM_ASSETS = Normal(mu=_mean_from_assets, sigma=1.0)


@pytest.mark.parametrize(
    ("law", "rule"),
    [(_MEAN_FROM_ASSETS, "unilateral")],
    ids=["shared-normal"],
)
def test_observed_law_reading_a_state_the_composition_action_changes_is_refused(
    *, law: Law, rule: str
) -> None:
    """The source's decision and the landing would read the draw under two laws."""
    source, target = (
        ("single_m", "couple") if rule == "consent" else ("pair", "alone_m")
    )
    with pytest.raises(
        ShockDeclarationError,
        match=rf"'{source}'.*'bonus'.*'bonuses'.*'{target}'.*'assets'.*"
        rf"Draw 'bonus' in '{source}'",
    ):
        _model(law=law, rule=rule)


def test_observed_law_reading_only_kept_states_has_one_law() -> None:
    """Mean and spread read skill, which separation keeps, so the draw has one law.

    The husband's value is sum_k w_k max(5 + b_k / 2, a / 2 + b_k) with
    b_k = 2 s + s z_k.
    """
    model = _dissolving_pair(law=Normal(mu=_mean_from_skill, sigma=_spread_from_skill))
    values = np.asarray(model.solve(params={}, log_level="off").values[0]["pair"])
    bonus = 2 * _SKILL[:, None] + _SKILL[:, None] * _Z
    expected = np.maximum(5 + bonus / 2, _ASSETS[:, None, None] / 2 + bonus) @ _W
    np.testing.assert_allclose(values[..., 1], expected, rtol=1e-6)


# A single woman (edu_f) draws a marriage offer (offer_edu, probabilities 0.3 / 0.7)
# and forms a couple by consent, landing with edu_m = offer_edu. Only the couple draws
# the husband's shock; the formation observes it, and its law reads edu_m: a job with
# probability 0.2 + 0.6 edu_m (literal nodes), or a wage N(-0.5 + 2 edu_m, 1) on nodes
# that move with edu_m. The law exists at the landing state alone.
_OFFER_PROBS = np.array([0.3, 0.7])


def _offer_probs() -> FloatND:
    return jnp.asarray(_OFFER_PROBS)


def _job_probs(edu_m: DiscreteState) -> FloatND:
    high = 0.2 + 0.6 * edu_m
    return jnp.stack((1 - high, high))


def _wage_mean(edu_m: DiscreteState) -> FloatND:
    return -0.5 + 2.0 * edu_m


def _keep_edu_f(edu_f: DiscreteState) -> ScalarInt:
    return edu_f


def _husband_from_offer(offer_edu: ScalarInt) -> ScalarInt:
    return offer_edu


def _stay_job(edu_f: DiscreteState) -> FloatND:
    return 1.8 + 0.0 * edu_f


def _stay_wage(edu_f: DiscreteState) -> FloatND:
    return 1.0 + 0.0 * edu_f


def _single_man(edu: DiscreteState) -> FloatND:
    return 0.5 + 0.0 * edu


def _wife_job(
    *, edu_f: DiscreteState, edu_m: DiscreteState, job_m: ScalarInt
) -> FloatND:
    return 1.0 + 1.5 * job_m + 0.0 * edu_f + 0.0 * edu_m


def _husband_job(*, edu_m: DiscreteState, job_m: ScalarInt) -> FloatND:
    return 1.0 + 2.0 * job_m + 0.0 * edu_m


def _wife_wage(
    *, edu_f: DiscreteState, edu_m: DiscreteState, wage_m: FloatND
) -> FloatND:
    return wage_m + 0.0 * edu_f + 0.0 * edu_m


def _husband_wage(*, edu_m: DiscreteState, wage_m: FloatND) -> FloatND:
    return 10.0 + 0.0 * wage_m + 0.0 * edu_m


def _destination_law_formation(*, shock: str) -> Model:
    binary = DiscreteGrid(values=jnp.arange(2))
    if shock == "job_m":
        group = ShockGroup(
            shocks={"job_m": Discrete(categories=_Outcome, probs=_job_probs)}
        )
        stay, wife, husband = _stay_job, _wife_job, _husband_job
    else:
        group = ShockGroup(
            shocks={"wage_m": Normal(mu=_wage_mean, sigma=1.0)},
            nodes=UserNodes(nodes=_Z[:, None], weights=_W),
        )
        stay, wife, husband = _stay_wage, _wife_wage, _husband_wage
    return Model(
        regimes={
            "single_f": Regime(
                states={"edu_f": binary},
                functions={"utility": stay},
                shocks=("marriage",),
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="couple",
                            role="f",
                            projection={
                                "edu_f": _keep_edu_f,
                                "edu_m": _husband_from_offer,
                            },
                        )
                    },
                    rule=Consent(
                        counterparty=Counterparty(
                            regime="single_m",
                            role="m",
                            projection={"edu": _husband_from_offer},
                        )
                    ),
                    observes=("offer_edu", shock),
                ),
            ),
            "single_m": Regime(
                states={"edu": binary}, functions={"utility": _single_man}
            ),
            "couple": Regime(
                states={"edu_m": binary, "edu_f": binary},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": husband, "f": wife}, tie_order=("f", "m")
                    )
                },
                shocks=("jobs_m",),
            ),
        },
        edges={},
        shocks={
            "marriage": ShockGroup(
                shocks={"offer_edu": Discrete(categories=_Outcome, probs=_offer_probs)}
            ),
            "jobs_m": group,
        },
        n_periods=1,
        regime_id_class=_FormationIds,
        initial_nodes=InitialNodes(by_period={0: ("single_f", "single_m", "couple")}),
    )


@pytest.mark.parametrize(("shock", "expected"), [("job_m", 2.234), ("wage_m", 1.4375)])
def test_observed_law_of_a_group_only_the_destination_draws_is_the_landing_law(
    *, shock: str, expected: float
) -> None:
    """The wife's value is sum_o P(o) E[max(stay, couple) | edu_m = o]: for the job,
    0.3 (0.2 * 2.5 + 0.8 * 1.8) + 0.7 (0.8 * 2.5 + 0.2 * 1.8) = 2.234; for the wage,
    0.3 * 1 + 0.7 sum_k w_k max(1, 1.5 + z_k) = 1.4375. A mover's observed draw is
    the couple's draw."""
    model = _destination_law_formation(shock=shock)
    values = np.asarray(model.solve(params={}, log_level="off").values[0]["single_f"])
    np.testing.assert_allclose(values, expected, rtol=1e-6)

    n = 200
    frame = model.simulate(
        params={},
        initial_conditions={
            "period": jnp.zeros(n, dtype=jnp.int32),
            "regime_id": jnp.zeros(n, dtype=jnp.int32),
            "edu_f": jnp.arange(n, dtype=jnp.int32) % 2,
            "edu": jnp.zeros(n, dtype=jnp.int32),
            "edu_m": jnp.zeros(n, dtype=jnp.int32),
        },
        seed=11,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)
    movers = frame[frame["regime_name"] == "couple"]
    assert len(movers) > 0
    np.testing.assert_array_equal(movers[shock], movers[f"source__{shock}"])


# A pair of members f and m separates under PCOnActions when the observed shock g is
# high. Only the destinations draw g, with Pr(high) = 2/3 at x = 0 and 1/3 at x = 1.
# Staying pays 0.5 and landing pays g, so with one law of Pr(high) = 2/3 at both
# landings each member's value is 2/3 + 1/3 * 0.5 = 5/6.
@categorical(ordered=False)
class _SeparateIds:
    pair: ScalarInt
    q1: ScalarInt
    q2: ScalarInt


@categorical(ordered=False)
class _SharedIds:
    pair: ScalarInt
    q: ScalarInt


@categorical(ordered=False)
class _CoupleIds:
    pair: ScalarInt
    couple: ScalarInt


_X = DiscreteGrid(values=jnp.asarray([0, 1]))


def _g_by_landing(x: DiscreteState) -> FloatND:
    high = jnp.where(x == 0, 2.0 / 3.0, 1.0 / 3.0)
    return jnp.stack((1.0 - high, high))


def _g_flat_reading_x(x: DiscreteState) -> FloatND:
    return jnp.stack((1.0 / 3.0 + 0.0 * x, 2.0 / 3.0 + 0.0 * x))


def _g_flat() -> FloatND:
    return jnp.asarray([1.0 / 3.0, 2.0 / 3.0])


def _g_by_level(level: FloatND) -> FloatND:
    return jnp.stack((1.0 - level, level))


def _level(x: DiscreteState) -> FloatND:
    return jnp.where(x == 0, 2.0 / 3.0, 1.0 / 3.0)


def _same_level(x: DiscreteState) -> FloatND:
    return jnp.where(x < 1, 2.0 / 3.0, 1.0 / 3.0)


def _stay() -> FloatND:
    return jnp.asarray(0.5)


def _land(*, g: ScalarInt, x: DiscreteState) -> FloatND:
    return 1.0 * g + 0.0 * x


def _land_f(*, g: ScalarInt, x: DiscreteState) -> FloatND:
    return 1.0 * g + 0.0 * x


def _land_m(*, g: ScalarInt, x: DiscreteState) -> FloatND:
    return 1.0 * g + 0.0 * x


def _to_zero() -> ScalarInt:
    return jnp.int32(0)


def _also_to_zero() -> ScalarInt:
    return jnp.int32(0)


def _to_one() -> ScalarInt:
    return jnp.int32(1)


def _to_y(y: DiscreteState) -> ScalarInt:
    return y


def _from_s(s: FloatND) -> ScalarInt:
    return jnp.rint(s).astype(jnp.int32)


def _no_transfer() -> FloatND:
    return jnp.asarray(0.0)


def _separating_pair(
    *,
    layout: str,
    projections: tuple[Callable[..., ScalarInt], Callable[..., ScalarInt]],
    probs: Callable[..., FloatND] = _g_by_landing,
    order: str = "fm",
    source_state: bool = False,
    levels: tuple[Callable[..., FloatND], Callable[..., FloatND]] | None = None,
    transfer: Transfer | None = None,
    phased_f: bool = False,
) -> Model:
    """Members f and m of `pair` land by `projections`; only destinations draw g.

    `layout` is `two_regimes` (q1, q2), `one_regime` (both into q) or `couple` (both
    into one couple regime). `levels` are the landing regimes' helpers `level`,
    for a law that reads it. With `source_state`, `pair` has a state y that the
    projections may read. With `transfer`, the rule is mutual consent with it.
    With `phased_f`, f's projection is `Phased`, the same in both phases.
    """
    f_to, m_to = projections

    def landing(index: int) -> Regime:
        helper = {} if levels is None else {"level": levels[index]}
        return Regime(
            states={"x": _X}, functions={"utility": _land, **helper}, shocks=("gg",)
        )

    others: dict[str, Regime]
    if layout == "couple":
        destinations = {
            "f": Destination(regime="couple", role="f", projection={"x": f_to}),
            "m": Destination(regime="couple", role="m", projection={"x": m_to}),
        }
        others = {
            "couple": Regime(
                states={"x": _X},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _land_m, "f": _land_f}, tie_order=("f", "m")
                    )
                },
                shocks=("gg",),
            )
        }
        ids: type[DataclassInstance] = _CoupleIds
    elif layout == "one_regime":
        destinations = {
            "f": Destination(regime="q", projection={"x": f_to}),
            "m": Destination(regime="q", projection={"x": m_to}),
        }
        others = {"q": landing(0)}
        ids = _SharedIds
    else:
        destinations = {
            "f": Destination(regime="q1", projection={"x": f_to}),
            "m": Destination(regime="q2", projection={"x": m_to}),
        }
        others = {"q1": landing(0), "q2": landing(1)}
        ids = _SeparateIds
    if phased_f:
        destinations["f"] = Destination(
            regime=destinations["f"].regime,
            role=destinations["f"].role,
            projection=Phased(solve={"x": f_to}, simulate={"x": f_to}),
        )
    if order == "mf":
        destinations = {"m": destinations["m"], "f": destinations["f"]}
    return Model(
        n_periods=1,
        regimes={
            "pair": Regime(
                states={"y": _X} if source_state else {},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _stay, "f": _stay}, tie_order=("f", "m")
                    )
                },
                composition_action=CompositionAction(
                    destinations=destinations,
                    rule=PCOnActions()
                    if transfer is None
                    else MutualConsent(transfer=transfer),
                    observes=("g",),
                ),
            ),
            **others,
        },
        regime_id_class=ids,
        initial_nodes=InitialNodes(by_period={0: ("pair",)}),
        edges={},
        shocks={
            "gg": ShockGroup(shocks={"g": Discrete(categories=_Outcome, probs=probs)})
        },
    )


@pytest.mark.parametrize("order", ["fm", "mf"])
@pytest.mark.parametrize("layout", ["two_regimes", "one_regime"])
def test_observed_group_with_different_laws_at_two_landings_is_refused(
    *, layout: str, order: str
) -> None:
    """One draw cannot have Pr(high) 2/3 at f's landing and 1/3 at m's."""
    target = "q1" if layout == "two_regimes" else "q"
    other = "q2" if layout == "two_regimes" else "q"
    with pytest.raises(
        RegimeInitializationError,
        match=(
            rf"Regime 'pair' observes group 'gg'.*member 'f' into '{target}' with "
            rf"projection \{{'x': '_to_zero'\}}.*member 'm' into '{other}' with "
            r"projection \{'x': '_to_one'\}.*reads state 'x'.*same law at landing.*"
            r"draw 'gg' in 'pair'"
        ),
    ):
        _separating_pair(layout=layout, projections=(_to_zero, _to_one), order=order)


@pytest.mark.parametrize(
    ("layout", "projections", "probs"),
    [
        ("couple", (_to_zero, _to_zero), _g_by_landing),
        ("two_regimes", (_to_zero, _to_zero), _g_by_landing),
        ("two_regimes", (_to_zero, _to_one), _g_flat),
        ("one_regime", (_to_zero, _to_one), _g_flat),
    ],
    ids=["couple", "same-projection", "law-without-x", "law-without-x-one-regime"],
)
def test_observed_group_with_one_law_at_both_landings_has_one_draw(
    *,
    layout: str,
    projections: tuple[Callable[[], ScalarInt], Callable[[], ScalarInt]],
    probs: Callable[..., FloatND],
) -> None:
    """Both members see Pr(high) = 2/3, so each value is 2/3 + 1/3 * 0.5 = 5/6."""
    model = _separating_pair(layout=layout, projections=projections, probs=probs)
    values = np.asarray(model.solve(params={}, log_level="off").values[0]["pair"])
    np.testing.assert_allclose(values, 5 / 6, rtol=1e-6)


def test_same_projection_of_a_source_state_gives_one_law_at_both_landings() -> None:
    """Both members land at x = y, so the law is Pr(high) = 2/3 at y = 0 (value 5/6)
    and 1/3 at y = 1 (value 1/3 + 2/3 * 0.5 = 2/3), the same for both members."""
    model = _separating_pair(
        layout="two_regimes", projections=(_to_y, _to_y), source_state=True
    )
    values = np.asarray(model.solve(params={}, log_level="off").values[0]["pair"])
    np.testing.assert_allclose(values, [[5 / 6, 5 / 6], [2 / 3, 2 / 3]], rtol=1e-6)


@pytest.mark.parametrize(
    ("projections", "probs", "levels", "reason"),
    [
        (
            (_to_zero, _also_to_zero),
            _g_by_landing,
            None,
            "set by different functions",
        ),
        ((_to_zero, _to_one), _g_flat_reading_x, None, "set by different functions"),
        (
            (_to_zero, _to_zero),
            _g_by_level,
            (_level, _same_level),
            "different functions or parameters",
        ),
    ],
    ids=["equal-values", "law-ignores-x", "law-helper"],
)
def test_observed_group_law_equality_not_proved_statically_is_refused(
    *,
    projections: tuple[Callable[[], ScalarInt], Callable[[], ScalarInt]],
    probs: Callable[..., FloatND],
    levels: tuple[Callable[..., FloatND], Callable[..., FloatND]] | None,
    reason: str,
) -> None:
    """Equal laws that the static proof cannot show equal are refused conservatively."""
    with pytest.raises(
        RegimeInitializationError, match=rf"Regime 'pair' observes group 'gg'.*{reason}"
    ):
        _separating_pair(
            layout="two_regimes", projections=projections, probs=probs, levels=levels
        )


def test_observed_group_law_read_at_two_transfers_names_the_member_and_transfer() -> (
    None
):
    """Landing at x = rint(s), f's law differs between the default and a candidate."""
    transfer = Transfer(
        name="s",
        candidates=LinSpacedGrid(start=0.0, stop=1.0, n_points=2),
        default=_no_transfer,
        increasing_favours="f",
    )
    with pytest.raises(RegimeInitializationError) as error:
        _separating_pair(
            layout="two_regimes", projections=(_from_s, _from_s), transfer=transfer
        )
    message = str(error.value)
    assert "_lcm_transfer" not in message
    assert re.search(
        r"member 'f' into 'q1' with projection \{'x': '_from_s'\} at the default "
        r"transfer 's' from '_no_transfer'.*member 'f' into 'q1' with projection "
        r"\{'x': '_from_s'\} at transfer candidate s = 0\.0.*same law at both "
        r"transfers.*leave the states the law reads unchanged.*draw 'gg' in 'pair'",
        message,
    )


def test_refusal_names_the_functions_of_a_phased_projection() -> None:
    """The declaration is resolved for the phase of the reads before it is named."""
    with pytest.raises(
        RegimeInitializationError,
        match=r"member 'f' into 'q1' with projection \{'x': '_to_zero'\} and "
        r"of member 'm' into 'q2' with projection \{'x': '_to_one'\}",
    ):
        _separating_pair(
            layout="two_regimes", projections=(_to_zero, _to_one), phased_f=True
        )


@categorical(ordered=False)
class _ConsentIds:
    single_f: ScalarInt
    single_m: ScalarInt
    couple: ScalarInt


def _consent_formation() -> Model:
    """single_f forms a couple at x = 0 by consent; the counterparty single_m lands at
    x = 1. The couple and single_m both draw g by a law that reads x."""
    return Model(
        n_periods=1,
        regimes={
            "single_f": Regime(
                functions={"utility": _stay},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="couple", role="f", projection={"x": _to_zero}
                        )
                    },
                    rule=Consent(
                        counterparty=Counterparty(
                            regime="single_m", role="m", projection={"x": _to_one}
                        )
                    ),
                    observes=("g",),
                ),
            ),
            "single_m": Regime(
                states={"x": _X}, functions={"utility": _land}, shocks=("gg",)
            ),
            "couple": Regime(
                states={"x": _X},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _land_m, "f": _land_f}, tie_order=("f", "m")
                    )
                },
                shocks=("gg",),
            ),
        },
        regime_id_class=_ConsentIds,
        initial_nodes=InitialNodes(by_period={0: ("single_f",)}),
        edges={},
        shocks={
            "gg": ShockGroup(
                shocks={"g": Discrete(categories=_Outcome, probs=_g_by_landing)}
            )
        },
    )


def test_refusal_names_the_counterparty_under_consent() -> None:
    """The landing of the counterparty is named as the counterparty, with the
    projection of the consent rule's counterparty."""
    with pytest.raises(
        RegimeInitializationError,
        match=r"member 'self' into 'couple' with projection \{'x': '_to_zero'\} and "
        r"of the counterparty into 'single_m' with projection \{'x': '_to_one'\}.*"
        r"Give the member and the counterparty the same law at landing",
    ):
        _consent_formation()


# Two periods, a regime `pair` with members f and m, and a regime `single` with one
# member. Both draw group `own` (fair). Only `single` draws group `second`; its law
# reads the helper `second_high`, which is 1/3 in `single` and 2/3 in `pair`, where
# no law evaluates it. The state is one bit `kept`. In the last period every agent
# gets 20 at kept = 0 and 10 at kept = 1. In period 0 staying pays each member 3 if
# `own` is high, else 1; under the composition action both members land in `single`
# at the same kept bit, where the payoff is 2 if either group is high, else 0. The
# transition flips `kept`, and nothing is discounted. With `c` the continuation at the
# flipped bit, the members stay at (low, low), leave at (low, high) and stay where
# `own` is high, so under the law of `single` each member's value is c + 13/6:
# 73/6 at kept = 0 and 133/6 at kept = 1. The law of `pair` would give c + 7/3.
@categorical(ordered=False)
class _ProvedIds:
    pair: ScalarInt
    single: ScalarInt
    pair_last: ScalarInt
    single_last: ScalarInt


_BIT = DiscreteGrid(values=jnp.asarray([0, 1]))


def _last_payoff(kept: DiscreteState) -> FloatND:
    return 20.0 - 10.0 * kept


def _stay_payoff(own: ScalarInt) -> FloatND:
    return 1.0 + 2.0 * own


def _single_payoff(*, own: ScalarInt, second: ScalarInt) -> FloatND:
    return 2.0 * jnp.maximum(own, second)


def _second_high_in_single() -> FloatND:
    return jnp.asarray(1.0 / 3.0)


def _second_high_in_pair() -> FloatND:
    return jnp.asarray(2.0 / 3.0)


def _second_probs(second_high: FloatND) -> FloatND:
    return jnp.stack((1.0 - second_high, second_high))


def _flip(kept: DiscreteState) -> DiscreteState:
    return 1 - kept


def _same_kept(kept: DiscreteState) -> DiscreteState:
    return kept


def _proved_two_period_model() -> Model:
    """Build the two-period model whose values are proved above."""
    states = {"kept": _BIT}
    transitions = {"kept": _flip}
    landing = {"kept": _same_kept}
    return Model(
        n_periods=2,
        regimes={
            "pair": Regime(
                states=states,
                state_transitions=transitions,
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _stay_payoff, "f": _stay_payoff},
                        tie_order=("f", "m"),
                    ),
                    "second_high": _second_high_in_pair,
                },
                output_only_functions=("second_high",),
                shocks=("own_group",),
                composition_action=CompositionAction(
                    destinations={
                        "f": Destination(regime="single", projection=landing),
                        "m": Destination(regime="single", projection=landing),
                    },
                    rule=PCOnActions(),
                    observes=("own", "second"),
                ),
            ),
            "single": Regime(
                states=states,
                state_transitions=transitions,
                functions={
                    "utility": _single_payoff,
                    "second_high": _second_high_in_single,
                },
                shocks=("own_group", "second_group"),
            ),
            "pair_last": Regime(
                states=states,
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _last_payoff, "f": _last_payoff},
                        tie_order=("f", "m"),
                    )
                },
            ),
            "single_last": Regime(states=states, functions={"utility": _last_payoff}),
        },
        regime_id_class=_ProvedIds,
        initial_nodes=InitialNodes(by_period={0: ("pair",)}),
        edges={
            "pair": {"pair_last": Periods(values=(0,))},
            "single": {"single_last": Periods(values=(0,))},
        },
        shocks={
            "second_group": ShockGroup(
                shocks={"second": Discrete(categories=_Outcome, probs=_second_probs)}
            ),
            "own_group": ShockGroup(
                shocks={"own": Discrete(categories=_Outcome, probs=(0.5, 0.5))}
            ),
        },
    )


def test_pair_values_use_the_law_of_the_regime_that_draws_the_observed_group() -> None:
    """Each member of `pair` is worth 73/6 at kept = 0 and 133/6 at kept = 1; the
    last period pays 20 and 10. The law of `pair` for `second` would give 37/3 and
    67/3 instead."""
    discount = {"koopmans_aggregator": {"discount_factor": 1.0}}
    result = _proved_two_period_model().solve(
        params={"pair": discount, "single": discount}, log_level="off"
    )
    period_0 = np.asarray(result.values[0]["pair"])
    period_1 = np.asarray(result.values[1]["pair_last"])
    by_kept_0 = [float(Fraction(73, 6)), float(Fraction(133, 6))]
    by_kept_1 = [20.0, 10.0]
    assert_array_almost_equal(
        period_0,
        np.broadcast_to(np.asarray(by_kept_0)[:, None], (2, 2)),
        decimal=DECIMAL_PRECISION,
    )
    assert_array_almost_equal(
        period_1,
        np.broadcast_to(np.asarray(by_kept_1)[:, None], (2, 2)),
        decimal=DECIMAL_PRECISION,
    )


def _two_group_bindings() -> frozendict[str, ShockBinding]:
    regime = Regime(
        states={"state": LinSpacedGrid(start=0, stop=1, n_points=2)},
        functions={"utility": _payoff},
        shocks=("first", "second"),
    )
    registry = create_shock_registry(
        shocks=frozendict(
            {
                name: ShockGroup(
                    shocks={shock: Discrete(categories=_Outcome, probs=_probabilities)},
                    nodes=Product(),
                )
                for name, shock in (("first", "eps"), ("second", "eta"))
            }
        ),
        regimes=frozendict({"alive": regime}),
        legacy_regimes=frozendict({"alive": regime}),
        model_states=frozendict(),
    )
    return frozendict(
        {
            name: registry.bindings["alive", "solve", name]
            for name in ("first", "second")
        }
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_every_observed_shock_whose_law_reads_a_changed_state_is_named(
    *, reverse: bool
) -> None:
    """One error names every observed shock whose law reads a changed state."""
    bindings = _two_group_bindings()
    ordered = frozendict(
        {
            name: bindings[name]
            for name in (("second", "first") if reverse else ("first", "second"))
        }
    )
    with pytest.raises(ShockDeclarationError) as info:
        _validator()(
            source="home",
            target="alive",
            physical_inputs=frozenset({"eps", "eta"}),
            source_physical_inputs=frozenset({"eps", "eta"}),
            projection=frozendict({"state": _changed}),
            source_bindings=ordered,
            target_bindings=ordered,
            source_domains=bindings["first"].state_domains,
            target_domains=bindings["first"].state_domains,
        )
    assert re.search(
        r"shock 'eps' of group 'first'.*reads state 'state'"
        r".*shock 'eta' of group 'second'.*reads state 'state'",
        str(info.value),
        flags=re.DOTALL,
    )
