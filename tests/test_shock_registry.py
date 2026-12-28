"""Model shock declarations retain base identity without changing state layouts."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace

import cloudpickle
import jax.numpy as jnp
import numpy as np
import pytest
from dags import with_signature

from _lcm.current_iid import resolve_group_params
from _lcm.shock_registry import ShockRegistry, bind_fixed_shock_params
from _lcm.solution.fingerprint import _project_user_regime_declaration
from lcm import (
    CollectiveUtility,
    DiscreteGrid,
    InitialNodes,
    JointNormalIIDProcess,
    LinSpacedGrid,
    Model,
    NormalIIDProcess,
    NormalMixtureIIDProcess,
    Periods,
    Phased,
    Regime,
    Transition,
    categorical,
)
from lcm.exceptions import (
    InvalidNameError,
    InvalidParamsError,
    ModelInitializationError,
    RegimeInitializationError,
    ShockDeclarationError,
    UnsupportedOperationError,
)
from lcm.shocks import (
    Discrete,
    GaussHermite,
    MonteCarlo,
    Normal,
    Product,
    ShockGroup,
    ShockName,
)
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    FloatND,
    IntND,
    ScalarInt,
    UserFunction,
)
from tests.conftest import DECIMAL_PRECISION

_UNDRAWN = (
    r"A function of regime 'alive' reads \['eps'\], which belongs to a shock that the "
    r"regime does not draw\. Add the group of this shock to `shocks` of regime 'alive'"
)


@categorical(ordered=False)
class Status:
    alive: ScalarInt


def _utility() -> float:
    return 1.0


def _model(*, shocks: Mapping[str, ShockGroup]) -> Model:
    return Model(
        n_periods=1,
        regimes={"alive": Regime(functions={"utility": _utility})},
        regime_id_class=Status,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
        shocks=shocks,
    )


def test_model_shocks_snapshot_mapping() -> None:
    """Registry declarations cannot be changed through the caller's mapping."""
    group = ShockGroup(
        shocks={"eps": Normal(mu=0.0, sigma=1.0)},
        nodes=Product(eps=GaussHermite(3)),
    )
    declarations = {"earnings": group}
    model = _model(shocks=declarations)
    declarations.clear()
    assert model.shocks == frozendict({"earnings": group})


@pytest.mark.parametrize("group_name", ["alive", "edges", "a__b", "group_", "_group"])
def test_group_name_conflicts_are_refused(group_name: str) -> None:
    """Group namespaces cannot alias ordinary model vocabulary."""

    with pytest.raises(ShockDeclarationError, match="group name"):
        _model(shocks={group_name: _group()})


def _group(*, count: int = 3) -> ShockGroup:
    return ShockGroup(
        shocks={"eps": Normal(mu=0.0, sigma=None)},
        nodes=Product(eps=GaussHermite(count)),
    )


def _consumer(*, regime: Regime, group: ShockGroup) -> Model:
    return Model(
        n_periods=1,
        regimes={"alive": regime},
        regime_id_class=Status,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
        shocks={"earnings": group},
    )


def test_base_identity_is_independent_of_node_rule() -> None:
    """Changing quadrature cardinality leaves the named innovation unchanged."""
    left = _model(shocks={"earnings": _group(count=3)})
    right = _model(shocks={"earnings": _group(count=5)})
    assert left._shock_registry.innovations == right._shock_registry.innovations


def test_node_rule_changes_durable_model_identity() -> None:
    """The numerical rule is retained separately from innovation identity."""
    left = _model(shocks={"earnings": _group(count=3)})
    right = _model(shocks={"earnings": _group(count=5)})
    assert left._model_structure_fingerprint != right._model_structure_fingerprint


def test_physical_name_cannot_have_competing_group_laws() -> None:
    """Competing groups cannot redefine a named physical innovation."""

    with pytest.raises(ShockDeclarationError, match="conflicting declarations"):
        _model(shocks={"first": _group(), "second": _group()})


@pytest.mark.parametrize("references", [("missing",), ("earnings", "earnings")])
def test_invalid_group_references_are_refused(references: tuple[str, ...]) -> None:
    """References must name existing groups without duplicates."""

    with pytest.raises((RegimeInitializationError, ShockDeclarationError)):
        _consumer(
            regime=Regime(functions={"utility": _utility}, shocks=references),
            group=_group(),
        )


def test_regime_replacement_retains_group_references() -> None:
    regime = Regime(functions={"utility": _utility}, shocks=("earnings",))
    assert regime.replace(description="report").shocks == ("earnings",)


def test_group_template_is_distinct_from_ordinary_model_parameters() -> None:
    """A runtime law slot stays local instead of becoming a utility parameter."""
    model = _consumer(
        regime=Regime(functions={"utility": _utility}, shocks=("earnings",)),
        group=_group(),
    )
    assert (
        dict(
            model._shock_registry.bindings["alive", "solve", "earnings"].params_template
        ),
        model.get_params_template(),
    ) == (
        {"eps__sigma": "float"},
        {"alive": {"utility": {}}, "earnings": {"eps__sigma": "float"}},
    )


def test_current_iid_execution_requires_declared_group_parameters() -> None:

    model = _consumer(
        regime=Regime(functions={"utility": _utility}, shocks=("earnings",)),
        group=_group(),
    )
    with pytest.raises(InvalidParamsError, match=r"missing.*eps__sigma"):
        model.solve(params={}, log_level="off")


def _shock_utility(eps: ContinuousState) -> FloatND:
    return eps


def test_unlowered_physical_draw_is_not_an_ordinary_parameter() -> None:

    with pytest.raises(UnsupportedOperationError, match=_UNDRAWN):
        _consumer(
            regime=Regime(functions={"utility": _shock_utility}),
            group=_group(),
        )


def _state_scale(*, wealth: ContinuousState, multiplier: float) -> FloatND:
    return jnp.asarray(wealth * multiplier)


def test_registry_keeps_law_state_domains_before_broadcast_pruning() -> None:
    """A law-only state dependency remains available to native shock lowering."""

    grid = LinSpacedGrid(start=1.0, stop=2.0, n_points=3)
    group = ShockGroup(
        shocks={"eps": Normal(mu=0.0, sigma=_state_scale)},
        nodes=Product(eps=GaussHermite(3)),
    )
    model = Model(
        n_periods=1,
        regime_id_class=Status,
        regimes={
            "alive": Regime(functions={"utility": _utility}, shocks=("earnings",))
        },
        states={"wealth": grid},
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
        shocks={"earnings": group},
    )
    binding = model._shock_registry.bindings["alive", "solve", "earnings"]
    assert (binding.state_inputs, binding.state_domains, binding.params_template) == (
        frozenset({"wealth"}),
        {"wealth": grid},
        {"multiplier": "float"},
    )


@pytest.mark.parametrize(
    "argument", ["choice", "eps", "eps_code", "other", "Q", "next_wealth"]
)
def test_choice_and_realized_draw_dependencies_are_refused(argument: str) -> None:
    """Law parameters cannot read any action or group innovation."""

    @with_signature(kwargs=[argument])
    def law(**kwargs: float) -> FloatND:
        return jnp.asarray(kwargs[argument])

    group = ShockGroup(
        shocks={"eps": Normal(mu=0.0, sigma=law)},
        nodes=Product(eps=GaussHermite(3)),
    )
    other = ShockGroup(
        shocks={"other": Normal(mu=0.0, sigma=1.0)},
        nodes=Product(other=GaussHermite(3)),
    )
    with pytest.raises(ShockDeclarationError, match="cannot read"):
        Model(
            n_periods=1,
            regimes={
                "alive": Regime(
                    functions={"utility": _utility},
                    actions={"choice": LinSpacedGrid(start=0, stop=1, n_points=2)},
                    shocks=("earnings",),
                )
            },
            regime_id_class=Status,
            initial_nodes=InitialNodes(by_period={0: "alive"}),
            edges={},
            shocks={"earnings": group, "secondary": other},
        )


def test_legacy_phase_specific_laws_remain_distinct_records() -> None:

    solve = NormalIIDProcess(n_points=3, gauss_hermite=True, mu=0.0, sigma=1.0)
    simulate = NormalIIDProcess(n_points=3, gauss_hermite=True, mu=2.0, sigma=1.0)
    model = Model(
        n_periods=1,
        regime_id_class=Status,
        regimes={
            "alive": Regime(
                states={"eps": Phased(solve=solve, simulate=simulate)},
                functions={"utility": _shock_utility},
            )
        },
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
    )
    assert tuple(
        record.declaration for record in model._shock_registry.legacy.values()
    ) == (solve, simulate)


def test_legacy_joint_declaration_stays_joint_in_registry() -> None:

    joint = JointNormalIIDProcess(
        states=("female", "male"),
        n_points=3,
        gauss_hermite=True,
        mean=(0.0, 0.0),
        cov=((1.0, 0.5), (0.5, 1.0)),
    )
    model = Model(
        n_periods=1,
        regime_id_class=Status,
        regimes={
            "alive": Regime(
                states={"pair": joint}, functions={"utility": _joint_utility}
            )
        },
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
    )
    record = model._shock_registry.legacy["alive", "solve", "pair"]
    assert (record.declaration, record.physical_names) == (joint, ("female", "male"))


def _joint_utility(*, female: ContinuousState, male: ContinuousState) -> FloatND:
    return female + male


def test_registry_survives_model_roundtrip() -> None:
    model = _consumer(
        regime=Regime(functions={"utility": _utility}, shocks=("earnings",)),
        group=_group(),
    )
    restored = cloudpickle.loads(cloudpickle.dumps(model))
    assert (
        restored.shocks["earnings"].fingerprint,
        restored.user_regimes["alive"].shocks,
    ) == (model.shocks["earnings"].fingerprint, ("earnings",))


def test_empty_shocks_preserves_legacy_declaration_projection() -> None:
    model = _model(shocks={})
    declaration = _project_user_regime_declaration(
        regime=model.user_regimes["alive"], law=model.graph.laws["alive"]
    )
    assert "shocks" not in declaration["fields"]


def test_state_law_draw_is_not_an_ordinary_parameter() -> None:
    with pytest.raises(UnsupportedOperationError, match=_UNDRAWN):
        Model(
            n_periods=2,
            regimes={
                "alive": Regime(
                    states={"wealth": LinSpacedGrid(start=1, stop=2, n_points=3)},
                    state_transitions={"wealth": _shock_utility},
                    functions={"utility": _utility},
                )
            },
            regime_id_class=Status,
            initial_nodes=InitialNodes(by_period={0: "alive"}),
            edges={"alive": {"alive": Periods(values=(0,))}},
            shocks={"earnings": _group()},
        )


def test_transitive_action_dependency_is_refused() -> None:
    def current_scale(choice: ContinuousAction) -> FloatND:
        return choice + 1.0

    def sigma(current_scale: FloatND) -> FloatND:
        return current_scale

    with pytest.raises(ShockDeclarationError, match="choice"):
        _consumer(
            regime=Regime(
                functions={"utility": _utility, "current_scale": current_scale},
                actions={"choice": LinSpacedGrid(start=0, stop=1, n_points=2)},
                shocks=("earnings",),
            ),
            group=ShockGroup(
                shocks={"eps": Normal(mu=0.0, sigma=sigma)},
                nodes=Product(eps=GaussHermite(3)),
            ),
        )


def test_legacy_mixture_retains_its_physical_grid_rule() -> None:
    process = NormalMixtureIIDProcess(
        n_points=3, n_std=3.0, p1=0.4, mu1=-1, sigma1=0.5, mu2=2, sigma2=1
    )
    model = Model(
        n_periods=1,
        regimes={
            "alive": Regime(
                states={"eps": process}, functions={"utility": _shock_utility}
            )
        },
        regime_id_class=Status,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
    )
    assert model._shock_registry.legacy["alive", "solve", "eps"].declaration is process


@dataclass(frozen=True)
class _CallableUtility:
    offset: float = 0.0

    def __call__(self, eps: float) -> float:
        return eps + self.offset


def test_callable_dataclass_draw_is_not_a_free_parameter() -> None:
    with pytest.raises(UnsupportedOperationError, match=_UNDRAWN):
        _consumer(
            regime=Regime(functions={"utility": _CallableUtility()}), group=_group()
        )


def test_base_address_identity_survives_regrouping() -> None:
    left = _model(shocks={"earnings": _group()})
    right = _model(shocks={"income": _group()})
    assert (
        left._shock_registry.innovations["eps"].identity
        == right._shock_registry.innovations["eps"].identity
    )


def test_group_namespace_can_share_a_real_state_name() -> None:
    model = Model(
        n_periods=1,
        regimes={
            "alive": Regime(
                functions={"utility": _wealth_utility},
                states={"wealth": LinSpacedGrid(start=1, stop=2, n_points=3)},
            )
        },
        regime_id_class=Status,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
        shocks={"wealth": _group()},
    )
    assert model.shocks["wealth"].has_same_laws_as(_group())


def _wealth_utility(wealth: ContinuousState) -> ContinuousState:
    return wealth


@pytest.mark.parametrize("group_name", ["utility", "period", "next_wage"])
def test_group_namespace_is_separate_from_function_and_time_inputs(
    group_name: str,
) -> None:
    assert (
        _model(shocks={group_name: _group()})
        .shocks[group_name]
        .has_same_laws_as(_group())
    )


@categorical(ordered=False)
class StagedStatus:
    early: ScalarInt
    late: ScalarInt


def _model_with_named_shock(*, name: ShockName, has_stages: bool) -> Model:
    """A model whose only shock is `name`, with two stages or none."""
    names = ("early", "late") if has_stages else ("alive",)
    return Model(
        n_periods=1,
        stages=(("first", ("early",)), ("second", ("late",))) if has_stages else None,
        regimes={regime: Regime(functions={"utility": _utility}) for regime in names},
        regime_id_class=StagedStatus if has_stages else Status,
        initial_nodes=InitialNodes(by_period={0: names[0]}),
        edges={"early": {"late": Periods(values=(0,))}} if has_stages else {},
        shocks={
            "earnings": ShockGroup(
                shocks={name: Normal(mu=0.0, sigma=1.0)},
                nodes=Product(**{name: GaussHermite(3)}),
            )
        },
    )


@pytest.mark.parametrize(
    ("name", "has_stages"),
    [
        ("age", False),
        ("agent_id", False),
        ("nested_policy_fallback", False),
        ("own_member", False),
        ("period", False),
        ("regime_name", False),
        ("value", False),
        ("stage", True),
    ],
)
def test_a_shock_named_like_a_result_column_is_refused(
    *, name: ShockName, has_stages: bool
) -> None:
    """A shock has a column of its own name in the simulated panel."""
    with pytest.raises(
        ShockDeclarationError, match=f"Shock '{name}': the name is reserved"
    ):
        _model_with_named_shock(name=name, has_stages=has_stages)


def _model_with_shock_value_f(*, utility: UserFunction | CollectiveUtility) -> Model:
    """A model whose shock is named like the value column of a member `f`."""
    return _consumer(
        regime=Regime(functions={"utility": utility}),
        group=ShockGroup(
            shocks={"value_f": Normal(mu=0.0, sigma=1.0)},
            nodes=Product(value_f=GaussHermite(3)),
        ),
    )


def test_a_shock_named_like_the_value_column_of_a_member_is_refused() -> None:
    """A regime with the members `f` and `m` publishes `value_f` and `value_m`."""
    with pytest.raises(
        ShockDeclarationError, match="Shock 'value_f': the name is reserved"
    ):
        _model_with_shock_value_f(
            utility=CollectiveUtility(
                utilities={"m": _utility, "f": _utility}, tie_order=("f", "m")
            )
        )


def test_a_shock_may_be_named_value_f_in_a_model_without_a_member_f() -> None:
    """Such a model has no `value_f` column."""
    model = _model_with_shock_value_f(utility=_utility)
    assert model.shocks["earnings"].order == ("value_f",)


def test_a_shock_may_be_named_stage_in_a_model_without_stages() -> None:
    """Such a model has no `stage` column."""
    model = _model_with_named_shock(name="stage", has_stages=False)
    assert model.shocks["earnings"].order == ("stage",)


def test_physical_name_cannot_shadow_generated_collective_function() -> None:
    group = ShockGroup(
        shocks={"utility_f": Normal(mu=0.0, sigma=1.0)},
        nodes=Product(utility_f=GaussHermite(3)),
    )
    with pytest.raises(ShockDeclarationError, match="conflicting declarations"):
        _consumer(
            regime=Regime(
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _utility, "f": _utility}, tie_order=("f", "m")
                    )
                }
            ),
            group=group,
        )


def _shock_regime_transition(eps: ContinuousState) -> ScalarInt:
    return jnp.asarray(0.0 * eps, dtype=jnp.int32)


def test_regime_law_draw_is_not_an_ordinary_parameter() -> None:
    """A source's ordinary transition cannot read an unbound physical draw."""
    with pytest.raises(UnsupportedOperationError, match=_UNDRAWN):
        Model(
            n_periods=2,
            regimes={"alive": Regime(functions={"utility": _utility})},
            regime_id_class=Status,
            initial_nodes=InitialNodes(by_period={0: "alive"}),
            edges={
                "alive": Transition(
                    targets={"alive": Periods(values=(0,))},
                    law=_shock_regime_transition,
                )
            },
            shocks={"earnings": _group()},
        )


@categorical(ordered=False)
class Luck:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class Work:
    no: ScalarInt
    yes: ScalarInt


_P_GOOD = {"solve": 0.3, "simulate": 0.8}
_EPS_MEAN = {"solve": 0.5, "simulate": 3.0}
_N_AGENTS = 10_000


def _luck_utility(
    *, work: DiscreteAction, luck: IntND, eps: ContinuousState
) -> FloatND:
    return jnp.where(luck == Luck.good, 2.0, -1.0) * work + eps


def _p_good_solve() -> FloatND:
    return jnp.asarray(_P_GOOD["solve"])


def _p_good_simulate() -> FloatND:
    return jnp.asarray(_P_GOOD["simulate"])


def _eps_mean_solve() -> FloatND:
    return jnp.asarray(_EPS_MEAN["solve"])


def _eps_mean_simulate() -> FloatND:
    return jnp.asarray(_EPS_MEAN["simulate"])


def _luck_probs(*, p_good: FloatND) -> FloatND:
    return jnp.stack([1.0 - p_good, p_good], axis=-1)


def _eps_location(*, eps_mean: FloatND) -> FloatND:
    return eps_mean


def test_phase_specific_law_parameters_split_solution_and_draws() -> None:
    """A law parameter read from a `Phased` function solves and draws per phase.

    The solution integrates the solve law; simulated draws follow the simulate law.
    """
    model = Model(
        n_periods=1,
        regime_id_class=Status,
        regimes={
            "alive": Regime(
                actions={"work": DiscreteGrid(category_class=Work)},
                functions={
                    "utility": _luck_utility,
                    "p_good": Phased(solve=_p_good_solve, simulate=_p_good_simulate),
                    "eps_mean": Phased(
                        solve=_eps_mean_solve, simulate=_eps_mean_simulate
                    ),
                },
                shocks=("fortune", "noise"),
            )
        },
        shocks={
            "fortune": ShockGroup(
                shocks={"luck": Discrete(categories=Luck, probs=_luck_probs)}
            ),
            "noise": ShockGroup(
                shocks={"eps": Normal(mu=_eps_location, sigma=1.0)},
                nodes=Product(eps=GaussHermite(5)),
            ),
        },
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
    )
    solution = model.solve(params={}, log_level="off")

    # Hand value under the solve law: E[max(0, payoff of work)] + E[eps].
    p_good = _P_GOOD["solve"]
    nodes, weights = np.polynomial.hermite_e.hermegauss(5)
    expected_value = np.dot([1.0 - p_good, p_good], np.maximum(0.0, [-1.0, 2.0]))
    expected_value += np.dot(weights, _EPS_MEAN["solve"] + nodes) / weights.sum()
    np.testing.assert_array_almost_equal(
        solution.values[0]["alive"], [expected_value], decimal=DECIMAL_PRECISION
    )

    result = model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros((_N_AGENTS,), dtype=jnp.int32),
            "regime_id": jnp.full(
                (_N_AGENTS,), model.regime_names_to_ids["alive"], dtype=jnp.int32
            ),
        },
        seed=0,
        log_level="off",
    )
    frame = result.to_dataframe(use_categorical_codes=True)
    # Five standard errors of the simulate law bound each sample moment.
    p_sim = _P_GOOD["simulate"]
    share_good = float(np.mean(frame["luck"] == Luck.good))
    assert abs(share_good - p_sim) < 5.0 * np.sqrt(p_sim * (1.0 - p_sim) / _N_AGENTS)
    mean_eps = float(frame["eps"].mean())
    assert abs(mean_eps - _EPS_MEAN["simulate"]) < 5.0 / np.sqrt(_N_AGENTS)


def _fixed_luck_group(*, p_good: float) -> ShockGroup:
    return ShockGroup(
        shocks={"luck": Discrete(categories=Luck, probs=(1.0 - p_good, p_good))}
    )


def test_phased_shock_group_is_refused() -> None:
    """A group declaration has one law; `Phased` around a group is refused."""
    with pytest.raises(
        ModelInitializationError, match=r"Model\(shocks=...\)\[.fortune.\] is Phased"
    ):
        _model(
            shocks={  # ty: ignore[invalid-argument-type]
                "fortune": Phased(
                    solve=_fixed_luck_group(p_good=0.3),
                    simulate=_fixed_luck_group(p_good=0.8),
                )
            }
        )


def test_phased_law_coefficient_is_refused() -> None:
    """A law coefficient has one value; `Phased` around it is refused."""
    with pytest.raises(ShockDeclarationError, match=r"parameter probs=.*Phased"):
        Discrete(
            categories=Luck,
            probs=Phased(  # ty: ignore[invalid-argument-type]
                solve=(0.7, 0.3), simulate=(0.2, 0.8)
            ),
        )
    with pytest.raises(ShockDeclarationError, match=r"parameter mu=.*Phased"):
        Normal(
            mu=Phased(solve=0.0, simulate=3.0),  # ty: ignore[invalid-argument-type]
            sigma=1.0,
        )


def _named_group(*names: str) -> ShockGroup:
    return ShockGroup(
        shocks={name: Normal(mu=0.0, sigma=None) for name in names},
        order=names,
        nodes=MonteCarlo(1, seed=0),
    )


@pytest.mark.parametrize("names", [("alive", "edges"), ("edges", "alive")])
def test_every_conflicting_group_name_is_named(names: tuple[str, str]) -> None:
    """One error names every shock group whose name conflicts with the model."""
    with pytest.raises(ShockDeclarationError) as info:
        _model(
            shocks={
                name: _named_group(shock)
                for name, shock in zip(names, ("eps", "eta"), strict=True)
            }
        )
    assert re.search(
        r"group name 'alive' conflicts.*group name 'edges' conflicts",
        str(info.value),
        flags=re.DOTALL,
    )


@pytest.mark.parametrize("names", [("a_code", "b_code"), ("b_code", "a_code")])
def test_every_conflicting_shock_name_is_named(names: tuple[str, str]) -> None:
    """One error names every shock whose name conflicts with the model."""
    with pytest.raises(ShockDeclarationError) as info:
        _model(shocks={"earnings": _named_group(*names)})
    assert re.search(
        r"Shock name 'a_code' has conflicting.*Shock name 'b_code' has conflicting",
        str(info.value),
        flags=re.DOTALL,
    )


def _reads_eps_code(eps_code: FloatND) -> FloatND:
    return eps_code


def _reads_eta_code(eta_code: FloatND) -> FloatND:
    return eta_code


@pytest.mark.parametrize("reversed_functions", [False, True])
def test_every_read_of_a_continuous_shock_code_is_named(
    *, reversed_functions: bool
) -> None:
    """One error names every function that reads a continuous shock's code."""
    functions = {"utility": _reads_eps_code, "helper": _reads_eta_code}
    with pytest.raises(ShockDeclarationError) as info:
        _consumer(
            regime=Regime(
                functions=dict(reversed(functions.items()))
                if reversed_functions
                else functions,
                shocks=("earnings",),
            ),
            group=_named_group("eps", "eta"),
        )
    assert re.search(
        r"\['eps_code'\] cannot read.*\['eta_code'\] cannot read",
        str(info.value),
        flags=re.DOTALL,
    )


def _two_group_registry(*, groups: tuple[str, str]) -> ShockRegistry:
    shocks = {"first": _named_group("eps"), "second": _named_group("eta")}
    model = Model(
        n_periods=1,
        regimes={"alive": Regime(functions={"utility": _utility}, shocks=groups)},
        regime_id_class=Status,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
        shocks={name: shocks[name] for name in groups},
    )
    return model._shock_registry


@pytest.mark.parametrize("groups", [("first", "second"), ("second", "first")])
def test_every_group_whose_parameters_are_not_a_mapping_is_named(
    groups: tuple[str, str],
) -> None:
    """One error names every shock group given a leaf instead of a mapping."""
    with pytest.raises(InvalidParamsError) as info:
        resolve_group_params(
            registry=_two_group_registry(groups=groups),
            params={"first": 1.0, "second": 2.0},
        )
    assert re.search(
        r"group 'first' parameters must be.*group 'second' parameters must be",
        str(info.value),
        flags=re.DOTALL,
    )


def _with_callable_parameters(registry: ShockRegistry) -> ShockRegistry:
    leaves = {"first": frozenset({"p"}), "second": frozenset({"q"})}
    return replace(
        registry,
        bindings=frozendict(
            {
                key: replace(binding, callable_parameters=leaves[key[2]])
                for key, binding in registry.bindings.items()
            }
        ),
    )


@pytest.mark.parametrize("groups", [("first", "second"), ("second", "first")])
@pytest.mark.parametrize(
    ("group_values", "error", "pattern"),
    [
        (
            {"first": 1.0, "second": 2.0},
            InvalidParamsError,
            r"group 'first' parameters must be.*group 'second' parameters must be",
        ),
        (
            {"first": {"p": 0.5}, "second": {"q": 0.5}},
            InvalidNameError,
            r"parameters for 'first'.*parameters for 'second'",
        ),
    ],
)
def test_every_group_with_refused_fixed_callable_leaves_is_named(
    *,
    groups: tuple[str, str],
    group_values: dict[str, float | dict[str, float]],
    error: type[Exception],
    pattern: str,
) -> None:
    """One error names every group whose fixed callable leaves are refused."""
    with pytest.raises(error) as info:
        bind_fixed_shock_params(
            registry=_with_callable_parameters(_two_group_registry(groups=groups)),
            fixed_params={"p": 1.0, "q": 2.0, **group_values},
        )
    assert re.search(pattern, str(info.value), flags=re.DOTALL)
