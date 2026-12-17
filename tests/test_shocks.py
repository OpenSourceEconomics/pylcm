"""Shock declarations keep base innovations separate from laws and node rules."""

import inspect
import math
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr

import lcm
from _lcm.shock_registry import _adapt_law_values
from lcm import shocks as sh
from lcm.exceptions import ShockDeclarationError
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    FloatND,
    ScalarInt,
)
from tests.conftest import DECIMAL_PRECISION
from tests.hash_seed import run_with_hash_seed

pytestmark = pytest.mark.coverage(backends=("cpu",), precisions="both")


@lcm.categorical(ordered=False)
class Offer:
    absent: ScalarInt
    present: ScalarInt


def _tol() -> float:
    return 10.0**-DECIMAL_PRECISION


def _normal_group(*, nodes: sh.NodeRule | None = None) -> sh.ShockGroup:
    return sh.ShockGroup(
        shocks={"eps": sh.Normal(mu=2.0, sigma=3.0)},
        nodes=nodes or sh.Product(eps=sh.GaussHermite(5)),
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_user_nodes_refuse_discrete_shocks_at_declaration(*, mixed: bool) -> None:
    """User-supplied base nodes cannot replace exact categorical enumeration."""
    laws: dict[sh.ShockName, sh.Law] = {
        "offer": sh.Discrete(categories=Offer, probs=np.asarray([0.5, 0.5]))
    }
    if mixed:
        laws["eps"] = sh.Normal(mu=0, sigma=1)
    with pytest.raises(
        ShockDeclarationError,
        match="UserNodes cannot replace exact category enumeration",
    ):
        sh.ShockGroup(
            shocks=laws,
            order=("eps", "offer") if mixed else ("offer",),
            nodes=sh.UserNodes(
                nodes=np.zeros((2, len(laws))), weights=np.asarray([0.5, 0.5])
            ),
        )


def test_import_owns_worktree() -> None:
    """Execution imports the source that owns this test."""
    assert (
        Path(lcm.__file__).resolve().parents[2] == Path(__file__).resolve().parents[1]
    )


@pytest.mark.parametrize("rule", [sh.GaussHermite(5), sh.EqualSpaced(7, n_std=3.0)])
def test_normal_moments_and_transform(*, rule: sh.ScalarRule) -> None:
    group = _normal_group(nodes=sh.Product(eps=rule))
    nodes = group.resolve_nodes(group_name="wage", age=Fraction(70, 3))
    result = group.realise(nodes=nodes)
    result.raise_if_invalid()
    np.testing.assert_allclose(jnp.sum(result.weights), 1.0, atol=_tol())
    np.testing.assert_allclose(
        jnp.sum(result.values["eps"] * result.weights), 2.0, atol=_tol()
    )
    if isinstance(rule, sh.GaussHermite):
        np.testing.assert_allclose(
            jnp.sum((result.values["eps"] - 2.0) ** 2 * result.weights),
            9.0,
            rtol=_tol(),
        )


def test_product_order_and_correlation() -> None:
    group = sh.ShockGroup(
        shocks={"b": sh.Normal(mu=1, sigma=3), "a": sh.Normal(mu=0, sigma=2)},
        order=("a", "b"),
        correlation=((1.0, 0.5), (0.5, 1.0)),
        nodes=sh.Product(a=sh.GaussHermite(3), b=sh.GaussHermite(5)),
    )
    nodes = group.resolve_nodes(group_name="wage", age=0)
    result = group.realise(nodes=nodes)
    result.raise_if_invalid()
    assert nodes.base_nodes.shape == (15, 2)
    np.testing.assert_allclose(
        jnp.sum(result.weights * result.values["a"] * (result.values["b"] - 1)),
        3.0,
        rtol=_tol(),
    )
    np.testing.assert_allclose(nodes.base_nodes[:5, 0], nodes.base_nodes[0, 0], atol=0)


def test_laws_runtime_callables_and_derivatives() -> None:
    def scale(*, health: FloatND, multiplier: FloatND) -> FloatND:
        return health * multiplier

    group = sh.ShockGroup(
        shocks={"eps": sh.Normal(mu=None, sigma=scale)},
        nodes=sh.Product(eps=sh.GaussHermite(3)),
    )
    nodes = group.resolve_nodes(group_name="wage", age=0)

    def evaluate(multiplier: FloatND) -> FloatND:
        result = group.realise(
            nodes=nodes,
            params={"eps__mu": jnp.asarray(2.0)},
            inputs={"health": jnp.asarray(2.0), "multiplier": multiplier},
        )
        return jnp.sum(result.weights * result.values["eps"] ** 2)

    for function in (evaluate, jax.jit(evaluate)):
        np.testing.assert_allclose(function(jnp.asarray(3.0)), 40.0, rtol=_tol())
    np.testing.assert_allclose(jax.grad(evaluate)(jnp.asarray(3.0)), 24.0, rtol=_tol())
    np.testing.assert_allclose(
        jax.vmap(evaluate)(jnp.asarray([1.0, 2.0])), [8.0, 20.0], rtol=_tol()
    )


@pytest.mark.parametrize(
    ("law", "base", "expected"),
    [
        (sh.LogNormal(mu=0, sigma=1), 0.0, 1.0),
        (sh.Normal(mu=2, sigma=0), 9.0, 2.0),
        (sh.LogNormal(mu=2, sigma=0), 9.0, np.exp(2.0)),
        (sh.Uniform(start=2, stop=6), 0.25, 3.0),
        (sh.Uniform(start=2, stop=2), 0.25, 2.0),
    ],
)
def test_law_transform(*, law: sh.Law, base: float, expected: float) -> None:
    rule = (
        sh.EqualSpacedUniform(3) if isinstance(law, sh.Uniform) else sh.GaussHermite(3)
    )
    group = sh.ShockGroup(shocks={"eps": law}, nodes=sh.Product(eps=rule))
    for function in (group.transform, jax.jit(group.transform)):
        result = function(base_nodes=jnp.asarray([[base]]))
        result.raise_if_invalid()
        np.testing.assert_allclose(result.values["eps"], [expected], rtol=_tol())


def test_exact_discrete_and_zero_masses() -> None:
    group = sh.ShockGroup(
        shocks={
            "offer": sh.Discrete(
                categories=Offer,
                probs=lambda probability: jnp.stack(
                    (1 - probability, probability), axis=-1
                ),
            )
        }
    )
    nodes = group.resolve_nodes(group_name="offer", age=0)
    result = group.realise(
        nodes=nodes, inputs={"probability": jnp.asarray([0.0, 0.25, 1.0])}
    )
    result.raise_if_invalid()
    np.testing.assert_allclose(
        result.weights, [[1, 0], [0.75, 0.25], [0, 1]], atol=_tol()
    )
    drawn = group.transform(
        base_nodes=jnp.asarray([[0.0], [0.75], [0.99]]),
        inputs={"probability": jnp.asarray(0.25)},
    )
    drawn.raise_if_invalid()
    np.testing.assert_array_equal(drawn.values["offer"], [0, 1, 1])


@pytest.mark.parametrize(
    ("probabilities", "expected"),
    [((0.0, 0.25, 0.0, 0.75), (1, 3, 3, 3)), ((0.5, 0.0, 0.5, 0.0), (0, 0, 2, 2))],
)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_discrete_draws_use_half_open_cells_and_skip_zero_masses(
    *,
    probabilities: tuple[float, ...],
    expected: tuple[int, ...],
    compiled: bool,
    batched: bool,
) -> None:
    """Cutpoints belong to the cell on their right, including across zero mass."""

    @lcm.categorical(ordered=False)
    class Categories:
        first: ScalarInt
        second: ScalarInt
        third: ScalarInt
        fourth: ScalarInt

    group = sh.ShockGroup(
        shocks={"draw": sh.Discrete(categories=Categories, probs=None)}
    )
    dtype = jnp.asarray(0.0).dtype
    uniform = jnp.asarray([0.0, 0.25, 0.5, 1.0], dtype=dtype)
    uniform = uniform.at[-1].set(jnp.nextafter(uniform[-1], jnp.asarray(0.0)))
    probs = jnp.asarray(probabilities, dtype=dtype)
    if batched:
        probs = jnp.broadcast_to(probs, (uniform.size, probs.size))
    transform = jax.jit(group.transform) if compiled else group.transform
    result = transform(
        base_nodes=uniform[:, None],
        params={"draw__probs": probs},
    )
    result.raise_if_invalid()
    np.testing.assert_array_equal(result.values["draw"], expected)


@pytest.mark.parametrize(
    "rule", [sh.MonteCarlo(16, seed=17), sh.QuasiMonteCarlo(16, seed=17)]
)
def test_random_rules_age_and_parameter_identity(*, rule: sh.NodeRule) -> None:
    group = _normal_group(nodes=rule)
    a = group.resolve_nodes(group_name="wage", age=Fraction(70, 3))
    b = group.resolve_nodes(group_name="wage", age=Fraction(70, 3))
    c = group.resolve_nodes(group_name="wage", age=Fraction(71, 3))
    np.testing.assert_array_equal(a.base_nodes, b.base_nodes)
    assert not np.array_equal(a.base_nodes, c.base_nodes)
    np.testing.assert_allclose(a.weights, np.full(16, 1 / 16), atol=0)
    assert a.fingerprint == b.fingerprint
    assert a.fingerprint != c.fingerprint


def test_user_nodes_with_negative_weights_are_refused() -> None:
    """A node rule with a negative weight never reaches a model."""
    with pytest.raises(ShockDeclarationError, match=r"UserNodes.*negative weights"):
        sh.UserNodes(
            nodes=np.asarray([[-1.0], [0.0], [1.0]]),
            weights=np.asarray([-0.1, 1.2, -0.1]),
        )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: sh.Normal(mu=0, sigma=-1),
        lambda: sh.Uniform(start=2, stop=1),
        lambda: sh.NormalMixture(p1=0.5, mu1=0, sigma1=0, mu2=0, sigma2=1),
        lambda: sh.QuasiMonteCarlo(15, seed=0),
        lambda: sh.UserNodes(nodes=np.ones((2, 1)), weights=np.asarray([np.nan, 1.0])),
        lambda: sh.UserNodes(nodes=np.ones((2, 1)), weights=np.asarray([-1.0, 2.0])),
        lambda: sh.UserNodes(nodes=np.ones((2, 1)), weights=np.asarray([0.1, 0.2])),
        lambda: sh.ShockGroup(
            shocks={"a": sh.Normal(mu=0, sigma=1)},
            nodes=sh.UserNodes(nodes=np.ones((2, 2)), weights=np.asarray([0.5, 0.5])),
        ),
        lambda: sh.ShockGroup(
            shocks={"a": sh.Uniform(start=0, stop=1)},
            nodes=sh.Product(a=sh.GaussHermite(3)),
        ),
    ],
)
def test_invalid_declarations(
    *, factory: Callable[[], sh.Law | sh.NodeRule | sh.ShockGroup]
) -> None:
    with pytest.raises(ShockDeclarationError):
        factory()


def test_invalid_runtime_law_has_explicit_status() -> None:
    group = sh.ShockGroup(
        shocks={"eps": sh.Normal(mu=0, sigma=None)},
        nodes=sh.Product(eps=sh.GaussHermite(3)),
    )
    result = jax.jit(group.transform)(
        base_nodes=jnp.asarray([[0.0]]), params={"eps__sigma": jnp.asarray(-1.0)}
    )
    with pytest.raises(ShockDeclarationError):
        result.raise_if_invalid()


def test_callable_dependency_closure() -> None:
    group = sh.ShockGroup(
        shocks={"eps": sh.Normal(mu=0, sigma=lambda scale: scale)},
        nodes=sh.Product(eps=sh.GaussHermite(3)),
    )
    assert group.validate_dependencies(
        states=frozenset({"health"}),
        actions=frozenset({"work"}),
        functions={"scale": lambda health: health},
    ) == frozenset({"health"})
    with pytest.raises(ShockDeclarationError, match="work"):
        group.validate_dependencies(
            states=frozenset({"health"}),
            actions=frozenset({"work"}),
            functions={"scale": lambda work: work},
        )
    with pytest.raises(ShockDeclarationError, match="eps"):
        group.validate_dependencies(
            states=frozenset(),
            actions=frozenset(),
            functions={"scale": lambda eps: eps},
        )


def test_runtime_correlation_and_fingerprint_separation() -> None:
    fixed = _normal_group()
    runtime = sh.ShockGroup(shocks=fixed.shocks, nodes=fixed.nodes, correlation=None)
    nodes = runtime.resolve_nodes(group_name="wage", age=0)
    with pytest.raises(ShockDeclarationError, match="corr"):
        runtime.realise(nodes=nodes)
    result = runtime.realise(nodes=nodes, params={"corr": jnp.ones((1, 1))})
    result.raise_if_invalid()
    assert fixed.fingerprint != runtime.fingerprint


def test_discrete_probability_refusals() -> None:
    with pytest.raises(ShockDeclarationError):
        sh.Discrete(categories=Offer, probs=np.asarray([0.8, 0.3]))
    group = sh.ShockGroup(shocks={"offer": sh.Discrete(categories=Offer, probs=None)})
    result = jax.jit(group.realise)(
        nodes=group.resolve_nodes(group_name="offer", age=0),
        params={"offer__probs": jnp.asarray([1.1, -0.1])},
    )
    with pytest.raises(ShockDeclarationError):
        result.raise_if_invalid()


def test_singular_and_invalid_correlation() -> None:
    group = sh.ShockGroup(
        shocks={"b": sh.Normal(mu=0, sigma=1), "a": sh.Normal(mu=0, sigma=1)},
        order=("a", "b"),
        correlation=((1.0, 1.0), (1.0, 1.0)),
        nodes=sh.Product(a=sh.GaussHermite(3), b=sh.GaussHermite(3)),
    )
    result = group.realise(nodes=group.resolve_nodes(group_name="wage", age=0))
    result.raise_if_invalid()
    np.testing.assert_array_equal(result.values["a"], result.values["b"])
    with pytest.raises(ShockDeclarationError):
        sh.ShockGroup(
            shocks=group.shocks,
            order=group.order,
            correlation=((1.0, 1.1), (1.1, 1.0)),
            nodes=group.nodes,
        )


def test_conditioning_uses_category_codes() -> None:
    group = sh.ShockGroup(
        shocks={
            "eps": sh.Normal(
                mu=0,
                sigma=sh.StateConditioned(
                    on="offer", by={"present": 2.0, "absent": 1.0}
                ),
            )
        },
        nodes=sh.Product(eps=sh.GaussHermite(3)),
    )
    bound = group.bind_conditioning(
        state_grids={"offer": lcm.DiscreteGrid(category_class=Offer)}
    )
    result = bound.transform(
        base_nodes=jnp.asarray([[1.0], [1.0]]),
        inputs={"offer": jnp.asarray([0, 1], dtype=jnp.int32)},
    )
    result.raise_if_invalid()
    np.testing.assert_allclose(result.values["eps"], [1.0, 2.0], atol=_tol())


def test_user_nodes_fingerprint_and_owned_inputs() -> None:
    raw = np.asarray([[-1.0], [1.0]])
    rule = sh.UserNodes(nodes=raw, weights=np.asarray([0.5, 0.5]))
    raw[:] = 999
    first = _normal_group(nodes=rule).resolve_nodes(group_name="wage", age=0)
    second = _normal_group(
        nodes=sh.UserNodes(
            nodes=np.asarray([[0.0], [1.0]]), weights=np.asarray([0.5, 0.5])
        )
    ).resolve_nodes(group_name="wage", age=0)
    np.testing.assert_allclose(first.base_nodes[:, 0], [-1, 1], atol=0)
    assert first.fingerprint != second.fingerprint


def test_discrete_terminal_plateau_skips_zero_mass() -> None:
    """A near-unit positive prefix never gives trailing zero outcomes mass."""

    @lcm.categorical(ordered=False)
    class Categories:
        first: ScalarInt
        second: ScalarInt
        empty: ScalarInt

    group = sh.ShockGroup(
        shocks={"draw": sh.Discrete(categories=Categories, probs=None)}
    )
    dtype = jnp.asarray(0.0).dtype
    half = jnp.asarray(0.5, dtype=dtype)
    below_half = jnp.nextafter(half, jnp.asarray(0.0, dtype=dtype))
    probs = jnp.asarray([below_half, below_half, 0.0])
    assert float(probs[-1]) == 0.0
    result = group.transform(
        base_nodes=jnp.asarray(
            [
                [
                    jnp.nextafter(
                        jnp.asarray(1.0, dtype=dtype), jnp.asarray(0.0, dtype=dtype)
                    )
                ]
            ]
        ),
        params={"draw__probs": probs},
    )
    result.raise_if_invalid()
    np.testing.assert_array_equal(result.values["draw"], [1])


def test_fixed_discrete_probability_matrix_is_typed_error() -> None:
    with pytest.raises(ShockDeclarationError):
        sh.Discrete(categories=Offer, probs=np.asarray([[0.5, 0.5]]))


def test_runtime_correlation_gradient_keeps_parameter() -> None:
    """A prepared support plan keeps estimated correlation as a traced parameter."""
    group = sh.ShockGroup(
        shocks={"b": sh.Normal(mu=0, sigma=1), "a": sh.Normal(mu=0, sigma=1)},
        order=("a", "b"),
        nodes=sh.Product(a=sh.GaussHermite(3), b=sh.GaussHermite(3)),
        correlation=None,
    ).bind_correlation(correlation=((1.0, 0.3), (0.3, 1.0)))
    nodes = group.resolve_nodes(group_name="wage", age=0)

    def moment(rho: FloatND) -> FloatND:
        corr = jnp.stack(
            (jnp.stack((jnp.asarray(1.0), rho)), jnp.stack((rho, jnp.asarray(1.0))))
        )
        result = group.realise(nodes=nodes, params={"corr": corr})
        return jnp.sum(result.weights * result.values["a"] * result.values["b"])

    np.testing.assert_allclose(jax.jit(moment)(jnp.asarray(0.7)), 0.7, rtol=_tol())
    np.testing.assert_allclose(
        jax.jit(jax.grad(moment))(jnp.asarray(0.7)), 1.0, rtol=_tol()
    )


@pytest.mark.parametrize(
    ("separation", "scale1", "scale2"),
    [(100.0, 1.0, 2.0), (60.0, 2.0, 1.0), (200.0, 3.0, 2.0)],
)
def test_mixture_quantile_resolves_cdf_plateau(
    *, separation: float, scale1: float, scale2: float
) -> None:
    """Separated-component medians retain physical quantile accuracy on CDF plateaus."""
    group = sh.ShockGroup(
        shocks={
            "eps": sh.NormalMixture(
                p1=0.5, mu1=0, sigma1=scale1, mu2=separation, sigma2=scale2
            )
        },
        nodes=sh.Product(eps=sh.GaussHermite(3)),
    )
    result = group.transform(base_nodes=jnp.asarray([[0.0]]))
    result.raise_if_invalid()
    expected = separation * scale1 / (scale1 + scale2)
    np.testing.assert_allclose(result.values["eps"], [expected], rtol=8 * _tol())


@pytest.mark.parametrize(
    "p", [np.nextafter(0.5, 0.0), 0.1, 0.9, np.nextafter(0.5, 1.0)]
)
@pytest.mark.parametrize("separation", [20.0, 100.0])
def test_mixture_quantile_around_plateau_mass(*, p: float, separation: float) -> None:
    """An independent scalar tail equation covers probabilities beside plateau mass."""

    # The actual floating dtype is the law's operand, including near-half probabilities.
    probability = float(jnp.asarray(p))
    group = sh.ShockGroup(
        shocks={
            "eps": sh.NormalMixture(
                p1=probability, mu1=0, sigma1=1, mu2=separation, sigma2=2
            )
        },
        nodes=sh.Product(eps=sh.GaussHermite(3)),
    )
    if probability == 0.5:
        reference = separation / 3
    else:

        def residual(q: float) -> float:
            return math.fsum(
                (
                    probability - 0.5,
                    (1 - probability) * float(ndtr(np.asarray((q - separation) / 2))),
                    -probability * float(ndtr(np.asarray(-q))),
                )
            )

        reference = brentq(residual, 0.0, separation, xtol=1e-13)
    result = jax.jit(group.transform)(base_nodes=jnp.asarray([[0.0]]))
    result.raise_if_invalid()
    np.testing.assert_allclose(result.values["eps"], [reference], rtol=8 * _tol())


def test_runtime_correlation_support_requires_rebinding() -> None:
    group = sh.ShockGroup(
        shocks={"b": sh.Normal(mu=0, sigma=1), "a": sh.Normal(mu=0, sigma=1)},
        order=("a", "b"),
        nodes=sh.Product(a=sh.GaussHermite(3), b=sh.GaussHermite(3)),
        correlation=None,
    ).bind_correlation(correlation=((1.0, 0.0), (0.0, 1.0)))
    with pytest.raises(ShockDeclarationError, match="support"):
        group.validate_runtime_correlation(correlation=((1.0, 1.0), (1.0, 1.0)))


def test_the_public_constructor_takes_the_declaration_only() -> None:
    """A prepared correlation support is no argument of the public constructor."""
    assert tuple(inspect.signature(sh.ShockGroup).parameters) == (
        "shocks",
        "order",
        "nodes",
        "correlation",
    )


def test_the_engines_copies_keep_the_prepared_correlation_support() -> None:
    """The engine's copies with other laws carry the support the group was bound to."""
    group = sh.ShockGroup(
        shocks={"b": sh.Normal(mu=0, sigma=1), "a": sh.Normal(mu=0, sigma=1)},
        order=("a", "b"),
        nodes=sh.Product(a=sh.GaussHermite(3), b=sh.GaussHermite(3)),
        correlation=None,
    ).bind_correlation(correlation=((1.0, 1.0), (1.0, 1.0)))
    support = group._correlation_support
    assert support is not None

    copies = (
        _adapt_law_values(group=group, grids=frozendict()),
        group.bind_conditioning(state_grids={}),
    )

    for copy in copies:
        assert copy._correlation_support == support
        assert copy.fingerprint == group.fingerprint


def test_a_prepared_support_is_refused_on_a_group_that_does_not_bind_one() -> None:
    """Only a runtime-correlation group carries a prepared support, one flag a shock."""
    shocks = frozendict({"a": sh.Normal(mu=0, sigma=1), "b": sh.Normal(mu=0, sigma=1)})
    nodes = sh.Product(a=sh.GaussHermite(3), b=sh.GaussHermite(3))
    order = ("a", "b")
    accepted = sh.ShockGroup._built_by_engine(
        shocks=shocks,
        order=order,
        nodes=nodes,
        correlation=None,
        correlation_support=(True, False),
    )
    assert accepted._correlation_support == (True, False)
    with pytest.raises(ShockDeclarationError, match="support"):
        sh.ShockGroup._built_by_engine(
            shocks=shocks,
            order=order,
            nodes=nodes,
            correlation=sh.ShockGroup(
                shocks=shocks, order=order, nodes=nodes
            ).correlation,
            correlation_support=(True, False),
        )
    with pytest.raises(ShockDeclarationError, match="support"):
        sh.ShockGroup._built_by_engine(
            shocks=shocks,
            order=order,
            nodes=nodes,
            correlation=None,
            correlation_support=(True,),
        )


def test_mixture_indeterminate_finite_tail_reports_status() -> None:
    """Finite physical bounds do not license an indeterminate logarithmic comparison."""
    z = 1e200 if jax.config.jax_enable_x64 else 1e20
    group = sh.ShockGroup(
        shocks={"eps": sh.NormalMixture(p1=0.5, mu1=0, sigma1=1, mu2=1, sigma2=2)},
        nodes=sh.Product(eps=sh.GaussHermite(3)),
    )
    result = jax.jit(group.transform)(base_nodes=jnp.asarray([[z]]))
    with pytest.raises(ShockDeclarationError):
        result.raise_if_invalid()


def test_runtime_scalar_parameter_shape_is_typed_error() -> None:
    group = sh.ShockGroup(
        shocks={"eps": sh.Normal(mu=None, sigma=None)},
        nodes=sh.Product(eps=sh.GaussHermite(3)),
    )
    with pytest.raises(ShockDeclarationError):
        group.transform(
            base_nodes=jnp.zeros((2, 1)),
            params={"eps__mu": jnp.ones(2), "eps__sigma": jnp.ones(3)},
        )


def test_runtime_singular_correlation_uses_exact_support() -> None:
    """A duplicate represented row keeps its exact zero pivot under compilation."""
    rho = 0.167
    matrix = ((1.0, rho, rho), (rho, 1.0, 1.0), (rho, 1.0, 1.0))
    group = sh.ShockGroup(
        shocks={name: sh.Normal(mu=0, sigma=1) for name in ("c", "b", "a")},
        order=("a", "b", "c"),
        nodes=sh.Product(**{name: sh.GaussHermite(3) for name in ("a", "b", "c")}),
        correlation=None,
    ).bind_correlation(correlation=matrix)
    nodes = group.resolve_nodes(group_name="joint", age=0)
    for function in (group.realise, jax.jit(group.realise)):
        result = function(nodes=nodes, params={"corr": jnp.asarray(matrix)})
        result.raise_if_invalid()
        np.testing.assert_array_equal(result.values["b"], result.values["c"])


def test_law_identity_excludes_rule_and_scalar_spelling() -> None:
    first = sh.ShockGroup(
        shocks={"eps": sh.Normal(mu=0, sigma=1)},
        nodes=sh.Product(eps=sh.GaussHermite(3)),
    )
    second = sh.ShockGroup(
        shocks={"eps": sh.Normal(mu=0.0, sigma=1.0)},
        nodes=sh.Product(eps=sh.GaussHermite(5)),
    )
    assert first.has_same_laws_as(second)
    assert first.fingerprint != second.fingerprint


def test_full_realisation_is_vmap_pytree() -> None:
    """Batched transformed calls retain values, weights and per-call validity."""
    group = _normal_group()
    result = jax.jit(
        jax.vmap(lambda point: group.transform(base_nodes=point[None, None]))
    )(jnp.asarray([-1.0, 0.0, 1.0]))
    np.testing.assert_allclose(result.values["eps"][:, 0], [-1, 2, 5], atol=_tol())
    np.testing.assert_array_equal(result.valid, np.asarray([True, True, True]))
    np.testing.assert_allclose(result.weights, np.ones((3, 1)), atol=0)


def test_runtime_complex_law_parameter_is_typed_error() -> None:
    group = sh.ShockGroup(
        shocks={"eps": sh.Normal(mu=0, sigma=None)},
        nodes=sh.Product(eps=sh.GaussHermite(3)),
    )
    with pytest.raises(ShockDeclarationError):
        group.transform(
            base_nodes=jnp.asarray([[0.0]]), params={"eps__sigma": np.asarray(1 + 1j)}
        )


def test_named_correlation_identity_keeps_column_order() -> None:
    """Equal numeric correlation matrices can represent different named joint laws."""
    corr = ((1.0, 0.2, 0.3), (0.2, 1.0, 0.4), (0.3, 0.4, 1.0))

    def declaration(names: tuple[str, ...]) -> sh.ShockGroup:
        return sh.ShockGroup(
            shocks={name: sh.Normal(mu=0, sigma=1) for name in ("c", "b", "a")},
            order=names,
            correlation=corr,
            nodes=sh.Product(**{name: sh.GaussHermite(3) for name in names}),
        )

    first, second = declaration(("a", "b", "c")), declaration(("b", "a", "c"))
    assert not first.has_same_laws_as(second)
    assert first.fingerprint != second.fingerprint


def test_callable_law_identity_uses_captured_semantics() -> None:
    def scale_factory(multiplier: float) -> sh.LawCallable:
        def scale(*, health: FloatND) -> FloatND:
            return multiplier * health

        return scale

    def declaration(multiplier: float) -> sh.ShockGroup:
        return sh.ShockGroup(
            shocks={"eps": sh.Normal(mu=0, sigma=scale_factory(multiplier))},
            nodes=sh.Product(eps=sh.GaussHermite(3)),
        )

    first, same, different = declaration(0.2), declaration(0.2), declaration(0.3)
    assert first.has_same_laws_as(same)
    assert not first.has_same_laws_as(different)


@pytest.mark.parametrize(
    ("nodes", "weights", "match"),
    [
        ([[0.0], [1.0]], [1.5, -0.5], "UserNodes has negative weights"),
        ([[0.0], [1.0]], [0.5, 0.25], "Weights must sum to unity"),
        ([[0.0], [np.nan]], [0.5, 0.5], "finite nonempty"),
        ([[0.0], [np.inf]], [0.5, 0.5], "finite nonempty"),
    ],
)
def test_current_iid_law_refuses_malformed_nodes_before_any_model(
    *, nodes: list[list[float]], weights: list[float], match: str
) -> None:
    """A malformed current-IID law is refused at its declaration."""
    with pytest.raises(ShockDeclarationError, match=match):
        sh.UserNodes(nodes=np.array(nodes), weights=np.array(weights))


@lcm.categorical(ordered=False)
class _OrderRegimeId:
    alive: ScalarInt
    dead: ScalarInt


def _order_log_utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _order_bequest(wealth: ContinuousState) -> FloatND:
    return jnp.sqrt(wealth)


def _order_next_wealth(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    income: FloatND,
    bonus: FloatND,
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + jnp.exp(income) + bonus


def _order_affordable(
    *, consumption: ContinuousAction, wealth: ContinuousState
) -> BoolND:
    return consumption <= wealth


def _correlated_pair(*, written: tuple[str, ...]) -> sh.ShockGroup:
    """Income and bonus, correlated, with the `shocks` keys written in `written`."""
    laws: dict[sh.ShockName, sh.Law] = {
        "income": sh.Normal(mu=0.0, sigma=0.2),
        "bonus": sh.Normal(mu=0.0, sigma=0.1),
    }
    return sh.ShockGroup(
        shocks={name: laws[name] for name in written},
        order=("income", "bonus"),
        correlation=((1.0, 0.4), (0.4, 1.0)),
        nodes=sh.Product(income=sh.GaussHermite(3), bonus=sh.GaussHermite(5)),
    )


def _model_with(
    *, group: sh.ShockGroup, fixed_params: dict[str, float] | None = None
) -> lcm.Model:
    wealth = lcm.LinSpacedGrid(
        start=1.0, stop=20.0, n_points=10, off_grid="extrapolate"
    )
    return lcm.Model(
        regimes={
            "alive": lcm.Regime(
                states={"wealth": wealth},
                state_transitions={"wealth": _order_next_wealth},
                actions={
                    "consumption": lcm.LinSpacedGrid(start=0.5, stop=10.0, n_points=15)
                },
                functions={"utility": _order_log_utility},
                constraints={"affordable": _order_affordable},
                shocks=("pay",),
            ),
            "dead": lcm.Regime(
                states={"wealth": wealth}, functions={"utility": _order_bequest}
            ),
        },
        shocks={"pay": group},
        ages=lcm.AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_OrderRegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"alive": (0, 1), "dead": 2}},
        fixed_params={} if fixed_params is None else fixed_params,
    )


def test_shock_order_comes_from_order_not_from_the_shocks_mapping() -> None:
    """Writing the `shocks` keys in another order changes no node, weight or value."""
    first = _correlated_pair(written=("income", "bonus"))
    second = _correlated_pair(written=("bonus", "income"))
    assert first.fingerprint == second.fingerprint
    assert first.has_same_laws_as(second)
    first_nodes = first.resolve_nodes(group_name="pay", age=0)
    second_nodes = second.resolve_nodes(group_name="pay", age=0)
    np.testing.assert_array_equal(first_nodes.base_nodes, second_nodes.base_nodes)
    np.testing.assert_array_equal(first_nodes.weights, second_nodes.weights)
    assert first_nodes.fingerprint == second_nodes.fingerprint
    first_draws = first.realise(nodes=first_nodes)
    second_draws = second.realise(nodes=second_nodes)
    np.testing.assert_array_equal(first_draws.weights, second_draws.weights)
    for name in ("income", "bonus"):
        np.testing.assert_array_equal(
            first_draws.values[name], second_draws.values[name]
        )

    first_values = _model_with(group=first).solve(
        params={"discount_factor": 0.95}, log_level="off"
    )
    second_values = _model_with(group=second).solve(
        params={"discount_factor": 0.95}, log_level="off"
    )
    for step, regimes in first_values.values.items():
        for regime in regimes:
            np.testing.assert_array_equal(
                second_values.value_array(step=step, regime=regime).to_numpy(),
                first_values.value_array(step=step, regime=regime).to_numpy(),
            )


def test_shock_order_decides_the_joint_law() -> None:
    """The same `shocks` mapping under another `order` is another joint law."""
    group = _correlated_pair(written=("income", "bonus"))
    swapped = sh.ShockGroup(
        shocks=group.shocks,
        order=("bonus", "income"),
        correlation=group.correlation,
        nodes=group.nodes,
    )
    assert group.order == ("income", "bonus")
    assert not group.has_same_laws_as(swapped)
    assert group.fingerprint != swapped.fingerprint


def test_single_shock_fills_its_order() -> None:
    assert _normal_group().order == ("eps",)


@pytest.mark.parametrize(
    ("order", "match"),
    [
        ((), "needs `order`"),
        (("income",), r"missing \['bonus'\]"),
        (("income", "bonus", "wage"), r"not a shock of the group: \['wage'\]"),
        (("income", "income", "bonus"), r"named more than once: \['income'\]"),
    ],
)
def test_missing_or_wrong_shock_order_is_refused(
    *, order: tuple[str, ...], match: str
) -> None:
    with pytest.raises(ShockDeclarationError, match=match):
        sh.ShockGroup(
            shocks={
                "bonus": sh.Normal(mu=0.0, sigma=0.1),
                "income": sh.Normal(mu=0.0, sigma=0.2),
            },
            order=order,
            nodes=sh.Product(income=sh.GaussHermite(3), bonus=sh.GaussHermite(3)),
        )


def test_wrong_order_of_a_single_shock_is_refused() -> None:
    with pytest.raises(ShockDeclarationError, match=r"not a shock of the group"):
        sh.ShockGroup(
            shocks={"eps": sh.Normal(mu=0.0, sigma=1.0)},
            order=("other",),
            nodes=sh.Product(eps=sh.GaussHermite(3)),
        )


_FIXED_MEAN_PARAMS = ("delta", "alpha", "charlie", "bravo")


def _mean_of_four(
    *, delta: float, alpha: float, charlie: float, bravo: float
) -> FloatND:
    return jnp.asarray(delta + alpha + charlie + bravo)


def _model_with_model_level_fixed_mean_params() -> lcm.Model:
    """A group whose callable mean reads four parameters fixed at model level."""
    group = sh.ShockGroup(
        shocks={
            "income": sh.Normal(mu=_mean_of_four, sigma=0.2),
            "bonus": sh.Normal(mu=0.0, sigma=0.1),
        },
        order=("income", "bonus"),
        correlation=((1.0, 0.4), (0.4, 1.0)),
        nodes=sh.Product(income=sh.GaussHermite(3), bonus=sh.GaussHermite(5)),
    )
    return _model_with(group=group, fixed_params=dict.fromkeys(_FIXED_MEAN_PARAMS, 0.0))


@pytest.mark.parametrize("hash_seed", [1, 2])
def test_fixed_group_params_keep_the_order_of_fixed_params(hash_seed: int) -> None:
    """Parameters bound into a group are listed as `fixed_params` declares them."""
    builder = _model_with_model_level_fixed_mean_params.__name__
    script = (
        f"from tests.test_shocks import {builder}\n"
        f"model = {builder}()\n"
        "report(list(model.fixed_params['pay']))\n"
    )

    got = run_with_hash_seed(script=script, hash_seed=hash_seed)

    assert got == list(_FIXED_MEAN_PARAMS)
