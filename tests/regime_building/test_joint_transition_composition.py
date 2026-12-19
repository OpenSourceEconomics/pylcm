"""Composition boundaries for transition-local joint lotteries."""

import json
import os
import shutil
import subprocess
import textwrap
from collections.abc import Callable
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.regime_building.processing import regime_declares_phased
from _lcm.regime_law import bind_regime_law
from lcm import (
    AgeGrid,
    ExecutionConfig,
    JointTransition,
    LinSpacedGrid,
    Model,
    Phased,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import (
    InvalidNameError,
    ModelInitializationError,
    RegimeInitializationError,
)
from lcm.regime import FunctionEntry
from lcm.typing import (
    ContinuousState,
    FloatND,
    FunctionName,
    ScalarInt,
    UserParams,
)


@categorical(ordered=False)
class _OneTargetRegimeId:
    source: ScalarInt
    target: ScalarInt


@categorical(ordered=False)
class _TwoTargetRegimeId:
    source: ScalarInt
    target_a: ScalarInt
    target_b: ScalarInt


def _zero_utility() -> FloatND:
    return jnp.asarray(0.0)


def _value_utility(value: ContinuousState) -> FloatND:
    return value


def _value_a_utility(value_a: ContinuousState) -> FloatND:
    return value_a


def _value_b_utility(value_b: ContinuousState) -> FloatND:
    return value_b


def _wealth_utility(wealth: ContinuousState) -> FloatND:
    return wealth


def _wealth_plus_income_utility(
    *, wealth: ContinuousState, income: ContinuousState
) -> FloatND:
    return wealth + income


def _certain_target() -> FloatND:
    return jnp.asarray(1.0)


def _half_target() -> FloatND:
    return jnp.asarray(0.5)


def _joint_probabilities() -> FloatND:
    return jnp.asarray([0.5, 0.5])


def _one_node_probabilities() -> FloatND:
    return jnp.asarray([1.0])


def _read_match(match: frozendict[str, FloatND]) -> FloatND:
    return match["wealth"]


def _next_wealth(matched_wealth: FloatND) -> FloatND:
    return matched_wealth


def _read_income(*, next_wealth: FloatND, match: frozendict[str, FloatND]) -> FloatND:
    return next_wealth + match["income"]


def _next_income(matched_income: FloatND) -> FloatND:
    return matched_income


@pytest.mark.parametrize(
    "order", [(), ("wealth",), ("income", "income"), ("income", "x")]
)
def test_joint_output_order_requires_each_output_once(order: tuple[str, ...]) -> None:
    with pytest.raises(RegimeInitializationError, match="output_order"):
        JointTransition(
            support_size=2,
            support=jnp.asarray([0.0, 1.0]),
            probabilities=_joint_probabilities,
            outputs={"income": _next_income, "wealth": _next_wealth},
            output_order=order,
        )


def _helper_model() -> Model:
    source = Regime(
        functions={
            "utility": _zero_utility,
            "matched_wealth": _read_match,
            "matched_income": _read_income,
        },
        joint_transitions={
            "target": {
                "match": JointTransition(
                    support_size=2,
                    support={
                        "wealth": jnp.asarray([0.0, 1.0]),
                        "income": jnp.asarray([0.0, 1.0]),
                    },
                    probabilities=_joint_probabilities,
                    outputs={
                        "wealth": _next_wealth,
                        "income": _next_income,
                    },
                    output_order=("income", "wealth"),
                )
            }
        },
    )
    target = Regime(
        states={
            "wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=2),
            "income": LinSpacedGrid(start=0.0, stop=2.0, n_points=3),
        },
        functions={"utility": _wealth_plus_income_utility},
    )
    return Model(
        edges={"source": {"target": 0}},
        regimes={"target": target, "source": source},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_OneTargetRegimeId,
        enable_jit=False,
        execution_config=ExecutionConfig(device_memory_bytes=None),
        initial_nodes={0: "source"},
    )


def _helper_params() -> UserParams:
    return {
        "source": {
            "target": {
                "match": {"support": {}, "probabilities": {}},
                "next_wealth": {},
                "next_income": {},
            },
            "matched_wealth": {},
            "matched_income": {},
            "koopmans_aggregator": {"discount_factor": 1.0},
        },
        "target": {"utility": {}},
    }


def test_joint_output_helpers_inherit_node_and_sibling_output_namespace() -> None:
    """Transition helpers inherit the target's node and next-output namespace."""
    model = _helper_model()
    source = model._regimes["source"]
    for phase in (source.solution, source.simulation):
        assert phase.transition_plans["target"].output_order == ("income", "wealth")

    assert model._params_template["source"]["matched_wealth"] == {}
    assert model._params_template["source"]["matched_income"] == {}

    solution = model.solve(params=_helper_params(), log_level="debug").values

    # Nodes are (wealth, income) = (0, 0) and (1, 2), so E[V] = 1.5.
    np.testing.assert_allclose(np.asarray(solution[0]["source"]), 1.5)


def _next_value(match: FloatND) -> FloatND:
    return match


def _bad_utility(match: FloatND) -> FloatND:
    return match


def _bad_helper(match: FloatND) -> FloatND:
    return match


def _utility_from_bad_helper(bad_helper: FloatND) -> FloatND:
    return bad_helper


@pytest.mark.parametrize(
    "functions",
    [
        {"utility": _bad_utility},
        {"utility": _utility_from_bad_helper, "bad_helper": _bad_helper},
    ],
    ids=["direct", "through-helper"],
)
def test_nontransition_consumers_cannot_read_a_joint_node(
    functions: dict[FunctionName, FunctionEntry],
) -> None:
    """A transition-local node cannot be rebound to a user parameter in utility."""
    source = Regime(
        functions=functions,
        joint_transitions={
            "target": {
                "match": JointTransition(
                    support_size=1,
                    support=jnp.asarray([1.0]),
                    probabilities=_one_node_probabilities,
                    outputs={"value": _next_value},
                )
            }
        },
    )
    target = Regime(
        states={"value": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)},
        functions={"utility": _value_utility},
    )

    with pytest.raises(
        InvalidNameError, match=r"utility.*joint.*match|utility.*match.*transition"
    ):
        Model(
            edges={"source": {"target": 0}},
            regimes={"target": target, "source": source},
            ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
            regime_id_class=_OneTargetRegimeId,
            enable_jit=False,
            execution_config=ExecutionConfig(device_memory_bytes=None),
            initial_nodes={0: "source"},
        )


def _probabilities_reading_match(match: FloatND) -> FloatND:
    return jnp.asarray([1.0 + 0.0 * match])


def test_joint_probabilities_cannot_read_a_joint_node() -> None:
    """Sibling-conditional lotteries remain unsupported and fail at construction."""
    source = Regime(
        functions={"utility": _zero_utility},
        joint_transitions={
            "target": {
                "match": JointTransition(
                    support_size=1,
                    support=jnp.asarray([1.0]),
                    probabilities=_probabilities_reading_match,
                    outputs={"value": _next_value},
                )
            }
        },
    )
    target = Regime(
        states={"value": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)},
        functions={"utility": _value_utility},
    )

    with pytest.raises(
        InvalidNameError,
        match=r"probabilit.*match.*lotter|probabilit.*joint.*match",  # codespell:ignore
    ):
        Model(
            edges={"source": {"target": 0}},
            regimes={"target": target, "source": source},
            ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
            regime_id_class=_OneTargetRegimeId,
            enable_jit=False,
            execution_config=ExecutionConfig(device_memory_bytes=None),
            initial_nodes={0: "source"},
        )


def _next_a(match_a: FloatND) -> FloatND:
    return match_a


def _next_b(*, match_a: FloatND, match_b: FloatND) -> FloatND:
    return match_a + match_b


def test_joint_node_is_scoped_to_its_declared_target() -> None:
    """A node on source→A is unavailable to an output on source→B."""
    source = Regime(
        functions={"utility": _zero_utility},
        joint_transitions={
            "target_a": {
                "match_a": JointTransition(
                    support_size=1,
                    support=jnp.asarray([1.0]),
                    probabilities=_one_node_probabilities,
                    outputs={"value_a": _next_a},
                )
            },
            "target_b": {
                "match_b": JointTransition(
                    support_size=1,
                    support=jnp.asarray([2.0]),
                    probabilities=_one_node_probabilities,
                    outputs={"value_b": _next_b},
                )
            },
        },
    )
    target_a = Regime(
        states={"value_a": LinSpacedGrid(start=0.0, stop=2.0, n_points=3)},
        functions={"utility": _value_a_utility},
    )
    target_b = Regime(
        states={"value_b": LinSpacedGrid(start=0.0, stop=4.0, n_points=5)},
        functions={"utility": _value_b_utility},
    )

    with pytest.raises(
        ModelInitializationError, match=r"match_a.*target_b|target_b.*match_a"
    ):
        Model(
            edges={
                "source": Transition(
                    targets={"target_a": 0, "target_b": 0},
                    law={
                        "target_a": StochasticTransition(func=_half_target),
                        "target_b": StochasticTransition(func=_half_target),
                    },
                )
            },
            regimes={
                "target_b": target_b,
                "target_a": target_a,
                "source": source,
            },
            ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
            regime_id_class=_TwoTargetRegimeId,
            enable_jit=False,
            execution_config=ExecutionConfig(device_memory_bytes=None),
            initial_nodes={0: "source"},
        )


def _phase_kernel(probabilities: Callable[..., FloatND]) -> JointTransition:
    return JointTransition(
        support_size=1,
        support=jnp.asarray([1.0]),
        probabilities=probabilities,
        outputs={"value": _next_value},
    )


def test_regime_declares_phased_sees_nested_joint_transition_variants() -> None:
    """Phase-sensitive policy reuse sees `Phased` nested below target and kernel."""
    regime = Regime(
        functions={"utility": _zero_utility},
        joint_transitions={
            "target": {
                "match": Phased(
                    solve=_phase_kernel(_one_node_probabilities),
                    simulate=_phase_kernel(_one_node_probabilities),
                )
            }
        },
    )
    law = bind_regime_law(
        transition=frozendict({"target": StochasticTransition(func=_certain_target)})
    )

    assert regime_declares_phased(user_regime=regime, law=law)


def test_identity_invariant_nested_joint_transition_is_not_phased() -> None:
    """One shared kernel object is replay-invariant across both phases."""
    kernel = _phase_kernel(_one_node_probabilities)
    regime = Regime(
        functions={"utility": _zero_utility},
        joint_transitions={"target": {"match": Phased(solve=kernel, simulate=kernel)}},
    )
    law = bind_regime_law(
        transition=frozendict({"target": StochasticTransition(func=_certain_target)})
    )

    assert not regime_declares_phased(user_regime=regime, law=law)


def _support_reading_wealth(wealth: ContinuousState) -> FloatND:
    return jnp.asarray([wealth])


def _support_reading_next_value(next_value: FloatND) -> FloatND:
    return jnp.asarray([next_value])


@pytest.mark.parametrize(
    ("support", "message"),
    [
        (_support_reading_wealth, r"support.*wealth.*state|support.*runtime.*wealth"),
        (
            _support_reading_next_value,
            r"support.*next_value|next_value.*support",
        ),
    ],
    ids=["source-state", "next-output"],
)
def test_joint_support_cannot_read_runtime_transition_values(
    *, support: Callable[..., FloatND], message: str
) -> None:
    """Declared support is hoistable: only period, age, and params may enter it."""
    source = Regime(
        states={"wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)},
        state_transitions={"wealth": fixed_transition("wealth")},
        functions={"utility": _wealth_utility},
        joint_transitions={
            "target": {
                "match": JointTransition(
                    support_size=1,
                    support=support,
                    probabilities=_one_node_probabilities,
                    outputs={"value": _next_value},
                )
            }
        },
    )
    target = Regime(
        states={"value": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)},
        functions={"utility": _value_utility},
    )

    with pytest.raises(InvalidNameError, match=message):
        Model(
            edges={"source": {"target": 0}},
            regimes={"target": target, "source": source},
            ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
            regime_id_class=_OneTargetRegimeId,
            enable_jit=False,
            execution_config=ExecutionConfig(device_memory_bytes=None),
            initial_nodes={0: "source"},
        )


def _probabilities_reading_next_value(next_value: FloatND) -> FloatND:
    return jnp.asarray([1.0 + 0.0 * next_value])


def test_joint_probabilities_cannot_read_a_next_output() -> None:
    """Weights are formed before output realization and cannot condition on it."""
    source = Regime(
        functions={"utility": _zero_utility},
        joint_transitions={
            "target": {
                "match": JointTransition(
                    support_size=1,
                    support=jnp.asarray([1.0]),
                    probabilities=_probabilities_reading_next_value,
                    outputs={"value": _next_value},
                )
            }
        },
    )
    target = Regime(
        states={"value": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)},
        functions={"utility": _value_utility},
    )

    with pytest.raises(
        (InvalidNameError, ModelInitializationError),
        match=r"probabilit.*(next_value|match).*(draw|transition)"  # codespell:ignore
        r"|next_value.*probabilit",  # codespell:ignore
    ):
        Model(
            edges={"source": {"target": 0}},
            regimes={"target": target, "source": source},
            ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
            regime_id_class=_OneTargetRegimeId,
            enable_jit=False,
            execution_config=ExecutionConfig(device_memory_bytes=None),
            initial_nodes={0: "source"},
        )


def _phase_schema_solve_support() -> frozendict[str, FloatND]:
    return frozendict({"value": jnp.asarray([1.0, 2.0])})


def _phase_schema_simulate_support() -> frozendict[str, FloatND]:
    return frozendict({"value": jnp.asarray([1, 2], dtype=jnp.int32)})


def _phase_schema_output(match: frozendict[str, FloatND]) -> FloatND:
    return jnp.asarray(match["value"], dtype=float)


def test_callable_phased_support_keeps_one_static_schema() -> None:
    """Params-bound preflight compares callable support schemas across phases."""
    source = Regime(
        functions={"utility": _zero_utility},
        joint_transitions={
            "target": {
                "match": Phased(
                    solve=JointTransition(
                        support_size=2,
                        support=_phase_schema_solve_support,
                        probabilities=_joint_probabilities,
                        outputs={"wealth": _phase_schema_output},
                    ),
                    simulate=JointTransition(
                        support_size=2,
                        support=_phase_schema_simulate_support,
                        probabilities=_joint_probabilities,
                        outputs={"wealth": _phase_schema_output},
                    ),
                )
            }
        },
    )
    target = Regime(
        states={"wealth": LinSpacedGrid(start=0.0, stop=3.0, n_points=4)},
        functions={"utility": _wealth_utility},
    )
    model = Model(
        edges={"source": {"target": 0}},
        regimes={"target": target, "source": source},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_OneTargetRegimeId,
        enable_jit=False,
        execution_config=ExecutionConfig(device_memory_bytes=None),
        initial_nodes={0: "source"},
    )

    with pytest.raises(
        RegimeInitializationError,
        match=r"support changed.*static pytree signature.*dtypes",
    ):
        model.solve(
            params={
                "source": {
                    "target": {
                        "match": {"support": {}, "probabilities": {}},
                        "next_wealth": {},
                    },
                    "koopmans_aggregator": {"discount_factor": 1.0},
                },
                "target": {"utility": {}},
            },
            log_level="debug",
        )


@pytest.mark.parametrize(
    ("written_order", "hash_seed"),
    [
        (("alpha", "beta", "gamma"), 0),
        (("beta", "alpha", "gamma"), 1),
        (("alpha", "gamma", "beta"), 2),
    ],
)
def test_joint_lottery_axes_follow_the_target_state_layout(
    *, written_order: tuple[str, str, str], hash_seed: int
) -> None:
    """Joint lotteries are ordered by the target's state layout, not as written.

    Each kernel takes the position of its earliest output among the target's
    states (`g`, `a`, `b`), so `gamma`, `alpha`, `beta` in every written order of
    `joint_transitions` and under every hash seed.
    """
    root = Path(__file__).resolve().parents[2]
    script = textwrap.dedent("""
        import json
        from dataclasses import replace
        from unittest.mock import patch
        from typing import Any
        import jax.numpy as jnp
        from lcm import (
            AgeGrid, JointTransition, LinSpacedGrid, Model, Regime, categorical,
        )
        from lcm.typing import ContinuousState, FloatND, ScalarInt
        from _lcm import transition_checks
        from _lcm.regime_building import Q_and_F

        @categorical(ordered=False)
        class RegimeId:
            source: ScalarInt
            target: ScalarInt

        def gamma_output(gamma: FloatND) -> FloatND:
            return gamma
        def alpha_output(alpha: FloatND) -> FloatND:
            return alpha
        def beta_output(beta: FloatND) -> FloatND:
            return beta
        def source_utility() -> float:
            return 0.0
        def target_utility(
            *, g: ContinuousState, a: ContinuousState, b: ContinuousState
        ) -> FloatND:
            return g + 2*a + 3*b
        def p4() -> FloatND:
            return jnp.asarray([0.125, 0.125, 0.25, 0.5])
        def p2() -> FloatND:
            return jnp.asarray([0.25, 0.75])
        def p3() -> FloatND:
            return jnp.asarray([0.25, 0.25, 0.5])
        kernels = {
            'gamma': JointTransition(support_size=4,
                support=jnp.arange(4, dtype=float), probabilities=p4,
                outputs={'g': gamma_output}),
            'alpha': JointTransition(support_size=2,
                support=jnp.arange(2, dtype=float), probabilities=p2,
                outputs={'a': alpha_output}),
            'beta': JointTransition(support_size=3,
                support=jnp.arange(3, dtype=float), probabilities=p3,
                outputs={'b': beta_output}),
        }
        observed = []
        original = Q_and_F._build_target_continuation
        def observe(**kwargs: Any) -> Any:
            result = original(**kwargs)
            if kwargs['target_regime_name'] == 'target':
                observed.append(list(result.lottery_axis_names))
            return result
        Q_and_F._build_target_continuation = observe
        try:
            model = Model(
                edges={'source': {'target': 0}},
                regimes={
                    'source': Regime(
                        functions={'utility': source_utility},
                        joint_transitions={'target': {
                            name: kernels[name] for name in WRITTEN_ORDER
                        }},
                    ),
                    'target': Regime(
                        functions={'utility': target_utility},
                        states={
                            'g': LinSpacedGrid(start=0, stop=3, n_points=4),
                            'a': LinSpacedGrid(start=0, stop=1, n_points=2),
                            'b': LinSpacedGrid(start=0, stop=2, n_points=3),
                        }),
                },
                ages=AgeGrid(start=0, inclusive_stop=1, step='Y'),
                regime_id_class=RegimeId,
                initial_nodes={0: 'source'},
            )
        finally:
            Q_and_F._build_target_continuation = original
        assert observed, 'The model must construct a target continuation'
        phase = model._regimes['source'].solution
        plan = phase.transition_plans['target']
        reversed_lotteries = frozendict({
            name: plan.lotteries[name] for name in reversed(plan.lottery_order)
        })
        assert tuple(reversed_lotteries) != plan.lottery_order
        functions, constraints = phase.feasibility_pools_by_period[0]
        with patch.object(
            transition_checks, 'productmap', wraps=transition_checks.productmap
        ) as product:
            transition_checks._build_off_grid_cell(
                functions=functions, constraints=constraints,
                constraint_order=phase.constraint_order,
                bundle=phase.transitions['target'],
                transition_plans=frozendict({
                    'target': replace(plan, lotteries=reversed_lotteries)
                }),
                target='target', law=phase.compute_regime_transition_probs,
                states=('g', 'a', 'b'),
            )
            observed.append(list(product.call_args.kwargs['variables']))
        print('LOTTERY_AXES=' + json.dumps(observed))
    """)
    pixi = shutil.which("pixi")
    assert pixi is not None
    completed = subprocess.run(  # noqa: S603 - fixed, repository-owned test script
        [
            pixi,
            "run",
            "-e",
            "tests-cpu",
            "python",
            "-c",
            f"WRITTEN_ORDER = {written_order!r}\n{script}",
        ],
        cwd=root,
        env={
            **os.environ,
            "PYTHONHASHSEED": str(hash_seed),
            "JAX_PLATFORMS": "cpu",
            "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root))),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    lines = [
        line
        for line in completed.stdout.splitlines()
        if line.startswith("LOTTERY_AXES=")
    ]
    assert len(lines) == 1, completed.stdout
    observed = json.loads(lines[0].removeprefix("LOTTERY_AXES="))
    assert len(observed) >= 2, "Both continuation and off-grid axes are required"
    assert all(order == ["gamma", "alpha", "beta"] for order in observed), (
        written_order,
        hash_seed,
        observed,
    )
