"""Real finite-policy leaves retain their addresses and remain dynamic operands."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import ClassVar, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.published_policy import NNBEGMSimPolicy
from _lcm.execution.core_program import (
    CoreArguments,
    CoreProgram,
    _value_read_argument_leaf,
    materialize_core_program,
)
from _lcm.execution.value_transfer import ValueArtifactKind, ValueInputChannel
from _lcm.simulation import compile as simulation_compile
from _lcm.simulation.policy_programs import (
    POLICY_PREPARE,
    POLICY_RANK,
    ReplayPayload,
    _Rank,
)
from _lcm.simulation.programs import _AgentTiled
from _lcm.simulation.runtime import (
    SimulationDispatchContext,
    SimulationRuntime,
    _build_context,
)
from _lcm.typing import PytreeValue
from lcm import ExecutionConfig, Model
from lcm.solver_api import SIMULATION_POLICY
from tests.test_models import n_nbegm_discrete_toy as discrete_toy
from tests.test_models import n_nbegm_toy as smooth_toy
from tests.test_models.initial_nodes import initial_nodes_of

type CandidateBank = tuple[jax.Array, jax.Array, jax.Array, jax.Array]
type RankedBank = tuple[Mapping[str, jax.Array], jax.Array, jax.Array]


@dataclass(frozen=True, kw_only=True)
class _Call:
    program: CoreProgram
    arguments: CoreArguments
    result: PytreeValue
    n_agents: int


def _own_copy(leaf: PytreeValue) -> PytreeValue:
    if isinstance(leaf, jax.Array):
        return jax.device_put(leaf, may_alias=False)
    return leaf


def _retained(arguments: CoreArguments) -> CoreArguments:
    """Keep the call's operands alive past the period that owns them.

    A value read from a regime on another device reaches the dispatch as a
    transfer copy the engine releases once the period's last reader commits, so
    a later re-dispatch holds its own copy. The payload stays the dispatched
    object: its leaves are what the correspondence checks compare.
    """
    return frozendict(
        {
            name: value if name == "payload" else jax.tree.map(_own_copy, value)
            for name, value in arguments.items()
        }
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _RecordingRuntime(SimulationRuntime):
    calls: list[_Call] = field(default_factory=list)
    # A simulate call builds its own runtime; keep each one it constructs.
    instances: ClassVar[list[_RecordingRuntime]] = []

    def __post_init__(self) -> None:
        _RecordingRuntime.instances.append(self)

    def dispatch(
        self,
        *,
        program: CoreProgram,
        arguments: CoreArguments,
        period: int,
        n_agents: int,
        residency: SimulationDispatchContext | None = None,
    ) -> PytreeValue:
        result = super().dispatch(
            program=program,
            arguments=arguments,
            period=period,
            n_agents=n_agents,
            residency=residency,
        )
        if program.name in (POLICY_PREPARE, POLICY_RANK):
            self.calls.append(
                _Call(
                    program=program,
                    arguments=_retained(arguments),
                    result=result,
                    n_agents=n_agents,
                )
            )
        return result


@dataclass(frozen=True, kw_only=True)
class _ProducedCase:
    policy: NNBEGMSimPolicy
    runtime: _RecordingRuntime
    preparation: _Call
    ranking: _Call


@pytest.fixture(
    scope="module",
    params=((False, 0), (False, 1), (True, 0), (True, 1)),
    ids=("smooth-row0", "smooth-row1", "discrete-row0", "discrete-row1"),
)
def produced_case(request: pytest.FixtureRequest) -> _ProducedCase:
    """Obtain real producer arrays and arguments from actual public dispatch."""
    discrete, row = request.param
    factory = discrete_toy if discrete else smooth_toy
    base = factory.build_model(variant="n_nbegm", n_periods=2)
    model = Model(
        edges=base.edges,
        regimes=base.user_regimes,
        ages=base.ages,
        regime_id_class=smooth_toy.RegimeId,
        fixed_params=base.fixed_params,
        # Unbudgeted: the fixture reads the executor cached per agent width, which
        # a budget replaces with one keyed by the padded population.
        execution_config=ExecutionConfig(
            axis_widths={"agent": 1}, device_memory_bytes=None
        ),
        initial_nodes=initial_nodes_of(model=base),
    )
    params = {"discount_factor": 0.95}
    if discrete:
        params["premium"] = 0.25
    solution = model.solve(params=params, log_level="off")
    policy = solution.replay_artifacts.project(SIMULATION_POLICY)[0]["alive"]
    assert isinstance(policy, NNBEGMSimPolicy)
    _RecordingRuntime.instances.clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(simulation_compile, "SimulationRuntime", _RecordingRuntime)
        model.simulate(
            params=params,
            solution=solution,
            initial_conditions={
                "wealth": np.array([4.3, 11.7]),
                "illiquid": np.array([1.37, 6.6]),
                "age": np.array([20.0, 20.0]),
                "regime_id": np.zeros(2, dtype=np.int32),
            },
            log_level="off",
            seed=17,
        )
    (runtime,) = [
        instance for instance in _RecordingRuntime.instances if instance.calls
    ]
    assert [call.program.name for call in runtime.calls] == [
        POLICY_PREPARE,
        POLICY_RANK,
        POLICY_PREPARE,
        POLICY_RANK,
    ]
    assert [call.n_agents for call in runtime.calls] == [1, 1, 1, 1]
    preparation, ranking = runtime.calls[2 * row : 2 * row + 2]
    runtime.calls.clear()
    return _ProducedCase(
        policy=policy, runtime=runtime, preparation=preparation, ranking=ranking
    )


def _assert_correspondence(*, case: _ProducedCase, call: _Call) -> None:
    wrapped = ReplayPayload.from_policy(case.policy)
    producer_leaves, producer_structure = jax.tree_util.tree_flatten_with_path(
        case.policy
    )
    restored = wrapped.restore()
    assert type(restored) is NNBEGMSimPolicy
    assert wrapped.structure == producer_structure
    assert restored.state_names == case.policy.state_names
    assert restored.inner_action_name == case.policy.inner_action_name
    assert restored.outer_action_name == case.policy.outer_action_name
    assert restored.discrete_action_names == case.policy.discrete_action_names
    assert restored.n_keeper_candidates == case.policy.n_keeper_candidates
    assert restored.replay_capability is case.policy.replay_capability
    assert jax.tree_util.tree_structure(restored) == producer_structure
    assert all(
        actual is original
        for actual, (_, original) in zip(
            jax.tree_util.tree_leaves(restored), producer_leaves, strict=True
        )
    )
    materialized = materialize_core_program(
        program=call.program,
        context=_build_context(
            arguments=frozendict({**call.arguments, "payload": wrapped}), period=0
        ),
    )
    reads = tuple(
        read
        for read in materialized.requirements.value_reads
        if read.target.kind is ValueArtifactKind.REPLAY_ARTIFACT_LEAF
    )
    expected = {
        tuple(f"{type(step).__name__}:{step}" for step in path): value
        for path, value in producer_leaves
    }
    assert len(reads) == len(expected)
    assert {read.target.leaf_path for read in reads} == set(expected)
    for read in reads:
        assert read.target.period == 0
        assert read.target.regime == "alive"
        assert read.target.artifact_key == SIMULATION_POLICY
        assert read.source.source_period == 0
        assert read.source.source_regime == "alive"
        assert read.source.core_key == call.program.name
        assert read.source.channel is ValueInputChannel.CURRENT_REPLAY_ARTIFACT
        assert (
            _value_read_argument_leaf(program=materialized, read=read)
            is expected[read.target.leaf_path]
        )


def test_real_producer_leaves_match_every_declared_locator(
    produced_case: _ProducedCase,
) -> None:
    """Both stages name every actual producer leaf without converting its metadata."""
    for call in (produced_case.preparation, produced_case.ranking):
        _assert_correspondence(case=produced_case, call=call)


def test_correspondence_rejects_a_same_shaped_source_leaf_swap(
    produced_case: _ProducedCase,
) -> None:
    """A wrong logical binding cannot hide behind identical dtype and shape."""
    for call in (produced_case.preparation, produced_case.ranking):
        reads = call.program.requirements.value_reads
        first, second = [
            i
            for i, read in enumerate(reads)
            if read.target.kind is ValueArtifactKind.REPLAY_ARTIFACT_LEAF
        ][:2]
        changed_reads = tuple(
            replace(read, source=reads[second].source)
            if i == first
            else replace(read, source=reads[first].source)
            if i == second
            else read
            for i, read in enumerate(reads)
        )
        changed = replace(
            call,
            program=replace(
                call.program,
                requirements=replace(
                    call.program.requirements, value_reads=changed_reads
                ),
            ),
        )
        with pytest.raises(AssertionError):
            _assert_correspondence(case=produced_case, call=changed)


def _dispatch_same_executable(
    *,
    case: _ProducedCase,
    call: _Call,
    arguments: CoreArguments,
) -> PytreeValue:
    original = case.runtime.prepare(
        program=call.program,
        arguments=call.arguments,
        period=0,
        n_agents=call.n_agents,
    )
    replacement = case.runtime.prepare(
        program=call.program,
        arguments=arguments,
        period=0,
        n_agents=call.n_agents,
    )
    assert replacement is original
    return case.runtime.dispatch(
        program=call.program,
        arguments=arguments,
        period=0,
        n_agents=call.n_agents,
    )


def test_replacement_payload_changes_cached_prepare_and_rank(
    produced_case: _ProducedCase,
) -> None:
    """One compiled pair reads a replacement bank, then the original bank again."""
    case = produced_case
    original_payload = cast("ReplayPayload", case.preparation.arguments["payload"])
    replacement = ReplayPayload.from_policy(
        replace(
            original_payload.restore(),
            candidate_value=jnp.full_like(case.policy.candidate_value, jnp.nan),
        )
    )
    assert replacement.structure == original_payload.structure
    bank = cast(
        "CandidateBank",
        _dispatch_same_executable(
            case=case,
            call=case.preparation,
            arguments=frozendict(
                {**case.preparation.arguments, "payload": replacement}
            ),
        ),
    )
    original_bank = cast("CandidateBank", case.preparation.result)
    assert np.any(np.isfinite(np.asarray(original_bank[2])))
    np.testing.assert_array_equal(bank[0], original_bank[0])
    np.testing.assert_array_equal(bank[1], original_bank[1])
    assert not np.any(np.isfinite(np.asarray(bank[2])))
    assert not np.any(np.asarray(bank[3]))
    ranked = cast(
        "RankedBank",
        _dispatch_same_executable(
            case=case,
            call=case.ranking,
            arguments=frozendict(
                {**case.ranking.arguments, "payload": replacement, "bank": bank}
            ),
        ),
    )
    assert np.all(np.isneginf(np.asarray(ranked[1])))
    for name, action in ranked[0].items():
        if name in case.policy.discrete_action_names:
            np.testing.assert_array_equal(action, -jnp.ones_like(action))
        else:
            assert np.all(np.isnan(np.asarray(action)))
    np.testing.assert_array_equal(
        ranked[2], np.zeros(case.ranking.n_agents, dtype=bool)
    )
    for call in (case.preparation, case.ranking):
        restored = _dispatch_same_executable(
            case=case, call=call, arguments=call.arguments
        )
        assert jax.tree_util.tree_structure(restored) == jax.tree_util.tree_structure(
            call.result
        )
        for actual, expected in zip(
            jax.tree_util.tree_leaves(restored),
            jax.tree_util.tree_leaves(call.result),
            strict=True,
        ):
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "produced_case",
    [(True, 0), (True, 1)],
    indirect=True,
    ids=("discrete-row0", "discrete-row1"),
)
def test_replacement_discrete_codes_remain_dynamic_in_cached_rank(
    produced_case: _ProducedCase,
) -> None:
    """The optional fifth payload leaf is consumed by the same compiled ranker."""
    case = produced_case
    assert case.policy.discrete_action_names
    call = case.ranking
    original = cast("RankedBank", call.result)
    (name,) = case.policy.discrete_action_names
    replacement_code = 1 - int(original[0][name][0])
    payload = cast("ReplayPayload", call.arguments["payload"])
    codes = payload.restore().candidate_discrete_actions
    assert codes is not None
    replacement = ReplayPayload.from_policy(
        replace(
            payload.restore(),
            candidate_discrete_actions=jnp.full_like(codes, replacement_code),
        )
    )
    ranked = cast(
        "RankedBank",
        _dispatch_same_executable(
            case=case,
            call=call,
            arguments=frozendict({**call.arguments, "payload": replacement}),
        ),
    )
    assert np.all(np.isfinite(np.asarray(ranked[1])))
    np.testing.assert_array_equal(
        ranked[0][name], np.full(call.n_agents, replacement_code)
    )
    assert int(ranked[0][name][0]) != int(original[0][name][0])


def _tied_q_and_f[Ignored](
    *, consumption: jax.Array, **arguments: Ignored
) -> tuple[jax.Array, jax.Array]:
    del arguments
    return jnp.ones_like(consumption), jnp.ones_like(consumption, dtype=bool)


def test_actual_rank_program_keeps_first_tie_and_ignores_dropped_candidates(
    produced_case: _ProducedCase,
) -> None:
    """The real tiled rank body takes the first live member of a published tie."""
    case = produced_case
    wrapper = case.ranking.program.function
    assert isinstance(wrapper, _AgentTiled)
    body = wrapper.func
    assert isinstance(body, _Rank)
    regime = replace(
        body.regime,
        simulation=replace(
            body.regime.simulation,
            Q_and_F=frozendict({0: _tied_q_and_f}),
        ),
    )
    call = replace(
        case.ranking,
        program=replace(
            case.ranking.program,
            function=replace(wrapper, func=replace(body, regime=regime)),
        ),
    )
    original_bank = cast("CandidateBank", case.preparation.result)
    next_candidate = case.policy.n_keeper_candidates
    assert np.all(
        np.asarray(original_bank[1][:, 0])
        != np.asarray(original_bank[1][:, next_candidate])
    )
    for first_live in (True, False):
        represented = jnp.zeros_like(original_bank[3]).at[:, next_candidate].set(True)
        represented = represented.at[:, 0].set(first_live)
        bank = (
            jnp.ones_like(original_bank[0]),
            original_bank[1],
            jnp.zeros_like(original_bank[2]),
            represented,
        )
        ranked = cast(
            "RankedBank",
            _dispatch_same_executable(
                case=case,
                call=call,
                arguments=frozendict({**call.arguments, "bank": bank}),
            ),
        )
        winner = 0 if first_live else next_candidate
        np.testing.assert_array_equal(
            ranked[0][case.policy.inner_action_name], np.ones(call.n_agents)
        )
        np.testing.assert_array_equal(
            ranked[0][case.policy.outer_action_name], original_bank[1][:, winner]
        )
        np.testing.assert_array_equal(ranked[1], np.ones(call.n_agents))
        if case.policy.candidate_discrete_actions is not None:
            for index, name in enumerate(case.policy.discrete_action_names):
                np.testing.assert_array_equal(
                    ranked[0][name],
                    jnp.broadcast_to(
                        case.policy.candidate_discrete_actions[winner, index],
                        (call.n_agents,),
                    ),
                )
