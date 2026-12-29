"""Regressions for the model authority over labelled solution results."""

import gc
import threading
from dataclasses import dataclass, replace
from typing import cast

import jax
import jax.numpy as jnp
import pytest

import lcm.model as model_module
from _lcm.egm.published_policy import NNBEGMSimPolicy
from _lcm.params.mapping_leaf import MappingLeaf
from _lcm.simulation.entry_allocations import SimulationEntryAllocations
from _lcm.simulation.entry_inputs import SimulationEntryInputs
from _lcm.simulation.residency import measure_buffer_footprint, union_buffer_footprints
from _lcm.solution import model_authority
from _lcm.solution.generation import (
    CanonicalGenerationCache,
    CanonicalModelGeneration,
    canonical_generation_roots,
    canonical_parameter_schema,
)
from _lcm.solution.retained_buffers import retained_artifact_authority_buffers
from _lcm.typing import FlatParams, PytreeValue
from lcm import Model
from lcm.exceptions import InvalidSimulationInputError
from lcm.solver_api import (
    SIMULATION_POLICY,
    ArtifactRef,
    ArtifactStore,
    SolutionResult,
)
from tests.conformance_solver import ReferenceSolver
from tests.solution.test_solution_result import _small_grid_search_inputs
from tests.test_external_solver_conformance import (
    _PARAMS as _CONFORMANCE_PARAMS,
)
from tests.test_external_solver_conformance import (
    _model as _conformance_model,
)
from tests.test_models import n_nbegm_discrete_toy as discrete_toy
from tests.test_models.n_nbegm_toy import RegimeId

_PARAMS = {"discount_factor": 0.95, "alive": {"premium": 1.0}}
_INITIAL = {
    "wealth": jnp.asarray([4.0, 15.0, 24.0]),
    "illiquid": jnp.asarray([0.0, 12.0, 20.0]),
    "age": jnp.full(3, 20.0),
    "regime_id": jnp.full(3, RegimeId.alive, dtype=jnp.int32),
}


def _forward_loop_must_not_run[Argument](**_kwargs: Argument) -> None:
    raise AssertionError("forward simulation ran before model-authority preflight")


def test_co_mutated_value_and_schema_dtype_is_rejected_before_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, params, initial_conditions = _small_grid_search_inputs()
    solution = model.solve(params=params, log_level="off")
    coordinate = next(iter(solution.metadata.value_schemas))
    period, regime_name = coordinate
    original = solution.values[period][regime_name]
    replacement = original.astype(jnp.float16)

    values = {
        p: dict(regime_to_value) for p, regime_to_value in solution.values.items()
    }
    values[period][regime_name] = replacement
    schemas = dict(solution.metadata.value_schemas)
    schemas[coordinate] = replace(schemas[coordinate], dtype=str(replacement.dtype))
    malformed = replace(
        solution,
        values=frozendict({step: frozendict(row) for step, row in values.items()}),
        metadata=replace(solution.metadata, value_schemas=frozendict(schemas)),
    )

    monkeypatch.setattr(
        model_module, "simulate_with_progress", _forward_loop_must_not_run
    )
    with pytest.raises(InvalidSimulationInputError, match="dtype"):
        model.simulate(
            params=params,
            initial_conditions=initial_conditions,
            solution=malformed,
            log_level="off",
        )


def _finite_discrete_solution() -> tuple[
    Model, SolutionResult, ArtifactRef, NNBEGMSimPolicy
]:
    model = discrete_toy.build_model(variant="n_nbegm", n_periods=2)
    solution = model.solve(params=_PARAMS, log_level="off")
    ref = next(ref for ref in solution.replay_artifacts if ref.key == SIMULATION_POLICY)
    policy = cast("NNBEGMSimPolicy", solution.replay_artifacts[ref])
    return model, solution, ref, policy


def test_nnbegm_unknown_discrete_code_is_rejected_before_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, solution, ref, policy = _finite_discrete_solution()
    codes = policy.candidate_discrete_actions
    assert codes is not None
    malformed_codes = codes.at[0, 0].set(jnp.int32(99))
    malformed_policy = replace(policy, candidate_discrete_actions=malformed_codes)
    malformed = replace(
        solution,
        replay_artifacts=ArtifactStore(
            frozendict(solution.replay_artifacts) | frozendict({ref: malformed_policy})
        ),
    )

    monkeypatch.setattr(
        model_module, "simulate_with_progress", _forward_loop_must_not_run
    )
    with pytest.raises(InvalidSimulationInputError, match=r"code|domain"):
        model.simulate(
            params=_PARAMS,
            initial_conditions=dict(_INITIAL),
            solution=malformed,
            log_level="off",
        )


def test_nnbegm_noncanonical_discrete_dtype_is_rejected_before_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, solution, ref, policy = _finite_discrete_solution()
    codes = policy.candidate_discrete_actions
    assert codes is not None
    malformed_policy = replace(policy)
    # Construct an object that could arrive from a corrupted or older serialized
    # result without asking the current constructor to authenticate it first.
    object.__setattr__(
        malformed_policy,
        "candidate_discrete_actions",
        codes.astype(jnp.int16),
    )
    malformed = replace(
        solution,
        replay_artifacts=ArtifactStore(
            frozendict(solution.replay_artifacts) | frozendict({ref: malformed_policy})
        ),
    )

    monkeypatch.setattr(
        model_module, "simulate_with_progress", _forward_loop_must_not_run
    )
    with pytest.raises(InvalidSimulationInputError, match="dtype"):
        model.simulate(
            params=_PARAMS,
            initial_conditions=dict(_INITIAL),
            solution=malformed,
            log_level="off",
        )


def test_nnbegm_self_consistent_omitted_state_axis_is_rejected_before_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, solution, ref, policy = _finite_discrete_solution()
    assert policy.state_names == ("wealth", "illiquid")
    malformed_policy = replace(
        policy,
        state_names=("wealth",),
        candidate_inner_action=policy.candidate_inner_action[..., 0],
        candidate_outer_target=policy.candidate_outer_target[..., 0],
        candidate_value=policy.candidate_value[..., 0],
    )
    malformed = replace(
        solution,
        replay_artifacts=ArtifactStore(
            frozendict(solution.replay_artifacts) | frozendict({ref: malformed_policy})
        ),
    )

    monkeypatch.setattr(
        model_module, "simulate_with_progress", _forward_loop_must_not_run
    )
    with pytest.raises(
        InvalidSimulationInputError,
        match=(
            r"state_names|axis|state/action roles|artifact payloads cannot be detached"
        ),
    ):
        model.simulate(
            params=_PARAMS,
            initial_conditions=dict(_INITIAL),
            solution=malformed,
            log_level="off",
        )


def test_nnbegm_co_mutated_float_payload_dtype_is_rejected_before_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, solution, ref, policy = _finite_discrete_solution()
    malformed_policy = replace(
        policy,
        candidate_inner_action=policy.candidate_inner_action.astype(jnp.float16),
        candidate_outer_target=policy.candidate_outer_target.astype(jnp.float16),
        candidate_value=policy.candidate_value.astype(jnp.float16),
        outer_grid_values=policy.outer_grid_values.astype(jnp.float16),
    )
    malformed = replace(
        solution,
        replay_artifacts=ArtifactStore(
            frozendict(solution.replay_artifacts) | frozendict({ref: malformed_policy})
        ),
    )

    monkeypatch.setattr(
        model_module, "simulate_with_progress", _forward_loop_must_not_run
    )
    with pytest.raises(InvalidSimulationInputError, match="dtype"):
        model.simulate(
            params=_PARAMS,
            initial_conditions=dict(_INITIAL),
            solution=malformed,
            log_level="off",
        )


def test_layout_without_a_policy_read_names_no_leaf_axes_read_only() -> None:
    """A cell without a built-in policy read has a read-only, empty leaf-axis map."""
    layout = model_authority._policy_artifact_layout(
        policy_read=None, template_snapshot=None, period=0
    )
    assert type(layout.leaf_axis_names) is frozendict


class _SealedExecution:
    """Stands in for a generation's execution model: its seal check passes."""

    def _check_identity_runtime(self) -> None:
        return None


class _StandInGeneration(CanonicalModelGeneration):
    """What the generation cache reads of a generation: key, execution, roots."""

    def __init__(self, *, key: str) -> None:
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "execution", _SealedExecution())

    def live_roots(self) -> tuple[int, ...]:
        return (ord(self.key),)


@dataclass(frozen=True)
class _SlowFactory:
    """Builds one stand-in generation per call, slowly enough for threads to meet."""

    key: str
    entered: threading.Event
    release: threading.Event
    built: list[_StandInGeneration]

    def __call__(self) -> CanonicalModelGeneration:
        self.entered.set()
        self.release.wait(timeout=30)
        generation = _StandInGeneration(key=self.key)
        self.built.append(generation)
        return generation


def test_two_threads_publishing_one_generation_build_it_once() -> None:
    """The cache's lock covers the factory: a second publisher waits and reuses.

    A reader of the roots waits too, so it never sees the map half written.
    """
    cache = CanonicalGenerationCache(capacity=1)
    entered, release = threading.Event(), threading.Event()
    built: list[_StandInGeneration] = []
    factory = _SlowFactory(key="a", entered=entered, release=release, built=built)
    acquired: list[CanonicalModelGeneration] = []
    roots: list[tuple[PytreeValue, ...]] = []

    def publish() -> None:
        acquired.append(cache.acquire(key="a", factory=factory))

    def read_roots() -> None:
        roots.append(cache.roots())

    first = threading.Thread(target=publish)
    second = threading.Thread(target=publish)
    reader = threading.Thread(target=read_roots)
    first.start()
    assert entered.wait(timeout=30)
    second.start()
    reader.start()
    # Both are given time to get past the lock were it not held over the factory.
    second.join(timeout=0.5)
    reader.join(timeout=0.5)
    assert not built
    assert not roots
    release.set()
    first.join(timeout=30)
    second.join(timeout=30)
    reader.join(timeout=30)

    assert roots == [((ord("a"),),)]
    assert len(built) == 1
    assert len(acquired) == 2
    assert acquired[0] is acquired[1]
    assert dict(cache._live) == {"a": built[0]}
    assert cache.roots() == ((ord("a"),),)


def test_an_evicted_generation_leaves_the_cache_with_its_last_holder() -> None:
    """Custody of an evicted generation is weak: it lasts as long as a holder."""
    cache = CanonicalGenerationCache(capacity=1)
    release = threading.Event()
    release.set()

    def acquire(key: str) -> CanonicalModelGeneration:
        factory = _SlowFactory(
            key=key, entered=threading.Event(), release=release, built=[]
        )
        return cache.acquire(key=key, factory=factory)

    held = acquire("a")
    acquire("b")
    assert "a" not in cache._cached.entries
    assert set(cache.roots()) == {(ord("a"),), (ord("b"),)}
    assert acquire("a") is held

    acquire("b")
    del held
    gc.collect()

    assert cache.roots() == ((ord("b"),),)
    assert set(cache._live) == {"b"}


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_published_generation_live_roots_include_lazy_authority_templates() -> None:
    """Arrays of a custom solver's template join the published generation's roots."""
    model = _conformance_model(solver=ReferenceSolver())
    flat, generation, _ = model._prepare_call(
        params=_CONFORMANCE_PARAMS, array_writer=None
    )
    assert model._generation_cache._cached.entries[generation.key] is generation
    assert not generation._authority
    original = canonical_generation_roots(declarations=(generation.roots,))
    assert original
    before = canonical_generation_roots(declarations=model._generation_cache.roots())
    assert any(array is original[0] for array in before)
    original_footprint = measure_buffer_footprint(tree=original)
    before_footprint = measure_buffer_footprint(tree=before)
    assert (
        union_buffer_footprints(footprints=(before_footprint, original_footprint)).spans
        == before_footprint.spans
    )

    authority = generation.declared_authority(
        flat_params=flat, process_grid_resolver=None, materializer=None
    )[0]
    assert generation._authority.get(True) is authority
    authority_arrays = tuple(
        array
        for artifact in authority.artifacts.values()
        for array in retained_artifact_authority_buffers(authority=artifact)
    )
    assert authority_arrays
    authority_footprint = measure_buffer_footprint(tree=authority_arrays)
    # A new Python wrapper is insufficient: require genuinely new live storage.
    assert (
        union_buffer_footprints(
            footprints=(before_footprint, authority_footprint)
        ).spans
        != before_footprint.spans
    )
    expected = measure_buffer_footprint(tree=(original, authority_arrays))
    live = canonical_generation_roots(declarations=model._generation_cache.roots())
    assert any(array is original[0] for array in live)
    observed = measure_buffer_footprint(tree=live)
    assert (
        union_buffer_footprints(footprints=(observed, expected)).spans == observed.spans
    )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_canonical_group_mapping_leaf_schema_is_not_an_object_scalar() -> None:
    """Raw namespaces lead to actual nested MappingLeaf dtype/shape signatures."""

    def parameters(*, size: int, value: float) -> FlatParams:
        return frozendict(
            {
                "income": frozendict(
                    {
                        "law": MappingLeaf(
                            frozendict({"array": jnp.full((size,), value)})
                        )
                    }
                ),
                "edges": frozendict(
                    {"parent": frozendict({"law__scale": jnp.asarray(1.0)})}
                ),
            }
        )

    assert canonical_parameter_schema(
        flat_params=parameters(size=2, value=1.0)
    ) == canonical_parameter_schema(flat_params=parameters(size=2, value=9.0))
    assert canonical_parameter_schema(
        flat_params=parameters(size=2, value=1.0)
    ) != canonical_parameter_schema(flat_params=parameters(size=3, value=1.0))


def _entry_owner() -> SimulationEntryAllocations:
    return SimulationEntryAllocations(
        original_inputs=SimulationEntryInputs(arrays=()),
        solution=None,
        model_roots=(),
        devices=(jax.devices("cpu")[0],),
        budget_bytes=2**28,
    )


def test_declared_authority_miss_charges_its_build_and_a_hit_charges_nothing() -> None:
    """An owner is charged for the authority it built, never for a published one."""
    model = _conformance_model(solver=ReferenceSolver())
    flat, generation, _ = model._prepare_call(
        params=_CONFORMANCE_PARAMS, array_writer=None
    )
    owner = _entry_owner()
    before = owner.snapshot().spans

    built, owner = generation.declared_authority(
        flat_params=flat, process_grid_resolver=None, materializer=owner
    )
    after_miss = owner.snapshot().spans
    assert after_miss != before
    assert generation._authority.get(True) is built

    again, owner = generation.declared_authority(
        flat_params=flat, process_grid_resolver=None, materializer=owner
    )
    assert again is built
    assert owner.snapshot().spans == after_miss
