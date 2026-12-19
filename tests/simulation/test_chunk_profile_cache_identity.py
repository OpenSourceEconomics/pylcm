"""Identity, admission and lifetime contract for the runtime-owned profile cache.

A bounded, versioned, abstract-only profile cache shared across a model's
`_simulate_runtime_regimes` runtimes. A hit reuses the immutable multi-stage
`SimulationChunkProfile`; it never skips the caller's admission formula and
never retains caller arrays, results or closures over the current call.
"""

import gc
import inspect
import threading
import weakref
from collections.abc import Callable, Hashable, Iterator
from functools import partial
from types import CodeType
from typing import Never, Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

import _lcm.simulation.chunk_admission as admission
import _lcm.simulation.chunk_profile_cache as chunk_profile_cache_module
import _lcm.simulation.chunk_profile_inventory as chunk_profile_inventory_module
from _lcm.simulation.chunk_admission import (
    _simulation_chunk_profile_key,
)
from _lcm.simulation.chunk_inputs import SimulationCallInputs
from _lcm.simulation.chunk_planning import SimulationChunkProfile
from _lcm.simulation.chunk_profile_cache import (
    PROFILE_CACHE_MAX_ENTRIES,
    ChunkProfileCacheRegistry,
    ProfileCacheToken,
    profile_cache_registry,
)
from _lcm.simulation.runtime import SimulationRuntime
from _lcm.typing import PytreeValue, ShapeDtypePytree
from lcm import (
    AgeGrid,
    LinSpacedGrid,
    Model,
    Regime,
    categorical,
)
from lcm.execution import ExecutionConfig
from lcm.result import SimulationResult
from lcm.typing import ContinuousAction, ContinuousState, FloatND, ScalarInt
from tests.simulation._callback_types import ChunkProfileInputs, ChunkProfileKeyInputs


class _CacheWitness:
    """An opaque cached payload used to compare identity and lifetime."""


@categorical(ordered=False)
class _RegimeId:
    alive: ScalarInt
    done: ScalarInt


def _utility(*, wealth: ContinuousState, saving: ContinuousAction) -> FloatND:
    return wealth + saving


def _terminal_utility(wealth: ContinuousState) -> FloatND:
    return wealth


def _next_wealth(*, wealth: ContinuousState, saving: ContinuousAction) -> FloatND:
    return wealth + saving


def _budgeted_model(*, device_memory_bytes: int = 2**32) -> Model:
    return Model(
        regimes={
            "done": Regime(functions={"utility": _terminal_utility}),
            "alive": Regime(
                functions={"utility": _utility},
                actions={"saving": LinSpacedGrid(start=1, stop=2, n_points=2)},
            ),
        },
        states={"wealth": LinSpacedGrid(start=1, stop=5, n_points=5)},
        state_transitions={"wealth": _next_wealth},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_RegimeId,
        execution_config=ExecutionConfig(device_memory_bytes=device_memory_bytes),
        initial_nodes={0: "alive"},
        edges={"alive": {"done": 0}},
    )


def _initial(*, n: int, dtype: DTypeLike = jnp.float32) -> dict[str, jax.Array]:
    return {
        "wealth": jnp.linspace(1.0, 2.0, n, dtype=dtype),
        "age": jnp.zeros(n),
        "regime_id": jnp.full(n, _RegimeId.alive, dtype=jnp.int32),
    }


@pytest.fixture(autouse=True)
def _clear_registry() -> Iterator[None]:
    """Give every test a clean, isolated aggregate cache."""
    profile_cache_registry().clear()
    yield
    profile_cache_registry().clear()


def _count_builds(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count real calls to `profile_simulation_chunk`, i.e. cache misses."""
    calls = [0]
    original = admission.profile_simulation_chunk

    def counted(**kwargs: Unpack[ChunkProfileInputs]) -> SimulationChunkProfile:
        calls[0] += 1
        return original(**kwargs)

    monkeypatch.setattr(admission, "profile_simulation_chunk", counted)
    return calls


def _simulate(*, model: Model, initial: dict[str, jax.Array]) -> SimulationResult:
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    solution = model.solve(params=params, log_level="off")
    return model.simulate(
        params=params, initial_conditions=initial, solution=solution, log_level="off"
    )


def test_repeated_call_same_metadata_reuses_profile_and_reruns_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same shapes/dtypes but fresh numerical values: profile hits, admission reruns."""
    model = _budgeted_model()
    calls = _count_builds(monkeypatch)
    admission_calls: list[int] = []
    original_required = admission._required_bytes

    def counted_admission(
        *,
        profile: SimulationChunkProfile,
        resident: frozendict[jax.Device, int],
        devices: tuple[jax.Device, ...],
    ) -> frozendict[jax.Device, int]:
        admission_calls.append(1)
        return original_required(profile=profile, resident=resident, devices=devices)

    monkeypatch.setattr(admission, "_required_bytes", counted_admission)

    _simulate(model=model, initial=_initial(n=3))
    first_builds = calls[0]
    first_admissions = len(admission_calls)
    assert first_builds > 0
    assert first_admissions > 0

    # Different numerical values, identical shapes/dtypes/widths: must hit.
    _simulate(
        model=model, initial=_initial(n=3) | {"wealth": jnp.asarray([9.0, 9.0, 9.0])}
    )
    assert calls[0] == first_builds, (
        "same-shaped fresh values must hit the profile cache"
    )
    assert len(admission_calls) > first_admissions, (
        "a profile-cache hit must never skip admission"
    )


def test_population_shape_change_misses(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _budgeted_model()
    calls = _count_builds(monkeypatch)
    _simulate(model=model, initial=_initial(n=3))
    after_first = calls[0]
    _simulate(model=model, initial=_initial(n=4))
    assert calls[0] > after_first, "a different original/padded population must miss"


def _budgeted_runtime(*, model: Model) -> SimulationRuntime:
    """Return the one budgeted runtime this model builds for a three-agent batch."""
    regimes = model._runtime_regimes_for_shape(compile_batch_size=3)
    runtime = next(iter(regimes.values())).simulation.programs.executor
    assert isinstance(runtime, SimulationRuntime)
    return runtime


def _key_for_initial_conditions(
    *,
    model: Model,
    initial: dict[str, jax.Array],
    runtime_checks: bool = True,
    prng_impl: str | None = None,
    taste_prng_impl: str = "threefry2x32",
) -> tuple[Hashable, ...]:
    regimes = model._runtime_regimes_for_shape(compile_batch_size=3)
    runtime = _budgeted_runtime(model=model)
    assert model.ages is not None
    return _simulation_chunk_profile_key(
        runtime=runtime,
        regimes=regimes,
        call_inputs=SimulationCallInputs(
            devices=runtime.agent_devices,
            flat_params=frozendict({}),
            base_state_action_spaces=frozendict({}),
        ),
        values=frozendict({}),
        policies=None,
        ages=model.ages,
        initial_conditions=frozendict(initial),
        regime_names_to_ids=model.regime_names_to_ids,
        n_agents=3,
        population=3,
        original_population=3,
        widths=frozendict({"agent": 3}),
        independent_taste=False,
        log_level="off",
        runtime_checks=runtime_checks,
        prng_impl=prng_impl,
        taste_prng_impl=taste_prng_impl,
    )


def test_dtype_change_misses() -> None:
    """A dtype change on a dynamic leaf (x64 is disabled) must change the key."""
    model = _budgeted_model()
    base = _initial(n=3)
    key_a = _key_for_initial_conditions(
        model=model, initial=base | {"age": jnp.zeros(3, dtype=jnp.float32)}
    )
    key_b = _key_for_initial_conditions(
        model=model, initial=base | {"age": jnp.zeros(3, dtype=jnp.int32)}
    )
    assert key_a != key_b, "a dtype change must produce a different profile key"


def test_weak_type_change_misses() -> None:
    """A weak-type change on a dynamic leaf must change the key."""
    model = _budgeted_model()
    base = _initial(n=3)
    strong = jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float32)
    original_x64 = jax.config.x64_enabled
    with jax.enable_x64(new_val=False):
        weak = jax.lax.full(shape=(3,), fill_value=1.0)
    assert jax.config.x64_enabled == original_x64
    assert isinstance(strong, jax.Array)
    assert isinstance(weak, jax.Array)
    assert type(strong) is type(weak)
    assert strong.shape == weak.shape == (3,)
    assert strong.dtype == weak.dtype == jnp.float32
    np.testing.assert_array_equal(strong, [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(weak, strong)
    assert not strong.weak_type
    assert weak.weak_type
    key_a = _key_for_initial_conditions(model=model, initial=base | {"wealth": strong})
    key_b = _key_for_initial_conditions(model=model, initial=base | {"wealth": weak})
    assert key_a != key_b, "a weak-type change must produce a different profile key"


def test_log_level_change_misses(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _budgeted_model()
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    solution = model.solve(params=params, log_level="off")
    calls = _count_builds(monkeypatch)
    model.simulate(
        params=params,
        initial_conditions=_initial(n=3),
        solution=solution,
        log_level="off",
    )
    after_first = calls[0]
    model.simulate(
        params=params,
        initial_conditions=_initial(n=3),
        solution=solution,
        log_level="warning",
    )
    assert calls[0] > after_first, "a changed diagnostic log level must miss"


def test_runtime_checks_change_profile_key() -> None:
    """Checked and unchecked runs reserve different diagnostic operations."""
    model = _budgeted_model()
    initial = _initial(n=3)
    checked = _key_for_initial_conditions(
        model=model, initial=initial, runtime_checks=True
    )
    unchecked = _key_for_initial_conditions(
        model=model, initial=initial, runtime_checks=False
    )
    assert checked != unchecked


def test_runtime_checks_change_misses_and_repeat_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing checks rebuilds profiles; repeating that policy reuses them."""
    model = _budgeted_model()
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    solution = model.solve(params=params, log_level="off")
    calls = _count_builds(monkeypatch)
    initial = _initial(n=3)
    model.simulate(
        params=params,
        initial_conditions=initial,
        solution=solution,
        log_level="off",
        runtime_checks=True,
    )
    checked_builds = calls[0]
    for iteration in range(2):
        model.simulate(
            params=params,
            initial_conditions=initial,
            solution=solution,
            log_level="off",
            runtime_checks=False,
        )
        if iteration == 0:
            unchecked_builds = calls[0]
            assert unchecked_builds > checked_builds
        else:
            assert calls[0] == unchecked_builds


def test_key_is_stable_and_versioned() -> None:
    """The canonical key is a plain hashable tuple carrying an explicit version."""
    model = _budgeted_model()
    regimes = model._runtime_regimes_for_shape(compile_batch_size=3)
    assert model.ages is not None
    key_kwargs: ChunkProfileKeyInputs = {
        "runtime": _budgeted_runtime(model=model),
        "regimes": regimes,
        "call_inputs": SimulationCallInputs(
            devices=(jax.devices()[0],),
            flat_params=frozendict({}),
            base_state_action_spaces=frozendict({}),
        ),
        "values": frozendict({}),
        "policies": None,
        "ages": model.ages,
        "initial_conditions": frozendict(_initial(n=3)),
        "regime_names_to_ids": model.regime_names_to_ids,
        "n_agents": 3,
        "population": 3,
        "original_population": 3,
        "widths": frozendict({"agent": 3}),
        "independent_taste": False,
        "log_level": "off",
        "runtime_checks": True,
    }

    first = _simulation_chunk_profile_key(**key_kwargs)
    second = _simulation_chunk_profile_key(**key_kwargs)
    assert first == second
    assert hash(first) == hash(second)
    assert first[0] == ("chunk-profile-key", 7)


@pytest.mark.parametrize("role", ["seed", "taste_shock_seed"])
def test_actual_key_implementation_changes_profile_identity(role: str) -> None:
    """Supplied implementation separates profiles under a fixed ambient default."""
    model = _budgeted_model()
    initial = _initial(n=3)
    with jax.default_prng_impl("threefry2x32"):
        keys = []
        for impl in ("threefry2x32", "rbg", "threefry2x32"):
            root = jax.random.key(11, impl=impl)
            actual_impl = str(jax.random.key_impl(root))
            keys.append(
                _key_for_initial_conditions(
                    model=model,
                    initial=initial,
                    prng_impl=actual_impl if role == "seed" else "threefry2x32",
                    taste_prng_impl=actual_impl
                    if role == "taste_shock_seed"
                    else "threefry2x32",
                )
            )
    assert keys[0] != keys[1]
    assert keys[0] == keys[2]


def test_actual_key_implementation_misses_then_repeat_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public typed taste roots rebuild for a changed implementation, then reuse."""
    model = _budgeted_model()
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    solution = model.solve(params=params, log_level="off")
    initial = _initial(n=3)
    calls = _count_builds(monkeypatch)
    builds = []
    with jax.default_prng_impl("threefry2x32"):
        for impl in ("threefry2x32", "rbg", "threefry2x32", "rbg"):
            root = jax.random.key(11, impl=impl)
            model.simulate(
                params=params,
                initial_conditions=initial,
                solution=solution,
                seed=11,
                taste_shock_seed=root,
                log_level="off",
            )
            builds.append(calls[0])
    assert builds[0] > 0
    assert builds[1] > builds[0]
    assert builds[2] == builds[1]
    assert builds[3] == builds[1]


_RUNTIME_MARKER = ProfileCacheToken()


def test_a_request_for_another_profile_does_not_wait_for_a_running_build() -> None:
    """A second key is built and returned while the first key's build is blocked."""
    registry = ChunkProfileCacheRegistry()
    started = threading.Event()
    release = threading.Event()
    results: dict[str, _CacheWitness] = {}

    def blocked_build() -> _CacheWitness:
        started.set()
        release.wait(timeout=30)
        return _CacheWitness()

    def request(*, key: str, build: Callable[[], _CacheWitness]) -> None:
        results[key] = registry.get_or_build(
            runtime_token=_RUNTIME_MARKER, key=key, build=build
        )

    first = threading.Thread(target=partial(request, key="first", build=blocked_build))
    first.start()
    assert started.wait(timeout=5)
    second = threading.Thread(
        target=partial(request, key="second", build=_CacheWitness)
    )
    second.start()
    second.join(timeout=5)
    finished_while_first_was_blocked = not second.is_alive()
    release.set()
    first.join(timeout=5)
    second.join(timeout=5)

    assert finished_while_first_was_blocked
    assert set(results) == {"first", "second"}
    assert len(registry) == 2


def test_concurrent_requests_for_one_profile_end_with_one_kept_entry() -> None:
    """Both threads may build; the first published profile is the one both get."""
    registry = ChunkProfileCacheRegistry()
    started = threading.Event()
    release = threading.Event()
    results: list[_CacheWitness] = []

    def blocked_build() -> _CacheWitness:
        started.set()
        release.wait(timeout=30)
        return _CacheWitness()

    def request(*, build: Callable[[], _CacheWitness]) -> None:
        results.append(
            registry.get_or_build(runtime_token=_RUNTIME_MARKER, key="k", build=build)
        )

    first = threading.Thread(target=partial(request, build=blocked_build))
    first.start()
    assert started.wait(timeout=5)
    second = threading.Thread(target=partial(request, build=_CacheWitness))
    second.start()
    second.join(timeout=5)
    release.set()
    first.join(timeout=5)

    assert len(results) == 2
    assert results[0] is results[1]
    assert len(registry) == 1
    assert (
        registry.get_or_build(
            runtime_token=_RUNTIME_MARKER, key="k", build=_CacheWitness
        )
        is results[0]
    )


def test_failed_build_publishes_nothing() -> None:
    registry = ChunkProfileCacheRegistry()

    class _BoomError(RuntimeError):
        pass

    def failing_build() -> Never:
        raise _BoomError("build failed")

    with pytest.raises(_BoomError):
        registry.get_or_build(
            runtime_token=_RUNTIME_MARKER, key="k", build=failing_build
        )
    assert len(registry) == 0

    def succeeding_build() -> _CacheWitness:
        return _CacheWitness()

    result = registry.get_or_build(
        runtime_token=_RUNTIME_MARKER, key="k", build=succeeding_build
    )
    assert result is not None
    assert len(registry) == 1


def test_restore_resets_the_profile_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """The existing runtime reset boundary builds a fresh runtime and token.

    `Model.__setstate__` (the documented restore/unpickle/rebind boundary,
    `lcm/model.py`) always rebuilds `_simulate_runtime_regimes` from scratch,
    so it always constructs a fresh `SimulationRuntime` with a fresh
    `profile_cache_token`, regardless of whether the surrounding state
    round-trips through `pickle` byte-for-byte. Exercise the restore
    boundary directly to isolate cache invalidation from serialization.
    """
    model = _budgeted_model()
    calls = _count_builds(monkeypatch)
    _simulate(model=model, initial=_initial(n=3))
    after_first = calls[0]

    state = model.__getstate__()
    model.__setstate__(state)
    _simulate(model=model, initial=_initial(n=3))
    assert calls[0] > after_first, (
        "the runtime reset boundary must not reuse the prior runtime's profiles"
    )


def test_no_caller_arrays_or_results_are_retained() -> None:
    """The cache never keeps a live caller array, result, or dispatch closure alive."""
    model = _budgeted_model()
    initial = _initial(n=3)
    wealth_ref = weakref.ref(initial["wealth"])
    result = _simulate(model=model, initial=initial)
    result_ref = weakref.ref(result)
    del initial, result
    gc.collect()
    assert wealth_ref() is None, "the profile cache retained a caller input array"
    assert result_ref() is None, "the profile cache retained a simulation result"


def test_bounded_aggregate_entries_across_heterogeneous_runtimes() -> None:
    """The aggregate LRU is bounded across many distinct runtimes, not per-runtime."""
    registry = ChunkProfileCacheRegistry()
    tokens = [ProfileCacheToken() for _ in range(PROFILE_CACHE_MAX_ENTRIES + 20)]
    for shape, token in enumerate(tokens):
        registry.get_or_build(runtime_token=token, key=f"key-{shape}", build=object)
    assert len(registry) <= PROFILE_CACHE_MAX_ENTRIES


def test_warm_repeat_call_does_not_add_new_trace_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A profile-cache hit must not reissue the abstract host-operation traces.

    `abstract_tree` is only ever invoked from `ChunkProfileInventory.operation`,
    i.e. from inside `profile_simulation_chunk` (see
    `chunk_profile_inventory.py`). When the profile cache hits, that whole walk
    — and therefore every JAX trace request issued while building it — is
    skipped, so the count of `abstract_tree` calls on a warm same-shape call is
    zero, not merely no larger than on the cold call.
    """
    model = _budgeted_model()
    inventory_module = chunk_profile_inventory_module
    abstract_tree_calls = [0]
    original_abstract_tree = inventory_module.abstract_tree

    def counted(
        *, tree: PytreeValue | ShapeDtypePytree, sharding: jax.sharding.Sharding
    ) -> ShapeDtypePytree:
        abstract_tree_calls[0] += 1
        return original_abstract_tree(tree=tree, sharding=sharding)

    monkeypatch.setattr(inventory_module, "abstract_tree", counted)
    monkeypatch.setattr(
        "_lcm.simulation.chunk_profiles.abstract_tree", counted, raising=False
    )

    _simulate(model=model, initial=_initial(n=3))
    first_count = abstract_tree_calls[0]
    assert first_count > 0, "the cold call must build the profile via abstract_tree"

    abstract_tree_calls[0] = 0
    _simulate(
        model=model, initial=_initial(n=3) | {"wealth": jnp.asarray([9.0, 9.0, 9.0])}
    )
    assert abstract_tree_calls[0] == 0, (
        "a warm same-shape call must not retrace abstract host operations"
    )


def test_profile_widths_defines_no_nested_callable() -> None:
    """The per-call profiling path must not define a callable on every call.

    The package's beartype claw decorates a nested `def` anew on each call of
    its enclosing function, and such a callable would close over the profiler
    and so keep this call's arrays and compiled executables reachable from the
    retained wrapper. The builder handed to the cache is therefore a
    `functools.partial` over a module-level function, which carries no code
    object of its own.
    """
    body = inspect.unwrap(admission._ChunkProfiler.profile_widths)
    nested = [
        constant.co_name
        for constant in body.__code__.co_consts
        if isinstance(constant, CodeType)
    ]
    assert nested == [], "profile_widths must not define a nested callable"


def test_registry_does_not_retain_the_builder_or_its_bound_arguments() -> None:
    """Nothing reachable from the builder outlives the call that supplied it."""
    registry = ChunkProfileCacheRegistry()
    token = ProfileCacheToken()

    class _BoundArgument:
        """Stand in for a caller array or compiled executable bound to a builder."""

    argument = _BoundArgument()
    argument_ref = weakref.ref(argument)
    builder = partial(_returns_sentinel, argument=argument)
    registry.get_or_build(runtime_token=token, key="k", build=builder)

    del argument, builder
    gc.collect()
    assert argument_ref() is None, "the registry retained the builder's arguments"


def _returns_sentinel[Argument](*, argument: Argument) -> _CacheWitness:
    """Build a profile stand-in that does not reference the bound argument."""
    assert argument is not None
    return _CacheWitness()


def test_dropped_runtime_releases_its_cached_profiles() -> None:
    """A runtime's profiles are released with it, not held until LRU eviction."""
    registry = ChunkProfileCacheRegistry()
    token = ProfileCacheToken()
    registry.get_or_build(runtime_token=token, key="k", build=object)
    assert len(registry) == 1

    del token
    gc.collect()
    assert len(registry) == 0, "a dropped runtime's profiles were not released"


def test_dropped_runtime_release_frees_its_cached_profile_object() -> None:
    """The released entry drops its reference to the cached profile itself."""
    registry = ChunkProfileCacheRegistry()
    token = ProfileCacheToken()
    profile = registry.get_or_build(runtime_token=token, key="k", build=_Profile)
    profile_ref = weakref.ref(profile)

    del token, profile
    gc.collect()
    len(registry)
    gc.collect()
    assert profile_ref() is None, "a released entry still held its cached profile"


class _Profile:
    """Weak-referenceable stand-in for a cached profile holding executables."""


class _SameAddressToken(ProfileCacheToken):
    """A token whose hash is shared by every instance, as a reused address would be."""

    __slots__ = ()

    def __hash__(self) -> int:
        return 7

    def __eq__(self, other: object) -> bool:
        return self is other


def _same_address[Value](value: Value) -> int:
    """Give every object one identity number, as a reused address would."""
    del value
    return 7


# keyword-only-exempt: library-callback=weakref.finalize
def _release_not_yet_processed[Watched](
    watched: Watched, release: Callable[..., None], *args: int
) -> None:
    """Register no release, as if another thread had taken it and not acted yet."""
    del watched, release, args


def test_a_retired_token_never_serves_a_new_token_at_its_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead runtime's profile is never returned to a runtime that reuses its address.

    Address reuse is injected: every token hashes alike and the module's `id`
    returns one number. The release of the dead token is held back, which is
    the window in which a second thread has drained it but not yet discarded.
    """
    monkeypatch.setattr(chunk_profile_cache_module, "id", _same_address, raising=False)
    monkeypatch.setattr(weakref, "finalize", _release_not_yet_processed)
    registry = ChunkProfileCacheRegistry()
    retired = _SameAddressToken()
    stale = registry.get_or_build(runtime_token=retired, key="k", build=_CacheWitness)
    del retired
    gc.collect()

    fresh = registry.get_or_build(
        runtime_token=_SameAddressToken(), key="k", build=_CacheWitness
    )
    assert fresh is not stale, "a retired runtime's profile served a new runtime"


def test_one_token_holds_at_most_one_release_watch_across_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Building many profiles for one runtime never stacks a finalizer per build."""
    watches = [0]
    original_finalize = weakref.finalize

    # keyword-only-exempt: library-callback=weakref.finalize
    def counted_finalize[Watched](
        watched: Watched, release: Callable[..., None], *args: int
    ) -> weakref.finalize:
        watches[0] += 1
        return original_finalize(watched, release, *args)

    monkeypatch.setattr(weakref, "finalize", counted_finalize)
    registry = ChunkProfileCacheRegistry()
    token = ProfileCacheToken()
    for shape in range(PROFILE_CACHE_MAX_ENTRIES + 1):
        registry.get_or_build(runtime_token=token, key=shape, build=_CacheWitness)
    assert watches[0] <= 1, f"{watches[0]} release watches for one runtime"
