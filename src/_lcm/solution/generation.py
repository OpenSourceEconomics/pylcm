"""One immutable canonical program generation, retained by its real consumers."""

import dataclasses
import functools
import threading
import types
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated

import jax
from beartype.vale import Is

from _lcm.materialization import DatedGenerationMaterializer
from _lcm.params.edges import flat_namespaces
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.solution.fingerprint import (
    _param_shape_signature,
    _Reachable,
    _semantic_fingerprint,
)
from _lcm.typing import FlatParams, PytreeValue
from _lcm.utils.containers import in_message_order
from lcm._solver_api.authority import ArtifactAuthority
from lcm._solver_api.shared_cache import SharedCache
from lcm.grids import DiscreteGrid
lazy from _lcm.solution.model_authority import build_solution_authority
lazy from _lcm.solution.retained_buffers import retained_artifact_authority_buffers

if TYPE_CHECKING:
    from _lcm.solution.model_authority import SolutionAuthority
    from lcm.model import Model
else:
    lazy from _lcm.solution import model_authority
    lazy from lcm import model

    # Model and the authority builder import this record during initialization.
    type Model = Annotated[object, Is[lambda owner: isinstance(owner, model.Model)]]
    type SolutionAuthority = Annotated[
        object, Is[lambda owner: isinstance(owner, model_authority.SolutionAuthority)]
    ]


def canonical_parameter_schema(*, flat_params: FlatParams) -> str:
    """Walk real namespaces before applying the existing leaf-only signature."""
    return _semantic_fingerprint(
        (
            "pylcm-canonical-parameter-schema-v1",
            tuple(
                (
                    path,
                    tuple(
                        (name, type(value).__qualname__, _param_shape_signature(value))
                        for name, value in sorted(parameters.items())
                    ),
                )
                for path, parameters in sorted(flat_namespaces(flat_params))
            ),
        )
    )


def _binding_children(value: _Reachable) -> tuple[_Reachable, ...]:
    """Read only actual canonical record and Python callable binding containers."""
    if type(value) is ArtifactAuthority:
        value = retained_artifact_authority_buffers(authority=value)
    if isinstance(value, DiscreteGrid):
        value = value.materialized_array_roots
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return tuple(getattr(value, item.name) for item in dataclasses.fields(value))
    if isinstance(value, Mapping):
        return tuple(value.values())  # noqa: MOR002 - buffer roots for memory accounting
    if isinstance(value, tuple | list):
        return tuple(value)
    if isinstance(value, functools.partial):
        return (value.func, value.args, value.keywords)
    if isinstance(value, types.FunctionType):
        children: list[_Reachable] = [value.__defaults__, value.__kwdefaults__]
        for cell in value.__closure__ or ():
            try:
                children.append(cell.cell_contents)
            except ValueError:
                continue
        return tuple(children)
    return ()


def canonical_generation_roots(
    *, declarations: tuple[_Reachable, ...]
) -> tuple[jax.Array, ...]:
    """Expose actual buffers in canonical fields and Python binding containers.

    Executable workspace remains separately admitted by the compiler path.
    No Model/cache/lock is an input. Identity visitation terminates shared
    callable/date/program references without copying a buffer.
    """
    seen: set[int] = set()
    arrays: list[jax.Array] = []
    pending: list[_Reachable] = [declarations]
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, jax.Array):
            arrays.append(value)
        else:
            pending.extend(_binding_children(value))
    return tuple(arrays)


# The pickled state keeps the derived authority in a list of at most one entry.
type _GenerationState = tuple[  # noqa: IMM001 - pickle: the persisted generation state keeps its list form
    str, str, Model, tuple[PytreeValue, ...], list[SolutionAuthority]
]


@dataclass(frozen=True, kw_only=True, eq=False, weakref_slot=True, slots=True)
class CanonicalModelGeneration:
    """The same genuine execution Model owns programs, seal and authority."""

    key: str
    declaration_fingerprint: str
    execution: Model
    roots: tuple[PytreeValue, ...]
    _authority: SharedCache[bool, SolutionAuthority] = field(
        default_factory=SharedCache, repr=False
    )
    """The derived authority under the key `True`, built once, single-flight."""

    def __getstate__(self) -> _GenerationState:
        """Pickle every field; the derived authority as a list of at most one."""
        authority = self._authority.get(True)
        return (
            self.key,
            self.declaration_fingerprint,
            self.execution,
            self.roots,
            [] if authority is None else [authority],
        )

    def __setstate__(self, state: _GenerationState) -> None:
        """Restore the fields and the derived authority, if one was pickled."""
        key, declaration_fingerprint, execution, roots, authority = state
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "declaration_fingerprint", declaration_fingerprint)
        object.__setattr__(self, "execution", execution)
        object.__setattr__(self, "roots", roots)
        object.__setattr__(self, "_authority", SharedCache())
        for derived in authority:
            self._authority.get_or_build(
                key=True, build=functools.partial(_derived, authority=derived)
            )

    def live_roots(self) -> tuple[PytreeValue, ...]:
        """Borrow original roots and already-published authority template storage."""
        # A derived authority is published once. The snapshot is read without
        # the lock: its producer may observe live roots while holding it.
        authority = self._authority.get(True)
        authorities = () if authority is None else (authority,)
        return (
            *self.roots,
            *(
                retained_artifact_authority_buffers(authority=artifact)
                for authority in authorities
                for ref in in_message_order(authority.artifacts)
                for artifact in (authority.artifacts[ref],)
            ),
        )

    def declared_authority[M: DatedGenerationMaterializer | None](
        self,
        *,
        flat_params: FlatParams,
        process_grid_resolver: ProcessGridResolver | None,
        materializer: M,
    ) -> tuple[SolutionAuthority, M]:
        """Derive authority at its original validation frontier.

        Without a materializer the build is single-flight inside the cache. With
        one, a published authority is returned and the materializer admits
        nothing; a missing authority is built outside the cache, where the
        materializer admits its templates and comes back holding them, and is
        then published. Two calls that both miss may both build; the first
        publication is the authority of both.
        """
        build = functools.partial(
            build_solution_authority,
            regimes=self.execution._regimes,  # noqa: SLF001 - canonical generation owns this private lifecycle handoff
            flat_params=flat_params,
            ages=self.execution._time,  # noqa: SLF001 - canonical generation owns this private lifecycle handoff
            process_grid_resolver=process_grid_resolver,
        )
        if materializer is None:
            return (
                self._authority.get_or_build(
                    key=True, build=functools.partial(_built_without_owner, build=build)
                ),
                materializer,
            )
        published = self._authority.get(True)
        if published is not None:
            return published, materializer
        built, materializer = build(materializer=materializer)
        return (
            self._authority.get_or_build_outside_lock(
                key=True, build=functools.partial(_derived, authority=built)
            ),
            materializer,
        )


def _derived(*, authority: SolutionAuthority) -> SolutionAuthority:
    return authority


def _built_without_owner(
    *, build: Callable[..., tuple[SolutionAuthority, None]]
) -> SolutionAuthority:
    return build(materializer=None)[0]


@dataclass(kw_only=True)  # noqa: IMM004 - cache of model generations
class CanonicalGenerationCache:
    """Single-flight publication plus weak custody of evicted retained roots.

    The lock covers the factory, not just insertion. A result retaining its
    producing generation keeps it in live even after LRU eviction.
    """

    capacity: int
    _cached: SharedCache[str, CanonicalModelGeneration] = field(init=False)
    """The retained generations, the most recently used `capacity` of them."""
    _live: weakref.WeakValueDictionary[str, CanonicalModelGeneration] = field(  # noqa: IMM001 - weak: custody of evicted generations exactly while a result still holds them
        default_factory=weakref.WeakValueDictionary,
        init=False,
    )
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False)

    def __post_init__(self) -> None:
        self._cached = SharedCache(max_entries=self.capacity)

    def acquire(
        self, *, key: str, factory: Callable[[], CanonicalModelGeneration]
    ) -> CanonicalModelGeneration:
        """Publish only a completely constructed generation; failures stay absent."""
        with self._lock:
            generation = self._cached.get_or_build(
                key=key,
                build=functools.partial(self._live_or_built, key=key, factory=factory),
            )
            # The source seal is checked after acquisition, including cache hits.
            generation.execution._check_identity_runtime()  # noqa: SLF001 - canonical generation owns this private lifecycle handoff
            return generation

    def _live_or_built(
        self, *, key: str, factory: Callable[[], CanonicalModelGeneration]
    ) -> CanonicalModelGeneration:
        """Return the generation a result still holds, else build and watch one."""
        generation = self._live.get(key)
        if generation is None:
            generation = factory()
            if generation.key != key:
                raise RuntimeError("Canonical generation factory changed its key.")
            self._live[key] = generation  # noqa: IMM007 - weak: custody of evicted generations exactly while a result still holds them
        return generation

    def roots(self) -> tuple[PytreeValue, ...]:
        """Return actual owners, leaving alias deduplication to buffer accounting."""
        with self._lock:
            generations = tuple(self._live.values())  # noqa: MOR002 - buffer roots for memory accounting
        return tuple(generation.live_roots() for generation in generations)
