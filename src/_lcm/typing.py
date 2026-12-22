"""Engine-internal type aliases and protocols.

Compound mapping aliases, canonical post-processing forms, and the structural
`Protocol` classes used for type checking and beartype runtime checks. The
string-label aliases and the other user-facing aliases live in `lcm.typing`;
they are re-exported here so engine-internal code can import everything from
`_lcm.typing`.
"""

from collections.abc import Hashable, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Annotated,
    Literal,
    Protocol,
    TypeVar,
    overload,
    runtime_checkable,
)

import jax
import numpy as np
import numpy.typing as npt
from beartype.vale import Is, IsInstance
from jax import Array
from jaxtyping import Int, Key

from _lcm.params.mapping_leaf import MappingLeaf
from _lcm.params.sequence_leaf import SequenceLeaf

# String-label and array aliases are defined in `lcm.typing`. The `noqa`-marked
# labels are re-exported here — not referenced in this module's body — so
# `from _lcm.typing import ActionName` etc. keeps working engine-wide.
from lcm.typing import (
    ActionName,  # noqa: F401
    Age,
    BoolND,
    ContinuousState,
    DataclassInstance,
    DiscreteGridValue,  # noqa: F401
    DiscreteState,
    Float1D,
    FloatND,
    FunctionName,
    Int1D,
    IntND,
    JSONScalar,
    Period,
    ProcessName,  # noqa: F401
    ReferenceName,
    RegimeName,
    ScalarInt,
    StateName,
    StateOrActionName,  # noqa: F401
    TransitionFunctionName,
    ValueND,
)
lazy from _lcm.egm.carry import EGMCarry
lazy from _lcm.egm.nested_floor import PreparedNestedFloor
lazy from _lcm.egm.nested_published_policy import NestedEGMSimPolicy
lazy from _lcm.egm.published_policy import (
    EGMSimPolicy,
    NBEGMGridPolicy,
    NNBEGMSimPolicy,
)
lazy from _lcm.execution.output_layout import StateAxesLeading
lazy from _lcm.solution.host_values import _ViewPeriods
lazy from lcm._solver_api.authority import _ArtifactLeafToken
lazy from lcm._solver_api.stores import ValueStore
lazy from lcm.solver_api import ArtifactKey

# A time coordinate as a Python number: an integer period on a period axis, a float
# age on an age axis. The kind says which axis a specialization was built for.
type AgeValue = int | float

type QueryLandingCheck = tuple[RegimeName, int, RegimeName, StateName]
# Actual source/date/target/state of a nested reached landing.
type LandingCheck = tuple[RegimeName, StateName] | QueryLandingCheck
# Local checks inherit their kernel date; nested queries retain their own.

# A `__`-joined path through the params or function namespace, such as
# `"utility__risk_aversion"`. Flat params are keyed by these names, while a
# `ParameterName` names one parameter on its own.
type QualifiedName = str

# A `frozendict` whose entries beartype checks, for the places where a mapping
# someone else built enters the engine (what a solver hands over). beartype checks
# a `frozendict[K, V]` hint for the container type only, never a key or a value
# (beartype/beartype#783); it checks one sampled entry of a `Mapping[K, V]`, and
# `IsInstance[frozendict]` keeps the container a `frozendict`. ty reads the plain
# `frozendict[K, V]`, so the value keeps hashing and `|`. Replace every use by
# plain `frozendict[K, V]` once the locked beartype checks entries;
# `test_plain_frozendict_hint_still_skips_its_entries` fails then.
if TYPE_CHECKING:
    type CheckedFrozenDict[K, V] = frozendict[K, V]
else:
    # A `TypeVar` alias, not a `type` statement: beartype checks nothing below a
    # `type` alias subscripted with another subscripted `type` alias, so
    # `CheckedFrozenDict[str, CheckedFrozenDict[str, int]]` would lose its inner
    # level. Subscripting this one substitutes at once.
    _K = TypeVar("_K")
    _V = TypeVar("_V")
    CheckedFrozenDict = Annotated[Mapping[_K, _V], IsInstance[frozendict]]  # noqa: PAN003, IMM001 - the one alias beartype can only check in this form, as explained above

type RegimeNamesToIds = frozendict[RegimeName, ScalarInt]
type RegimeIdsToNames = frozendict[int, RegimeName]

if TYPE_CHECKING:
    from lcm._solver_api.result import SolutionResult

    type SolutionResultBoundary = SolutionResult
else:
    # Let each function report an invalid solution in its own terms.
    # For example, simulate raises InvalidSimulationInputError. An automatic
    # type check here would raise a generic error before simulate can do so.
    type SolutionResultBoundary = object  # noqa: PAN001 - runtime fallback, explained in the comment above


type EconFunctionsMapping = frozendict[FunctionName, EconFunction]
type ConstraintFunctionsMapping = frozendict[FunctionName, ConstraintFunction]

type TransitionFunctionsMapping = frozendict[
    RegimeName, frozendict[TransitionFunctionName, TransitionFunction]
]

type RegimeStates = frozendict[StateName, Float1D | Int1D]
type StatesPerRegime = frozendict[RegimeName, RegimeStates]

# Post-canonicalization form — emitted by `canonicalize_initial_conditions`
# and consumed by `validate_initial_conditions`, `simulate`, and persistence.
# Model.simulate accepts a dictionary. The engine receives a frozen snapshot
# with one array of length `n_agents` per state.
type InitialConditions = frozendict[
    StateName | Literal["regime_id", "own_member"], Float1D | Int1D
]

# JAX PRNG keys (`jax.random`) carry the dedicated `key<fry>` dtype, which
# jaxtyping matches via `Key` — distinct from `FloatND`/`IntND`. Covers both a
# single 0-d key and a batched 1-d array of keys.
type PRNGKeyND = Key[Array, "..."]


# Post-canonicalization leaf type — output of
# `cast_params_to_canonical_dtypes`. Only canonical-dtype JAX arrays and
# canonical-narrow `MappingLeaf` / `SequenceLeaf` instances survive.
type ParamsLeaf = FloatND | IntND | BoolND | MappingLeaf | SequenceLeaf

# A state's values as the caller supplied them, before the canonical cast: a float
# array, or an integer array of any width (int64 with x64 enabled). A type alias
# keeps the shape string: ruff's UP037 unquotes a jaxtyping shape written inline
# in a signature, and jaxtyping refuses the bare `...` it leaves.
type SuppliedStateValues = FloatND | Int[Array, "..."]


# One argument of a user economic function, exactly as `EconFunction.__call__`
# accepts it. Named so a call site binding such arguments can say so. Integer
# arrays may have any width: with x64 enabled, states, actions and indices are
# int64.
type EconFunctionArg = (
    FloatND | Int[Array, "..."] | BoolND | float | MappingLeaf | SequenceLeaf
)

# The arguments of a user economic function, keyed by the names they reference.
type EconFunctionKwargs = frozendict[ReferenceName, EconFunctionArg]

# A value array, or its abstract description: shape, dtype and sharding without data.
# Programs are lowered against the abstract form and called with the concrete one.
type ValueTemplate = FloatND | jax.ShapeDtypeStruct


# A static workspace width the execution plan tiles a kernel's loop with, passed
# as a keyword such as `_lcm_cell_width`. It sizes the compiled program, so it is
# a Python `int` and never traced.
type StaticWidth = int

# One argument of a generated `QAndFFunction` or `MaxQOverAFunction`: an argument
# of a user function, a per-regime mapping of value arrays or of flat params, the
# engine's own tree of query arguments by query key, or the static width of a
# tiled program.
# The key the engine gives one policy query, such as `query_0`.
type QueryKey = str
# One query's arguments by name: user-function arguments next to the engine's own
# entries, such as the projection operands.
type QueryArguments = frozendict[str, PytreeValue]
# The transfer parameters a query's projection reads, by operand name, stored in
# its arguments under the projection entry.
type ProjectionOperands = frozendict[str, PytreeValue]
# The values a query's projection, guard and observation helpers may read, by name:
# projection operands, source states, period, age and physical frames.
type AvailableOperands = frozendict[str, PytreeValue]

# The arguments a Q-and-F reader receives by name. Python collects **kwargs in a
# dict, so a caller freezes them before handing them on.
type QAndFKwargs = frozendict[ReferenceName, PytreeValue] | EconFunctionKwargs
# One argument of a Q-and-F reader: any value of a query's or a cell's arguments.
type QAndFArg = PytreeValue

# A value tree as the engine hands it to JAX: arrays and Python scalars at the
# leaves, nested in tuples and frozen string-keyed mappings. The beartype claw
# checks the outer levels of a recursive alias; ty checks every level.
type ArrayTree = (
    ValueND
    | bool
    | int
    | float
    | tuple[ArrayTree, ...]
    | frozendict[str, ArrayTree]
    | None
)

# The abstract counterpart of an `ArrayTree`, for lowering and memory profiling.
type ShapeDtypeTree = (
    jax.ShapeDtypeStruct
    | tuple[ShapeDtypeTree, ...]
    | frozendict[str, ShapeDtypeTree]
    | None
)

# A value tree as JAX flattens it, wider than `ArrayTree` at both ends:
# - a node may also be a registered pytree class: a params leaf, or a dataclass such
#   as `EGMCarry` or a published policy, which the claw checks as a whole;
# - a leaf may also be a host NumPy array or scalar.
# Every `ArrayTree` is a `PytreeValue`; naming it as a member keeps that true for
# ty through the recursive members.
type PytreeValue = (
    ArrayTree
    | ValueND
    | ReadOnlyHostArray
    | np.generic
    | bool
    | int
    | float
    | MappingLeaf
    | SequenceLeaf
    | DataclassInstance
    | tuple[PytreeValue, ...]
    | frozendict[str, PytreeValue]
    | None
)

if TYPE_CHECKING:
    # ty does not prove that every `PytreeValue` matches `PytreeByPeriod`'s members,
    # so the alias names it as a member of its own.
    type _PytreeValueForTy = PytreeValue
else:
    # beartype cannot build a check for a recursive alias that names `PytreeValue`
    # beside further self-references; every `PytreeValue` already matches
    # `PytreeByPeriod`'s other members, so the claw checks the same trees.
    type _PytreeValueForTy = None

# A value tree whose mapping levels may be keyed by name or by period, at any depth,
# as the solve and the simulation hold their per-period inputs, outputs and
# intermediates: inside tuples of roots, below a regime name, or in a tuple of chunk
# results. It names `PytreeValue`'s members itself rather than `PytreeValue`: beartype
# cannot build a check for an alias over `PytreeValue` with further
# self-references, and this self-contained form stays checkable in any union. The
# beartype claw checks only the outer levels of a recursive alias; ty checks every
# level.
type PytreeByPeriod = (
    _PytreeValueForTy
    | ArrayTree
    | ValueND
    | ReadOnlyHostArray
    | np.generic
    | bool
    | int
    | float
    | MappingLeaf
    | SequenceLeaf
    | DataclassInstance
    | tuple[PytreeByPeriod, ...]
    | frozendict[str, PytreeByPeriod]
    | frozendict[int, PytreeByPeriod]
    | None
)

# The abstract counterpart of a `PytreeValue`, for lowering and memory profiling.
type ShapeDtypePytree = (
    ShapeDtypeTree
    | jax.ShapeDtypeStruct
    | MappingLeaf
    | SequenceLeaf
    | DataclassInstance
    | tuple[ShapeDtypePytree, ...]
    | frozendict[str, ShapeDtypePytree]
    | None
)

if TYPE_CHECKING:
    # ty does not prove that every `PytreeValue` or `ShapeDtypePytree` matches
    # `ArgumentTree`'s members, so the alias names both as members of its own.
    type _ArgumentValueForTy = PytreeValue | ShapeDtypePytree
else:
    # beartype cannot build a check for a recursive alias that names `PytreeValue`
    # beside further self-references; every such tree already matches
    # `ArgumentTree`'s other members, so the claw checks the same trees.
    type _ArgumentValueForTy = None

# The arguments of a core program, concrete or abstract: name-keyed trees whose
# leaves are arrays, host values or `jax.ShapeDtypeStruct` templates, mixed in one
# tree while a plan rebuilds a branch. It names its members itself so the beartype
# claw can check it; the claw checks only the outer levels of a recursive alias.
type ArgumentTree = (
    _ArgumentValueForTy
    | ArrayTree
    | ShapeDtypeTree
    | ValueND
    | ReadOnlyHostArray
    | jax.ShapeDtypeStruct
    | np.generic
    | bool
    | int
    | float
    | MappingLeaf
    | SequenceLeaf
    | DataclassInstance
    | tuple[ArgumentTree, ...]
    | frozendict[str, ArgumentTree]
    | None
)

# A concrete argument tree after simulation operand placement: every numeric
# leaf is a device array; params leaves and `None` pass through, and a dataclass
# node is rebuilt around its placed fields. The beartype claw checks only the
# outer levels of a recursive alias.
type DeviceTree = (
    jax.Array
    | MappingLeaf
    | SequenceLeaf
    | DataclassInstance
    | tuple[DeviceTree, ...]
    | frozendict[str, DeviceTree]
    | None
)

# Any argument tree after simulation operand placement: a `DeviceTree` whose
# leaves may also be `jax.ShapeDtypeStruct` templates, which pass through.
type PlacedTree = (
    DeviceTree
    | jax.ShapeDtypeStruct
    | tuple[PlacedTree, ...]
    | frozendict[str, PlacedTree]
)


if TYPE_CHECKING:
    # ty keeps mapping keys invariant, so `frozendict[Hashable, ...]` admits no mapping
    # with narrower keys; the key types that reach a footprint are named for ty.
    type _FootprintViewOrTree = (
        PytreeByPeriod
        | _ViewPeriods[FloatND]
        | _ViewPeriods[SimulationPolicy]
        | ArgumentTree
        | frozendict[tuple[str, str], FootprintTree]
        | frozendict[tuple[str, ArtifactKey], FootprintTree]
        | frozendict[int, FootprintTree]
        | frozendict[str, FootprintTree]
    )
else:
    # beartype checks `frozendict[Hashable, ...]` below against any key type; naming the
    # other recursive aliases here would stop it from building the check.
    # Resolve the view only when checking a value. Its module imports the
    # footprint routines and sampling a view would copy a value to the device.
    type _FootprintViewOrTree = Annotated[
        object, Is[lambda value: isinstance(value, _ViewPeriods)]
    ]

# A tree whose device buffers are measured or registered: any JAX pytree of arrays,
# host values (complex process-grid scalars among them) and `jax.ShapeDtypeStruct`
# templates (which own no device bytes), with mapping levels keyed by names,
# periods, edges or other hashable keys. The beartype claw checks only the outer
# levels of a recursive alias.
type FootprintTree = (
    _FootprintViewOrTree
    | ArrayTree
    | ShapeDtypeTree
    | ValueND
    | ReadOnlyHostArray
    | jax.ShapeDtypeStruct
    | np.generic
    | bool
    | int
    | float
    | complex
    | MappingLeaf
    | SequenceLeaf
    | DataclassInstance
    | tuple[FootprintTree, ...]
    | frozendict[Hashable, FootprintTree]
    | None
)


# Solvers can define their own frozen records. The artifact validator checks
# the exact class, fields and array shapes against the solver declaration.
# A record or tuple can contain an absent child.
type ArtifactPayload = (
    jax.Array
    | ReadOnlyHostArray
    | np.generic
    | bool
    | int
    | float
    | DataclassInstance
    | tuple[ArtifactPayload, ...]
    | None
)

if TYPE_CHECKING:
    type UncheckedArtifact = ArtifactPayload
else:
    # Let the validator check a solver's input before any automatic check
    # can inspect its fields or run code on a foreign object.
    type UncheckedArtifact = object  # noqa: PAN001 - runtime fallback, explained in the comment above


if TYPE_CHECKING:
    # A child handed to a registered pytree's `unflatten`:
    # - a concrete or traced array, or a host array or scalar, during calls;
    # - a `jax.ShapeDtypeStruct` or a `jax.stages.ArgInfo` during AOT lowering;
    # - a `jax.sharding.Sharding` when JAX lays shardings out like the tree;
    # - the artifact authority's opaque token when it compiles a payload template;
    # - `None` for an absent leaf.
    type PytreeChild = (
        ValueND
        | ReadOnlyHostArray
        | np.generic
        | jax.ShapeDtypeStruct
        | jax.stages.ArgInfo
        | jax.sharding.Sharding
        | _ArtifactLeafToken
        | StateAxesLeading
        | bool
        | int
        | float
        | None
    )
else:
    # JAX also unflattens with placeholder leaves of its own (`PytreeLeaf` proxies,
    # `object()` sentinels), so the claw accepts any child.
    type PytreeChild = object  # noqa: PAN001 - runtime fallback, explained in the comment above


# A runtime annotation object. Python admits any value as an annotation, including
# `Annotated` and `Literal` forms, so each consumer classifies the forms it reads.
type AnnotationForm = object  # noqa: PAN001 - an annotation may be any expression's value, and `Annotated` metadata any object

# Shardings laid out like the tree they place.
type ShardingTree = (
    jax.sharding.Sharding
    | tuple[ShardingTree, ...]
    | frozendict[str, ShardingTree]
    | None
)

# A copied lowering descriptor: strings, integers, Booleans, bytes and `None` at
# the leaves, nested in tuples, frozensets and read-only mappings. It retains no
# live payload.
type LoweringDescriptor = (
    str
    | int
    | bool
    | bytes
    | tuple[LoweringDescriptor, ...]
    | frozenset[LoweringDescriptor]
    | frozendict[LoweringDescriptor, LoweringDescriptor]
    | None
)

# `json.loads` builds lists and dicts, and `json.dumps` writes any sequence or
# mapping: that shape is fixed by Python's `json` module. Give the type checker
# only read operations on an object node, so a reader cannot insert a value.
if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    class _JSONObject[V](Protocol):
        """Read a JSON object node without modifying it."""

        def items(self) -> Iterable[tuple[str, V]]: ...
        def __getitem__(self, key: str, /) -> V: ...
        def __iter__(self) -> Iterator[str]: ...
        def __len__(self) -> int: ...
else:
    type _JSONObject[V] = dict[str, V] | frozendict[str, V]  # noqa: IMM001 - `json.loads` builds dicts: the shape of Python's `json` module

# A value that `json.dumps` writes and `json.loads` reads back.
type JSONValue = JSONScalar | Sequence[JSONValue] | _JSONObject[JSONValue] | None  # noqa: IMM001 - `json.loads` builds lists: the shape of Python's `json` module
# A published JSON tree with immutable object and array nodes.
type FrozenJSONValue = (
    JSONScalar | tuple[FrozenJSONValue, ...] | frozendict[str, FrozenJSONValue] | None
)

# A host NumPy operand, as opposed to a device `jax.Array`.
type HostArray = npt.NDArray[np.generic]


def _is_read_only(array: npt.NDArray[np.generic]) -> bool:
    """Return whether NumPy refuses writes to `array`."""
    return not array.flags.writeable


# A host NumPy array that refuses writes, for an array stored in an object or a cache.
# `ReadOnlyHostArray[np.float64]` also fixes the element type.
type ReadOnlyHostArray[Element: np.generic = np.generic] = Annotated[
    npt.NDArray[Element], Is[_is_read_only]
]

# A read-only host array of row numbers, such as the rows a component job simulated.
type ReadOnlyRowHostArray = Annotated[npt.NDArray[np.int64], Is[_is_read_only]]

# A read-only host array of Booleans, such as a row activation mask.
type ReadOnlyBoolHostArray = Annotated[npt.NDArray[np.bool_], Is[_is_read_only]]


# What `read_only_host_array` accepts: a host or device array, a scalar, or a
# tuple of them, such as a random address's words.
type HostArraySource = (
    npt.NDArray[np.generic]
    | jax.Array
    | np.generic
    | bool
    | int
    | float
    | tuple[HostArraySource, ...]
)


@overload
def read_only_host_array[Element: np.generic](
    *, value: HostArraySource, dtype: np.dtype[Element] | type[Element]
) -> ReadOnlyHostArray[Element]: ...
@overload
def read_only_host_array[Element: np.generic](
    *, value: npt.NDArray[Element], dtype: None = None
) -> ReadOnlyHostArray[Element]: ...
@overload
def read_only_host_array(
    *, value: HostArraySource, dtype: np.dtype | type[np.generic] | None = None
) -> ReadOnlyHostArray: ...
def read_only_host_array(
    *, value: HostArraySource, dtype: np.dtype | type[np.generic] | None = None
) -> ReadOnlyHostArray:
    """Return `value` as a host array that refuses writes, never flipping a caller's.

    A read-only NumPy array can share storage with an older writable view.
    Copy each caller array, including empty arrays, so the declaration owns
    both its data and its shape and write flag.
    """
    array = np.asarray(
        value, dtype=dtype, copy=True if isinstance(value, np.ndarray) else None
    )
    array.flags.writeable = False
    return array


def frozen_host_array[Array: np.ndarray](array: Array) -> Array:
    """Mark an array the engine has just built read-only, and return it.

    Only for an array no one else holds: a fresh result of `np.empty`, `astype`,
    fancy indexing or arithmetic. A value that may be a caller's array goes
    through `read_only_host_array` instead.
    """
    array.flags.writeable = False
    return array


type Params = frozendict[
    str,
    ParamsLeaf | frozendict[str, ParamsLeaf | frozendict[str, ParamsLeaf]],
]

# Internal regime parameters: A flat mapping with function-qualified names.
# Keys are always function-qualified (e.g., "utility__risk_aversion",
# "koopmans_aggregator__discount_factor"). Values are canonical-dtype JAX arrays or
# canonical-narrow container leaves.
type FlatRegimeParams = frozendict[
    QualifiedName, FloatND | IntND | BoolND | MappingLeaf | SequenceLeaf
]
# The `edges` level of the internal params: per source regime, the flat params of
# the callables its edges declare, keyed by their declaration path below
# `params["edges"][source]` joined by the qname delimiter.
type FlatEdgeParams = frozendict[RegimeName, FlatRegimeParams]
# Every regime's own flat params under its name, and the edge level under
# `"edges"`.
type FlatParams = frozendict[RegimeName, FlatRegimeParams | FlatEdgeParams]

# Immutable templates, used internally. Within a regime, a key is either:
# - a function name ⇒ that function's params (`{param: type-string}`)
# - a target regime's name ⇒ target-local transition params. Ordinary output
#   laws nest one level deeper (`{next_state: {param: type-string}}`); a joint
#   kernel additionally owns role branches for its support and probabilities
#   (`{kernel: {support: {...}, probabilities: {...}}}`).
type RegimeParamsTemplateNode = str | frozendict[str, RegimeParamsTemplateNode]
type RegimeParamsTemplate = frozendict[
    FunctionName | RegimeName, frozendict[str, RegimeParamsTemplateNode]
]
# One source's branch of the `edges` template: nested by declaration path below
# `params["edges"][source]`, so its first level mixes parameters (a law over all
# targets) and target names.
type EdgeParamsTemplate = frozendict[str, RegimeParamsTemplateNode]
# One branch per regime, plus an `"edges"` branch mapping each source regime to
# its `EdgeParamsTemplate` when any source's edges declare a parameter.
type ParamsTemplate = frozendict[RegimeName, RegimeParamsTemplate]

# The payload classes the shipped replay routes declare. A regime's own
# `SimulationPhase.replay_route` names which one it publishes and under which
# `ReplayMode`; this alias only spells the union of those declarations.
type SimulationPolicy = (
    EGMSimPolicy | NBEGMGridPolicy | NNBEGMSimPolicy | NestedEGMSimPolicy
)
# Sparse over regimes: the inner mapping carries an entry only for regimes
# whose kernels publish a simulation policy. Regimes that publish none are
# absent — callers must not assume the full regime keyset.
# Each is one of:
# - the frozendict a solve builds on the device
# - the read-through view (`_ViewPeriods` in `_lcm.solution.host_values`) of what
#   a solve kept in host memory or on disk, handing out a device copy of each
#   entry it is asked for
# - for values, a result's `ValueStore`, which reads each entry on lookup
if TYPE_CHECKING:
    # Value function arrays by period and regime.
    type PeriodToRegimeToVArr = (
        frozendict[int, frozendict[RegimeName, FloatND]]
        | _ViewPeriods[FloatND]
        | ValueStore
    )
    type PeriodToRegimeToSimulationPolicy = (
        frozendict[int, frozendict[RegimeName, SimulationPolicy]]
        | _ViewPeriods[SimulationPolicy]
    )
else:
    # A type check must not fetch a value function. For example, reading
    # solution.values[0]["working"] can load an array from disk or copy it
    # to the GPU. Check the type of the store or view without reading an entry.
    # ValueStore checks each row when it accepts a solver's table.
    type PeriodToRegimeToVArr = (
        frozendict[int, frozendict[RegimeName, object]]  # noqa: PAN001 - runtime fallback, explained in the comment above
        | Annotated[
            object, Is[lambda view: isinstance(view, (_ViewPeriods, ValueStore))]
        ]
    )
    type PeriodToRegimeToSimulationPolicy = (
        frozendict[int, frozendict[RegimeName, object]]  # noqa: PAN001 - runtime fallback, explained in the comment above
        | Annotated[object, Is[lambda view: isinstance(view, _ViewPeriods)]]
    )


@runtime_checkable
class EconFunction(Protocol):
    """A numeric model function after processing into the engine signature.

    Covers the *value-side* user-supplied content of a regime: the period
    utility and any helper / DAG functions
    whose output is consumed by them. Returns a numeric array
    (`FloatND` or `IntND`). Feasibility predicates live in
    `ConstraintFunction`; state / regime / process transitions live in
    `TransitionFunction`.

    Used for both type checking and beartype runtime checks.

    """

    def __call__(
        self,
        *args: EconFunctionArg,
        **kwargs: EconFunctionArg,
    ) -> FloatND | IntND: ...


@runtime_checkable
class ConstraintFunction(Protocol):
    """A feasibility predicate over (state, action, params).

    Returns a boolean array indicating whether each grid point is
    feasible. Stored on `Regime.constraints` and combined into the
    `F` array of `Q_and_F`.

    Used for both type checking and beartype runtime checks.

    """

    def __call__(
        self,
        *args: EconFunctionArg,
        **kwargs: EconFunctionArg,
    ) -> BoolND: ...


@runtime_checkable
class TransitionFunction(Protocol):
    """A state / regime / process transition function.

    Bound from `Model(edges=...)` as a source's regime law, in
    `Regime.state_transitions` (per-state, plus per-target dicts),
    and as the auto-generated stubs for process-derived transitions.
    Returns the deterministic next-period value (`IntND` / `FloatND`)
    or, for stochastic / weight functions, the corresponding numeric
    array (probability mass, weight, etc.).

    Used for both type checking and beartype runtime checks.

    """

    def __call__(
        self,
        *args: EconFunctionArg,
        **kwargs: EconFunctionArg,
    ) -> FloatND | IntND: ...


@runtime_checkable
class RegimeTransitionFunction(Protocol):
    """The processed regime transition function for the solve phase.

    Wraps the user's `next_regime` function so its output is a mapping of
    target regime name to a transition-probability array, rather than a
    raw array indexed by regime id.

    Used for both type checking and beartype runtime checks.

    """

    def __call__(
        self,
        *args: EconFunctionArg,
        **kwargs: EconFunctionArg,
    ) -> frozendict[RegimeName, FloatND]: ...


@runtime_checkable
class VmappedRegimeTransitionFunction(Protocol):
    """The processed regime transition function for the simulate phase.

    The `vmap`-over-agents counterpart of `RegimeTransitionFunction`:
    same mapping output, with each probability array carrying a leading
    per-agent axis.

    Used for both type checking and beartype runtime checks.

    """

    def __call__(
        self,
        *args: EconFunctionArg,
        **kwargs: EconFunctionArg,
    ) -> frozendict[RegimeName, FloatND]: ...


@runtime_checkable
class QAndFFunction[Output: PytreeValue = tuple[FloatND, BoolND]](Protocol):
    """The function that computes Q and F.

    Q is the state-action value function. F is a boolean array that indicates whether
    the state-action pair is feasible.

    Used for both type checking and beartype runtime checks.

    """

    def __call__(
        self,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        **kwargs: QAndFArg,
    ) -> Output: ...


@runtime_checkable
class MaxQOverAFunction[
    Output: PytreeValue = FloatND | tuple[FloatND, BoolND],
](Protocol):
    """The function that maximizes Q over all actions.

    Q is the state-action value function. The MaxQOverCFunction returns the maximum of Q
    over all actions. For a collective regime the core returns the pair
    `(V, D)` — the member-axis value array plus the boolean dissolution
    flag — instead of the plain V array.

    Used for both type checking and beartype runtime checks.

    """

    def __call__(
        self,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        **kwargs: QAndFArg,
    ) -> Output: ...


@runtime_checkable
class EGMStepFunction[Output: PytreeValue = tuple[FloatND, EGMCarry, EGMSimPolicy]](
    Protocol
):
    """The per-period DC-EGM kernel for one regime.

    Consumes the regime's exogenous state grids, the rolling EGM-carry
    mapping, and the regime's flat params; returns the regime's value-function
    array on the exogenous state grid, the carry its parents interpolate, and
    the published consumption policy simulation interpolates off-grid. The
    `_lcm_*` keywords are the static block widths the execution plan tiles the
    kernel's loops with.

    Used for both type checking and beartype runtime checks.

    """

    def __call__(
        self,
        *,
        next_regime_to_continuation: frozendict[RegimeName, EGMCarry],
        _lcm_stochastic_node_width: int | None = None,
        _lcm_cell_width: int | None = None,
        _lcm_savings_point_width: int | None = None,
        _lcm_euler_point_width: int | None = None,
        _lcm_envelope_cell_width: int = 1,
        _lcm_prepared_nested_floor: PreparedNestedFloor | None = None,
        **kwargs: EconFunctionArg,
    ) -> Output: ...


@runtime_checkable
class EGMCarryProducer(Protocol):
    """Closed-form carry producer for a terminal regime.

    Maps the regime's solved value-function array (plus its state grids and
    flat params) to the EGM carry a DC-EGM parent interpolates.

    Used for both type checking and beartype runtime checks.

    """

    def __call__(
        self,
        *,
        V_arr: FloatND,
        **kwargs: EconFunctionArg,
    ) -> EGMCarry: ...


@runtime_checkable
class ArgmaxQOverAFunction[Output: PytreeValue = tuple[IntND, FloatND]](Protocol):
    """The function that finds the argmax of Q over all actions.

    Q is the state-action value function. The ArgmaxQOverCFunction returns the argmax
    and the maximum of Q over all actions.

    Used for both type checking and beartype runtime checks.

    """

    def __call__(
        self,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        **kwargs: QAndFArg,
    ) -> Output: ...


@runtime_checkable
class StochasticNextFunction(Protocol):
    """The function that simulates the next state of a stochastic variable.

    Used for both type checking and beartype runtime checks.

    """

    def __call__(self, **kwargs: FloatND | IntND) -> FloatND | IntND: ...


@runtime_checkable
class NextStateSimulationFunction(Protocol):
    """The function that computes the next states during the simulation.

    Returns a nested mapping `{target_regime: {next_<state>: array}}`. Used for
    both type checking and beartype runtime checks.

    """

    def __call__(
        self,
        **kwargs: FloatND | IntND | Period | Age | MappingLeaf | SequenceLeaf,
    ) -> frozendict[RegimeName, frozendict[str, DiscreteState | ContinuousState]]: ...


@runtime_checkable
class NextStateSolutionFunction(Protocol):
    """The function that computes one target's next states during the solution.

    Returns a frozen table with one array per next state.

    """

    def __call__(
        self,
        **kwargs: EconFunctionArg,
    ) -> frozendict[TransitionFunctionName, DiscreteState | ContinuousState]: ...
