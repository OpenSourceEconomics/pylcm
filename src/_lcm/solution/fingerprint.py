"""Durable semantic fingerprints for labelled solution compatibility."""

import annotationlib
import builtins
import dataclasses
import dis
import functools
import hashlib
import importlib.metadata
import inspect
import json
import os
import pathlib
import platform
import re
import sys
import types
import typing
from collections.abc import Callable, Iterator, Mapping, Sized
from enum import Enum, auto
from fractions import Fraction
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeIs, cast

import dags.exceptions as dags_exceptions
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import jaxlib
import numpy as np
from beartype import BeartypeConf
from beartype import beartype as _beartype_decorator
from beartype.vale import Is
from jax import Array

import _lcm.certainty_equivalent as certainty_equivalent_declarations
import _lcm.constraints.ir as constraint_ir
import _lcm.egm.interp as interp_declarations
import _lcm.grids as grid_machinery
import _lcm.optimization.golden_section as golden_section_declarations
import _lcm.power_mean as power_mean_declarations
import _lcm.probability as probability_declarations
import _lcm.utils.functools as functools_declarations
import _lcm.zero_safe as zero_safe_declarations
import lcm.additive_shock_transition as additive_shock_declarations
import lcm.exceptions as lcm_exceptions
import lcm.grids as grid_declarations
import lcm.koopmans_aggregation as koopmans_declarations
from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.continuation import ContinuationSpec, EGMQuerySpec
from _lcm.egm.query_data import QueryNodeKind
from _lcm.engine import NNBEGMPolicyRead, Regime
from _lcm.execution.value_transfer import ValueArtifactAddress
from _lcm.grids import Grid
from _lcm.optimization.golden_section import GoldenSectionResult
from _lcm.output_roles import InRole, OutputRole
from _lcm.params.edges import EDGES, flat_namespaces, regime_kernel_params
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.regime_building.value_adapter import AdaptedBuild, ValueAdapter
from _lcm.regime_law import RegimeLaw, RegimeLaws
from _lcm.time import ModelTime, Stages, TimeAxis, coordinate_kind, step_count
from _lcm.typing import (
    DataclassInstance,
    FlatEdgeParams,
    FlatParams,
    FlatRegimeParams,
    HostArray,
    ParamsLeaf,
    RegimeName,
    RegimeNamesToIds,
    StateName,
)
from _lcm.utils.containers import in_message_order, without_key
from _lcm.utils.error_messages import format_messages
from lcm.case_piece import (
    AffineBreakpoint,
    CaseBoundary,
    PieceMeta,
    PiecewiseAffineMeta,
)
from lcm.decoupled import Decoupled
from lcm.execution import InvariantBlockSchedule, WidthSearch
from lcm.grids import ConditionalAction, DiscreteGrid
from lcm.phased import Phased
from lcm.shocks import Discrete as DiscreteShock
from lcm.shocks import (
    ShockGroup,
    ShockGroupName,
    _correlation_record,
    _Independence,
    _ordered_laws,
)
from lcm.solver_api import (
    ArtifactChannel,
    AxisRole,
    PersistencePolicy,
    SolverIdentity,
)
from lcm.transition import AgeRange
from lcm.typing import (
    ActionName,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    UserAge,
    UserParams,
)
lazy from _lcm.regime_building.collective import ParetoWeights
lazy from _lcm.solution.contract import FinalizedUserRegime, Solver, UserRegimesMapping
lazy from _lcm.typing import (
    ConstraintFunctionsMapping,
    EconFunctionsMapping,
    RegimeTransitionFunction,
    TransitionFunctionsMapping,
    VmappedRegimeTransitionFunction,
)

# beartype compiles every guard it writes under this synthetic filename.
_BEARTYPE_BODY_FILENAME_PREFIX = "<@beartype("
_BEARTYPE_CLAW_STATE = vars(certainty_equivalent_declarations).get(
    "__claw_state_beartype__"
)
_INSPECT_SIGNATURE_FUNCTION = inspect.signature
_INSPECT_SIGNATURE_CODE = inspect.signature.__code__
_FUNCTION_METADATA = frozenset(
    {
        "__annotate__",
        "__annotations__",
        "__beartype_annotations",
        "__beartype_args_lens",
        "__signature__",
        "__type_params__",
    }
)
_KEY_OBSERVERS = (iter, tuple, list, len)
_BUILTIN_TYPE = type
_BUILTIN_VARS = vars
_BUILTIN_GETATTR = getattr
_GETATTR_WITHOUT_DEFAULT = 2
_GETATTR_WITH_DEFAULT = 3
_BUILTIN_NEXT = next
_BUILTIN_ITER = iter
_DATACLASSES_MISSING = dataclasses.MISSING
# A value the hasher walks: what a hashed callable's globals, closure cells,
# defaults, fields and instance state hold, or what a pylcm module binds.
type _Reachable = object  # noqa: PAN001 - user code and pylcm's modules may bind any object, and the hasher must classify each one
# What a callable the hasher inspects would return. The hasher reads a callable's
# signature, code and state and never calls it.
type _CallResult = object  # noqa: PAN001 - an uncalled callable's result is never consumed, so any result type is admitted
# A function annotation as Python evaluates it.
type _Annotation = object  # noqa: PAN001 - an annotation may be any expression's value, and `Annotated` metadata any object
_DATACLASSES_FIELD_MARKERS: tuple[tuple[str, object], ...] = tuple(  # noqa: PAN001 - the stdlib's dataclass field markers have no public type
    (name, vars(dataclasses)[name])
    for name in ("_FIELD", "_FIELD_CLASSVAR", "_FIELD_INITVAR")
)
# The directories pylcm's own modules load from, captured while the packages are
# imported. A module merely named like one of them, or a class whose writable
# `__module__` claims one, resolves against these rather than against its claim.
_SHIPPED_PYLCM_PACKAGE_ROOTS = tuple(
    str(pathlib.Path(root).resolve()) + os.sep
    for package in (sys.modules["_lcm"], sys.modules["lcm"])
    for root in package.__path__
)
_PYTHON_IMPLEMENTATION_SEAL = (
    sys.implementation.name,
    tuple(sys.implementation.version),
    sys.implementation.cache_tag,
)
_BUILTIN_TYPE_OBJECTS = frozenset(
    value for value in vars(builtins).values() if isinstance(value, type)
)
# Accept the exact namespace type that Python exposes on classes and signatures.
_CLASS_NAMESPACE_TYPE = type(vars(type))
_TRUSTED_DECLARATIVE_ENUM_TYPES = frozenset(
    {
        ArtifactChannel,
        AxisRole,
        PersistencePolicy,
        InvariantBlockSchedule,
        WidthSearch,
        _Independence,
        QueryNodeKind,
        OutputRole,
        type(annotationlib.Format.VALUE),
        type(inspect.Parameter.POSITIONAL_ONLY),
    }
)
_ARRAY_METADATA_READS = frozendict(
    {
        "shape": tuple,
        "size": int,
        "ndim": int,
        "dtype": np.dtype,
    }
)


class _NotArrayMetadata(Enum):
    """Marks an attribute read that is not trusted array metadata."""

    NOT_ARRAY_METADATA = auto()


_NOT_ARRAY_METADATA: Final = _NotArrayMetadata.NOT_ARRAY_METADATA
# The exported grid classes of both the public shells and their machinery.
# `ConditionalAction` was never in this set; moving it to `lcm.grids` keeps it out.
_TRUSTED_GRID_TYPE_OBJECTS = frozenset(
    value
    for module in (grid_machinery, grid_declarations)
    for name in module.__all__
    if isinstance(value := getattr(module, name), type)
    and issubclass(value, Grid)
    and value is not ConditionalAction
)
_TRUSTED_CONSTRAINT_TYPE_OBJECTS = frozenset(
    value
    for value in vars(constraint_ir).values()
    if isinstance(value, type) and value.__module__ == constraint_ir.__name__
)
_TRUSTED_CERTAINTY_EQUIVALENT_TYPE_OBJECTS = frozenset(
    value
    for value in vars(certainty_equivalent_declarations).values()
    if isinstance(value, type)
    and value.__module__ == certainty_equivalent_declarations.__name__
)
_TRUSTED_CASE_DECLARATION_TYPES = frozenset(
    {AffineBreakpoint, CaseBoundary, PieceMeta, PiecewiseAffineMeta}
)
_TRUSTED_DAGS_EXCEPTION_TYPES = frozenset(
    value
    for value in vars(dags_exceptions).values()
    if isinstance(value, type)
    and issubclass(value, Exception)
    and value.__module__ == dags_exceptions.__name__
)
_TRUSTED_PYLCM_EXCEPTION_TYPES = frozenset(
    value
    for value in vars(lcm_exceptions).values()
    if isinstance(value, type)
    and issubclass(value, Exception)
    and value.__module__ == lcm_exceptions.__name__
)
_TRUSTED_DIRECT_TYPE_OBJECTS = (
    frozenset(
        {
            functools.partial,
            types.MethodType,
            inspect.Signature.empty,
            np.dtype,
            GoldenSectionResult,
            frozendict,
            _CLASS_NAMESPACE_TYPE,
        }
    )
    | _TRUSTED_GRID_TYPE_OBJECTS
    | _TRUSTED_CONSTRAINT_TYPE_OBJECTS
    | _TRUSTED_CERTAINTY_EQUIVALENT_TYPE_OBJECTS
    | _TRUSTED_DAGS_EXCEPTION_TYPES
    | _TRUSTED_PYLCM_EXCEPTION_TYPES
)
_TRUSTED_TERMINAL_OBJECT_TYPES = (
    _TRUSTED_GRID_TYPE_OBJECTS
    | _TRUSTED_CONSTRAINT_TYPE_OBJECTS
    | _TRUSTED_CERTAINTY_EQUIVALENT_TYPE_OBJECTS
    | _TRUSTED_CASE_DECLARATION_TYPES
    # A value-grid adapter, and the build of an age-specialized marker whose
    # functions it adapts, mean their user function and grids, their fields;
    # an output-role wrapper means its user function and role.
    | frozenset({ValueAdapter, AdaptedBuild, InRole})
)
# Every regime declaration was hashed with these two empty slots, so they stay in
# its record at their empty values and no model's durable fingerprint moves.
_DURABLE_EMPTY_REGIME_FIELDS = (
    ("value_constraints", frozendict({})),
    ("same_period_refs", frozendict({})),
)


def _anchored_module_closure(
    *roots: types.ModuleType,
) -> tuple[types.ModuleType, ...]:
    """Capture public submodules reachable from genuine package-module roots."""
    modules: list[types.ModuleType] = []
    seen: set[int] = set()
    queue = [(root, root.__name__) for root in roots]
    while queue:
        module, prefix = queue.pop()
        if id(module) in seen:
            continue
        seen.add(id(module))
        modules.append(module)
        queue.extend(
            (child, prefix)
            for name, child in vars(module).items()
            if not name.startswith("_")
            if isinstance(child, types.ModuleType)
            and child.__name__.startswith(f"{prefix}.")
        )
    return tuple(modules)


# JAX wraps many public numerical functions in callable extension objects, NumPy
# exposes ufuncs, and both libraries expose scalar constructors as class objects.
# Capture the genuine public objects by identity while the libraries are imported:
# neither a mutable ``__module__`` string nor assignment to a module namespace can
# make an arbitrary Python class/callable enter these sets later.
_JAX_PJIT_FUNCTION_TYPE = type(jnp.exp)
# One entry of a JAX ufunc's static properties: a jitted implementation, an
# arity, or the ufunc's identity element.
type _UfuncStaticProperty = Callable[..., Array] | bool | int | float | None
# The qualified name, executable bytes and bound arguments of a JAX ufunc method.
_JAX_UFUNC_TYPE = type(jnp.maximum)
_JAX_CUSTOM_JVP_TYPE = jax.custom_jvp
_JAX_PUBLIC_NUMERIC_MODULES = (
    jax,
    *_anchored_module_closure(
        jnp,
        jax.lax,
        jax.nn,
        jax.ops,
        jax.random,
        jsp,
    ),
)
_JAX_PUBLIC_NUMERIC_VALUES = (
    *(
        value
        for module in _JAX_PUBLIC_NUMERIC_MODULES
        for name, value in sorted(vars(module).items())
        if not name.startswith("_")
    ),
    jax.tree.map,
    jax.tree.leaves,
    jax.tree.flatten,
    jax.tree.unflatten,
    jax.tree.structure,
)
_JAX_NUMPY_UFUNCS = tuple(
    value for value in _JAX_PUBLIC_NUMERIC_VALUES if type(value) is _JAX_UFUNC_TYPE
)
_JAX_NUMERIC_PYTHON_FUNCTIONS = tuple(
    (value, value.__code__)
    for value in _JAX_PUBLIC_NUMERIC_VALUES
    if isinstance(value, types.FunctionType)
) + tuple(
    (value, value.__code__)
    for ufunc in _JAX_NUMPY_UFUNCS
    for value in cast(  # noqa: MOR002 - identity allowlist searched only with `is`; a set would invoke overloaded equality
        "dict[str, _UfuncStaticProperty]", vars(ufunc)["_ufunc__static_props"]
    ).values()
    if isinstance(value, types.FunctionType)
)
# ``cond`` has a private omission marker, not an economic default operand.
# Its meaning is the identity comparison in the original function's globals.
_JAX_COND = jax.lax.cond
_JAX_COND_CODE = _JAX_COND.__code__
_JAX_COND_ORIGINAL = vars(_JAX_COND).get("__wrapped__")
_JAX_COND_ORIGINAL_CODE = getattr(_JAX_COND_ORIGINAL, "__code__", None)
_JAX_COND_MODULE = sys.modules.get("jax._src.lax.control_flow.conditionals")
_JAX_COND_OPERAND_DEFAULT = (
    vars(_JAX_COND_MODULE).get("_no_operand_sentinel")
    if _JAX_COND_MODULE is not None
    else None
)
_JAX_NUMERIC_PJIT_FUNCTIONS = tuple(
    (value, vars(value).get("_fun"), getattr(vars(value).get("_fun"), "__code__", None))
    for value in _JAX_PUBLIC_NUMERIC_VALUES
    if type(value) is _JAX_PJIT_FUNCTION_TYPE
) + tuple(
    (value, vars(value).get("_fun"), getattr(vars(value).get("_fun"), "__code__", None))
    for ufunc in _JAX_NUMPY_UFUNCS
    for value in cast(  # noqa: MOR002 - identity allowlist searched only with `is`; a set would invoke overloaded equality
        "dict[str, _UfuncStaticProperty]", vars(ufunc)["_ufunc__static_props"]
    ).values()
    if type(value) is _JAX_PJIT_FUNCTION_TYPE
)
_JAX_NUMERIC_SCALAR_TYPES = tuple(
    value
    for value in _JAX_PUBLIC_NUMERIC_VALUES
    if isinstance(value, type) and type(value) is type(jnp.int32)
)
_JAX_PUBLIC_NUMERIC_TYPE_OBJECTS = tuple(
    value for value in _JAX_PUBLIC_NUMERIC_VALUES if isinstance(value, type)
)
_NUMPY_UFUNCS = tuple(value for value in vars(np).values() if type(value) is np.ufunc)  # noqa: MOR002 - identity allowlist searched only with `is`; a set would invoke overloaded equality
# Capture public extension objects, not objects merely claiming a NumPy name.
# Their C dispatch machinery is version-sealed like ufuncs; the exposed Python
# implementation must retain the identity and executable bytes captured here.
_NUMPY_ARRAY_FUNCTION_DISPATCHER_TYPE = type(np.linspace)
_NUMPY_ARRAY_FUNCTION_DISPATCHERS = tuple(
    (name, value, implementation, implementation.__code__)
    for name, value in sorted(vars(np).items())
    if not name.startswith("_")
    and type(value) is _NUMPY_ARRAY_FUNCTION_DISPATCHER_TYPE
    and isinstance(
        implementation := getattr(value, "_implementation", None), types.FunctionType
    )
)
_NUMPY_SCALAR_TYPES = tuple(
    value
    for value in vars(np).values()  # noqa: MOR002 - identity allowlist searched only with `is`; a set would invoke overloaded equality
    if isinstance(value, type) and issubclass(value, np.generic)
)
_NUMPY_SCALAR_CATEGORIES = (
    np.generic,
    np.number,
    np.integer,
    np.signedinteger,
    np.unsignedinteger,
    np.inexact,
    np.floating,
    np.complexfloating,
    np.flexible,
    np.character,
)
_NUMPY_PUBLIC_TYPE_OBJECTS = tuple(
    value
    for name, value in vars(np).items()  # noqa: MOR002 - identity allowlist searched only with `is`; a set would invoke overloaded equality
    if not name.startswith("_") and isinstance(value, type)
)


if TYPE_CHECKING:
    # The solve or simulate declarations whose callables a parameter-usage walk
    # reads, in one tuple.
    type _CallableDeclarations = tuple[
        EconFunctionsMapping
        | ConstraintFunctionsMapping
        | TransitionFunctionsMapping
        | RegimeTransitionFunction
        | VmappedRegimeTransitionFunction
        | ParetoWeights
        | None,
        ...,
    ]
    type _SolverInstance = Solver
else:
    # Solver imports this module. Check its class at call time.
    type _SolverInstance = Annotated[
        object, Is[lambda solver: isinstance(solver, Solver)]
    ]
    # The conservative walk must classify arbitrary nested callable declarations
    # itself, without a decorator reading their attributes first.
    type _CallableDeclarations = tuple[_Reachable, ...]


type SolutionParamProjection = frozendict[RegimeName, frozenset[str]]

# The rank, shape and dtype of one parameter leaf, nested like the data of a
# mapping or sequence leaf.
type _ParamShapeSignature = (
    tuple[tuple[int, ...], str]
    | frozendict[str, _ParamShapeSignature]
    | tuple[_ParamShapeSignature, ...]
)


def solution_param_projection(
    regimes: frozendict[RegimeName, Regime],
) -> SolutionParamProjection:
    """Name, per regime, the parameters proved to be realized-transition-only.

    A stored policy is priced against the solve-phase transition laws. A
    ``Phased`` simulate variant governs the realized path after the action has
    been chosen, so a parameter used exclusively by that realized transition
    may legitimately differ when the same solution is replayed.

    The proof is deliberately conservative. A name is listed only when it
    occurs in a simulate transition and nowhere in the complete solve-side
    semantic callable pool. This catches transitive DAG parameters (the
    compiled signatures carry their qualified names) while preserving a name
    shared with utility, feasibility, Pareto weights, a continuation helper, or
    a solve transition. Unknown/generic signatures bind more parameters; they
    never weaken compatibility.

    The projection is a function of the model's callables alone, so a model
    computes it once at build and applies it to every parameter vector.
    """
    projection: dict[RegimeName, frozenset[str]] = {}
    for regime_name, regime in regimes.items():
        solve_names, solve_accepts_unknown = _solution_parameter_usage(regime)
        simulate_names = _nested_callable_parameter_names(
            (
                regime.simulation.transitions,
                regime.simulation.compute_regime_transition_probs,
            )
        )
        # Only exact engine-qualified arguments prove ownership. A raw suffix
        # match could remove ``utility__rho`` merely because a transition has a
        # distinct ``next_state__rho`` parameter.
        projection[regime_name] = (
            frozenset() if solve_accepts_unknown else simulate_names - solve_names
        )
    return frozendict(projection)


def project_solution_params(
    *,
    flat_params: FlatParams,
    regimes: frozendict[RegimeName, Regime],
    projection: SolutionParamProjection | None = None,
) -> FlatParams:
    """Drop canonical parameters proved to be realized-transition-only.

    `projection` is the model's build-time `solution_param_projection`; when it
    is absent the projection is derived here from the regimes' callables.
    """
    realized_only_by_regime = (
        solution_param_projection(regimes) if projection is None else projection
    )
    projected: dict[RegimeName, FlatRegimeParams | FlatEdgeParams] = {}
    projected_edges: dict[RegimeName, FlatRegimeParams] = {}
    # A source's law slots are read by its own transitions, so the source's
    # realized-only names apply to its edge slots as well.
    for path, leaves in flat_namespaces(flat_params):
        realized_only = realized_only_by_regime.get(path[-1], frozenset())
        kept = frozendict(
            {name: value for name, value in leaves.items() if name not in realized_only}
        )
        if path[0] == EDGES:
            projected_edges[path[1]] = kept
        else:
            projected[path[0]] = kept
    if EDGES in flat_params:
        projected[EDGES] = frozendict(projected_edges)
    return frozendict(projected)


def fingerprint_solution_support(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> str:
    """Hash what the model-owned solution authority reads from a parameter vector.

    The authority describes value and artifact cells — shapes, axes, coordinates,
    replay capability — from the canonical model and the parameters that fix its
    concrete support: runtime-supplied grid points, process parameters, and every
    parameter leaf's shape and dtype (the replay capability certificate reads
    argument shapes, never values). Two parameter vectors with the same digest
    yield the same declared authority, so a model caches one authority per digest
    rather than deriving it again per solve.
    """
    return _fingerprint_resolved_solution_support(
        support=frozendict(
            (
                name,
                _grid_support(
                    regime=regime,
                    regime_params=regime_kernel_params(
                        flat_params=flat_params, regime_name=name
                    ),
                    process_grid_resolver=process_grid_resolver,
                ),
            )
            for name, regime in regimes.items()
        ),
        flat_params=flat_params,
    )


def _fingerprint_resolved_solution_support(
    *, support: frozendict[RegimeName, _Reachable], flat_params: FlatParams
) -> str:
    """Hash original base coordinates and parameter schemas in one shared format."""
    record = (
        ("pylcm-solution-support", 1),
        {
            name: (
                coordinates,
                {
                    param_name: _param_shape_signature(value)
                    for param_name, value in regime_kernel_params(
                        flat_params=flat_params, regime_name=name
                    ).items()
                },
            )
            for name, coordinates in support.items()
        },
    )
    return _semantic_fingerprint(record)


def _param_shape_signature(value: ParamsLeaf) -> _ParamShapeSignature:
    """Return the rank, shape, and dtype of one parameter leaf, never its bytes."""
    data = getattr(value, "data", None)
    if isinstance(data, Mapping):
        return frozendict(
            {key: _param_shape_signature(child) for key, child in data.items()}
        )
    if isinstance(data, tuple | list):
        return tuple(_param_shape_signature(child) for child in data)
    array = np.asarray(value)
    return (tuple(array.shape), _dtype_code(array.dtype))


def _solution_parameter_usage(
    regime: Regime,
) -> tuple[frozenset[str], bool]:
    """Return named solve params and whether a callable can accept unknown keys."""
    solution = regime.solution
    names, accepts_unknown = _nested_callable_parameter_usage(
        (
            solution.functions,
            solution.continuation_functions,
            solution.constraints,
            solution.transitions,
            solution.compute_regime_transition_probs,
            solution.pareto_weights,
        )
    )
    pareto_weights = solution.pareto_weights
    if pareto_weights is not None:
        names |= frozenset(pareto_weights.param_names)
    return names, accepts_unknown


def _nested_callable_parameter_names(value: _CallableDeclarations) -> frozenset[str]:
    """Collect explicit argument names from nested semantic callables."""
    names, _accepts_unknown = _nested_callable_parameter_usage(value)
    return names


def _walk_parameter_usage(  # noqa: PLR0911
    *,
    current: _Reachable,
    seen: frozenset[int],
) -> tuple[frozenset[str], bool]:
    """Collect parameter usage below one object; `seen` guards against cycles.

    `seen` holds the objects on the path from the root, so a shared object
    reached along two paths is walked on each.
    """
    if current is None or _has_exact_type(
        value=current, candidates=(bool, int, float, str, bytes)
    ):
        return frozenset(), False
    identity = id(current)
    if identity in seen:
        return frozenset(), False
    seen = seen | {identity}
    if isinstance(current, Mapping):
        return _union_parameter_usage(
            _walk_parameter_usage(seen=seen, current=child)
            for child in current.values()
        )
    if _has_exact_type(
        value=current, candidates=(tuple, list, frozenset, set)
    ) and isinstance(current, tuple | list | frozenset | set):
        return _union_parameter_usage(
            _walk_parameter_usage(seen=seen, current=child) for child in current
        )
    if dataclasses.is_dataclass(current) and not isinstance(current, type):
        field_names, field_unknown = _union_parameter_usage(
            _walk_parameter_usage(seen=seen, current=getattr(current, declaration.name))
            for declaration in dataclasses.fields(current)
        )
        if not callable(current):
            return field_names, field_unknown
        callable_names, callable_unknown = _callable_parameter_usage(current)
        return (
            field_names | callable_names,
            field_unknown or callable_unknown,
        )
    if not callable(current):
        return frozenset(), False
    return _callable_parameter_usage(current)


def _nested_callable_parameter_usage(
    value: _CallableDeclarations,
) -> tuple[frozenset[str], bool]:
    """Collect explicit names and conservatively flag generic/opaque callables."""
    return _walk_parameter_usage(seen=frozenset(), current=value)


def _callable_parameter_usage(
    value: Callable[..., _CallResult],
) -> tuple[frozenset[str], bool]:
    """Return explicit parameters and whether arbitrary keywords may be read."""
    try:
        parameters = inspect.signature(value).parameters
    except TypeError, ValueError:
        return frozenset(), True
    return frozenset(parameters), any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _union_parameter_usage(
    usages: Iterator[tuple[frozenset[str], bool]],
) -> tuple[frozenset[str], bool]:
    """Union a one-shot iterator of parameter-usage pairs."""
    names: set[str] = set()
    accepts_unknown = False
    for child_names, child_accepts_unknown in usages:
        names.update(child_names)
        accepts_unknown |= child_accepts_unknown
    return frozenset(names), accepts_unknown


def fingerprint_model(
    *,
    ages: TimeAxis,
    regimes: frozendict[RegimeName, Regime],
    user_regimes: UserRegimesMapping,
    laws: RegimeLaws,
    regime_names_to_ids: RegimeNamesToIds,
    flat_params: FlatParams,
    structure: str | None = None,
    projection: SolutionParamProjection | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> str:
    """Hash the model facts that determine stored mathematical interpretation.

    The record includes period/regime topology, state and action names, concrete
    grid support, solver and replay identities, solve-side user callable
    semantics, fixed numerical conventions, and canonical solution parameters.
    Hardware placement, compiler, sharding, tiling controls, prose descriptions,
    and ``Phased.simulate`` truth are intentionally excluded.

    The record is the model's structure and the nodes of every grid under
    `flat_params`, plus the canonical solution parameters. The lowered programs
    read those nodes and parameters as traced inputs, so their values belong only
    to a stored solution and not to `fingerprint_model_programs`.
    A caller holding a model across many parameter vectors passes the
    structure digest it already computed, and pays the callable walk once
    rather than per solve.
    """
    record = (
        ("pylcm-model-fingerprint", 7),
        _semantic_fingerprint(
            (
                ("pylcm-model-programs", 1),
                *_structure_and_support(
                    ages=ages,
                    regimes=regimes,
                    user_regimes=user_regimes,
                    laws=laws,
                    regime_names_to_ids=regime_names_to_ids,
                    flat_params=flat_params,
                    structure=structure,
                    process_grid_resolver=process_grid_resolver,
                ),
            )
        ),
        project_solution_params(
            flat_params=flat_params, regimes=regimes, projection=projection
        ),
    )
    return _semantic_fingerprint(record)


def fingerprint_model_programs(
    *,
    ages: TimeAxis,
    regimes: frozendict[RegimeName, Regime],
    user_regimes: UserRegimesMapping,
    laws: RegimeLaws,
    regime_names_to_ids: RegimeNamesToIds,
    flat_params: FlatParams,
    structure: str | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> str:
    """Hash the model facts every lowered solve program depends on.

    The record is the structure digest `fingerprint_model_structure` produces
    — topology, names, identities, declared callable semantics — plus the
    shape and dtype of every grid's nodes under `flat_params`. Fixed parameters
    and the nodes a grid declares enter through the structure digest, since they
    can shape grids, topology and static choices. Solve-time parameter values are
    traced inputs of every program and are excluded, and so are the grid nodes
    they supply or determine: two parameter vectors of one model lower to
    byte-identical programs, so they share this digest and the executables
    keyed on it.
    """
    structure_digest, support = _structure_and_support(
        ages=ages,
        regimes=regimes,
        user_regimes=user_regimes,
        laws=laws,
        regime_names_to_ids=regime_names_to_ids,
        flat_params=flat_params,
        structure=structure,
        process_grid_resolver=process_grid_resolver,
    )
    return _semantic_fingerprint(
        (
            ("pylcm-model-programs", 2),
            structure_digest,
            jax.tree.map(_array_shape_signature, support),
        )
    )


def _structure_and_support(
    *,
    ages: TimeAxis,
    regimes: frozendict[RegimeName, Regime],
    user_regimes: UserRegimesMapping,
    laws: RegimeLaws,
    regime_names_to_ids: RegimeNamesToIds,
    flat_params: FlatParams,
    structure: str | None,
    process_grid_resolver: ProcessGridResolver | None,
) -> tuple[str, frozendict[RegimeName, _GridSupport]]:
    """Return the structure digest and every regime's grid nodes."""
    structure_digest = structure
    if structure_digest is None:
        structure_digest = fingerprint_model_structure(
            ages=ages,
            regimes=regimes,
            user_regimes=user_regimes,
            laws=laws,
            regime_names_to_ids=regime_names_to_ids,
        ).digest
    return structure_digest, frozendict(
        {
            name: _grid_support(
                regime=regime,
                regime_params=regime_kernel_params(
                    flat_params=flat_params, regime_name=name
                ),
                process_grid_resolver=process_grid_resolver,
            )
            for name, regime in regimes.items()
        }
    )


def _array_shape_signature(value: Array | HostArray) -> tuple[tuple[int, ...], str]:
    """Return the shape and dtype of one grid's nodes, never the nodes."""
    return (tuple(value.shape), _dtype_code(np.dtype(value.dtype)))


@dataclasses.dataclass(frozen=True, kw_only=True)
class SealedBinding:
    """One name a sealed callable reads, and the object it was bound to at build.

    A binding is either a global (`namespace` is the function's globals) or a
    closure cell (`cell` is the cell). The captured `value` is held strongly so
    the identity comparison can never be fooled by a recycled object id.
    """

    owner: str
    """Qualified name of the function that reads the binding."""
    name: str
    """The name as the function's code reads it."""
    namespace: dict[str, _Reachable] | None  # noqa: IMM001 - Python: the function's live `__globals__`, re-read to detect a rebound name
    """The globals mapping holding the binding, for a global reference."""
    cell: types.CellType | None
    """The closure cell holding the binding, for a free variable."""
    value: _Reachable
    """The object the name was bound to when the model was built."""

    def has_moved(self) -> bool:
        """Whether the name is now bound to a different object than at build."""
        if self.cell is not None:
            try:
                current = self.cell.cell_contents
            except ValueError:
                return True
            return current is not self.value
        namespace = cast("dict[str, _Reachable]", self.namespace)
        return namespace.get(self.name, _MISSING) is not self.value


class _Missing(Enum):
    """Marks a name or attribute absent from the namespace it is looked up in."""

    MISSING = auto()


_MISSING: Final = _Missing.MISSING


@dataclasses.dataclass(frozen=True, kw_only=True)
class ModelStructureFingerprint:
    """A model's structure digest and the bindings the walk read to compute it."""

    digest: str
    bindings: tuple[SealedBinding, ...]
    """Every global and closure binding read, once each, in the order read."""


def _clock_record(
    ages: TimeAxis,
) -> tuple[UserAge | str | tuple[UserAge | str, ...] | Stages, ...]:
    """Return the clock's identity: its coordinates and, in a staged model, stages."""
    record = (
        tuple(ages.exact_values)
        if coordinate_kind(ages) == "age"
        else ("period", step_count(ages))
    )
    if isinstance(ages, ModelTime) and ages.stages:
        return (record, ages.stages)
    return record


def fingerprint_model_declarations(
    *,
    ages: TimeAxis,
    user_regimes: UserRegimesMapping,
    laws: RegimeLaws,
    regime_names_to_ids: RegimeNamesToIds,
    fixed_params: FlatParams,
) -> str:
    """Separate genuine declaration identity from call-shaped canonical programs.

    Reuse the original user-declaration projection and semantic encoder. Actual
    runtime values and schemas do not reach this declaration-only record.
    """
    return _semantic_fingerprint(
        (
            ("pylcm-model-declarations", 1),
            _clock_record(ages),
            {name: int(code) for name, code in regime_names_to_ids.items()},
            {
                name: _project_user_regime_declaration(regime=regime, law=laws[name])
                for name, regime in user_regimes.items()
            },
            fixed_params,
        )
    )


def fingerprint_model_structure(
    *,
    ages: TimeAxis,
    regimes: frozendict[RegimeName, Regime],
    user_regimes: UserRegimesMapping,
    laws: RegimeLaws,
    regime_names_to_ids: RegimeNamesToIds,
    array_recorder: Callable[[Array], None] | None = None,
    shock_groups: frozendict[ShockGroupName, ShockGroup] = frozendict({}),
    shock_fixed_params: UserParams = frozendict({}),
) -> ModelStructureFingerprint:
    """Hash the mathematical facts a model fixes at build.

    No parameter vector reaches this record: it carries period and regime
    topology (the solved and the visited periods of every regime, but not the
    declared starts that produced them), state and action names, members,
    solver and replay identities, artifact descriptors, per-period state axes, the user
    declaration's callable semantics, and the regimes' own fixed parameters.
    Concrete grid support and canonical solution parameters belong to
    `fingerprint_model`, which reads them from the parameter vector.

    The result also carries every global and closure binding the walk read, so
    the caller can later detect a rebinding that would make the digest describe
    code the model no longer runs.
    """
    projected_fixed_params = project_solution_params(
        flat_params=frozendict(
            {name: regime.resolved_fixed_params for name, regime in regimes.items()}
        ),
        regimes=regimes,
    )
    record = (
        ("pylcm-model-structure", 9),
        _clock_record(ages),
        {name: int(regime_id) for name, regime_id in regime_names_to_ids.items()},
        {
            name: {
                "active_periods": regime.active_periods,
                "visited_periods": tuple(
                    period
                    for period, visited in enumerate(
                        regime.simulation.reachability.active_regimes_by_period
                    )
                    if name in visited
                ),
                "state_names": regime.solution.state_names,
                "action_names": regime.solution.action_names,
                "members": regime.members,
                "solver_identity": user_regimes[name].solver.identity,
                "replay_identity": (
                    None
                    if regime.simulation.external_replay_route is None
                    else regime.simulation.external_replay_route.identity
                ),
                "artifact_descriptors": {
                    key: authority.descriptor
                    for key, authority in regime.solution.artifact_authorities.items()
                },
                **(
                    {
                        "dated_continuation_custody": _dated_continuation_identity(
                            spec=spec
                        )
                    }
                    if (spec := regime.solution.continuation_spec) is not None
                    and spec.templates_by_period
                    else {}
                ),
                **(
                    {
                        "query_authority": _query_semantic_descriptor(
                            regime.solution.query_authority
                        ),
                    }
                    if regime.solution.query_authority is not None
                    else {}
                ),
                "period_state_axes": regime.solution.period_state_axes,
                **(
                    {
                        "current_iid_support": {
                            period: (
                                tuple(
                                    (
                                        group_name,
                                        nodes,
                                        _ordered_laws(group=binding.group),
                                        binding.state_inputs,
                                        binding.state_domains,
                                        binding.functions,
                                    )
                                    for group_name, binding, nodes in plan.bindings
                                ),
                                plan.indices,
                            )
                            for period, plan in (
                                regime.solution.current_iid_plans.items()
                            )
                            if plan is not None
                        }
                    }
                    if regime.solution.current_iid_plans
                    else {}
                ),
                **(
                    {
                        "finite_policy_query_authority": _query_semantic_descriptor(
                            regime.simulation.egm_policy_read.finite_query_authority
                        )
                    }
                    if isinstance(regime.simulation.egm_policy_read, NNBEGMPolicyRead)
                    and regime.simulation.egm_policy_read.finite_query_authority
                    is not None
                    else {}
                ),
                # ``Phased`` is projected to its solve member by the semantic
                # hasher. The declaration retains user-level function bodies,
                # defaults, closures and globals instead of relying on compiled
                # wrapper identity.
                "declaration": _project_user_regime_declaration(
                    regime=user_regimes[name], law=laws[name]
                ),
                "fixed_params": projected_fixed_params[name],
            }
            for name, regime in regimes.items()
        },
    )
    hasher = _SemanticHasher(array_recorder=array_recorder)
    try:
        hasher.visit(value=record)
    except (TypeError, ValueError) as error:
        places = _places_of_failure(
            error=error, regimes=regimes, user_regimes=user_regimes, laws=laws
        )
        if not places:
            raise
        raise TypeError(f"In {'; '.join(places)}: {error}") from error
    if shock_groups:
        hasher.visit(
            value=(
                "current-iid-registry",
                1,
                {
                    name: (
                        _ordered_laws(group=group),
                        group.nodes,
                        _correlation_record(group.correlation),
                        group._correlation_support,  # noqa: SLF001 - identity retains the prepared rank support
                    )
                    for name, group in shock_groups.items()
                },
            )
        )
    if shock_fixed_params:
        hasher.visit(value=("current-iid-fixed-params", 1, shock_fixed_params))
    return ModelStructureFingerprint(
        digest=hasher.hexdigest(), bindings=hasher.bindings
    )


def _dated_continuation_identity(*, spec: ContinuationSpec) -> _Reachable:
    """Seal dated schemas and origin owners without hashing numeric placeholders."""
    return (
        (spec.artifact_key.type_id, spec.artifact_key.schema_version),
        tuple(
            (
                period,
                str(jax.tree.structure(template)),
                tuple(
                    (tuple(leaf.shape), str(leaf.dtype))
                    for leaf in jax.tree.leaves(template)
                ),
            )
            for period, template in sorted(spec.templates_by_period.items())
        ),
        # Serialised into the digest: the alias pairs in a canonical order.
        tuple(
            sorted(
                (
                    (
                        _continuation_origin_identity(alias),
                        _continuation_origin_identity(origin),
                    )
                    for alias, origin in spec.stored_value_aliases().items()  # noqa: MOR002 - canonical serialization of named alias pairs
                ),
                key=_semantic_sort_key,
            )
        ),
    )


def _continuation_origin_identity(
    artifact: ValueArtifactAddress,
) -> tuple[_Reachable, ...]:
    """Serialize canonical artifact enums by their declared stable values."""
    return (
        artifact.kind.value,
        artifact.period,
        artifact.regime,
        artifact.target_regime,
        None
        if artifact.artifact_key is None
        else (
            artifact.artifact_key.type_id,
            artifact.artifact_key.schema_version,
        ),
        artifact.leaf_path,
    )


def _query_semantic_descriptor(spec: EGMQuerySpec) -> EGMQuerySpec:
    """Seal static query meaning; declaration and parameter walks seal code/data."""
    return dataclasses.replace(
        spec,
        bound=dataclasses.replace(spec.bound, dependency_identity=()),
        evaluator_identity=(),
    )


# One regime's grid nodes: `states`, `discrete_actions` and `continuous_actions`.
type _GridSupport = frozendict[
    str,
    frozendict[StateName, ContinuousState | DiscreteState]
    | frozendict[ActionName, DiscreteAction]
    | frozendict[ActionName, ContinuousAction],
]


def _grid_support(
    *,
    regime: Regime,
    regime_params: FlatRegimeParams,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> _GridSupport:
    """Return one regime's concrete support under a canonical parameter vector."""
    state_action_space = regime.solution.state_action_space(
        regime_params=regime_params,
        process_grid_resolver=process_grid_resolver,
    )
    return frozendict(
        {
            "states": state_action_space.states,
            "discrete_actions": state_action_space.discrete_actions,
            "continuous_actions": state_action_space.continuous_actions,
        }
    )


# Regime slots whose simulate-phase truth a stored solution is independent of.
_TRANSITION_SLOTS = frozenset({"state_transitions", "transition"})


def _places_of_failure(
    *,
    error: Exception,
    regimes: frozendict[RegimeName, Regime],
    user_regimes: UserRegimesMapping,
    laws: RegimeLaws,
) -> tuple[str, ...]:
    """Name the regime entries in which a function stops with the same error."""
    places: tuple[str, ...] = ()
    for regime_name in in_message_order(regimes):
        fields = _semantic_regime_fields(
            regime=user_regimes[regime_name], law=laws[regime_name]
        )
        for slot in in_message_order(fields):
            value = fields[slot]
            entries = (
                tuple(
                    (f"`{slot}` entry {name!r}", value[name])
                    for name in in_message_order(frozenset(value))
                )
                if isinstance(value, Mapping)
                else ((f"`{slot}`", value),)
            )
            for label, entry in entries:
                if _walk_meets_error(value=entry, error=error):
                    places = (*places, f"regime {regime_name!r}, {label}")
    return places


def _walk_meets_error(*, value: _Reachable, error: Exception) -> bool:
    """Whether the walk of `value` or of one of its parts stops with `error`.

    A walk stops at its first error, so another function of the same entry can
    hide the one that is looked for.
    """
    try:
        _SemanticHasher().visit(value=value)
    except (TypeError, ValueError) as own_error:
        if str(own_error) == str(error):
            return True
    else:
        return False
    if type(value) is Phased:
        parts = (value.solve, value.simulate)
    elif isinstance(value, Mapping):
        parts = tuple(value[name] for name in in_message_order(frozenset(value)))
    else:
        return False
    return any(_walk_meets_error(value=part, error=error) for part in parts)


def _project_user_regime_declaration(
    *,
    regime: FinalizedUserRegime,
    law: RegimeLaw,
) -> frozendict[str, str | frozendict[str, _Reachable]]:
    """Return the type of the regime with its and its law's semantic fields."""
    declaration_type = type(regime)
    return frozendict(
        {
            "type": f"{declaration_type.__module__}.{declaration_type.__qualname__}",
            "fields": _semantic_regime_fields(regime=regime, law=law),
        }
    )


def _semantic_regime_fields(
    *,
    regime: FinalizedUserRegime,
    law: RegimeLaw,
) -> frozendict[str, _Reachable]:
    """Return the semantic dataclass fields of the regime and its law.

    The regime's law joins its fields as `transition` and `gated_edges`, read as
    declared without interpreting them.

    A stored policy is priced against the solve-phase laws of motion and regime
    transition; the realized path after the action is chosen does not change
    it. The transition slots are therefore projected to their solve members.
    Every other slot keeps both phases: a simulate-phase utility, constraint,
    aggregator, or carried-state grid changes what the solution is replayed
    with, so two models that differ there are different models.
    """
    all_fields = (
        *(
            (declaration.name, getattr(regime, declaration.name))
            for declaration in dataclasses.fields(regime)
        ),
        *_DURABLE_EMPTY_REGIME_FIELDS,
        *(
            (declaration.name, getattr(law, declaration.name))
            for declaration in dataclasses.fields(law)
        ),
    )
    return frozendict(
        {
            name: (
                _project_transition_slot_to_solve(value)
                if name in _TRANSITION_SLOTS
                else value
            )
            for name, value in all_fields
            if name != "description"
            # An empty reporting declaration adds no semantic facts to
            # the pre-existing feature-free model identity.
            and not (name in {"output_only_functions", "shocks"} and value == ())
        }
    )


def _project_transition_slot_to_solve(value: _Reachable) -> _Reachable:
    """Keep only the solve member of a `Phased` transition declaration.

    `Phased` is outermost-only in a transition slot: the slot value itself, or
    one entry of a per-state mapping, never a cell of a per-target mapping.
    """
    if type(value) is Phased:
        return value.solve
    if isinstance(value, Mapping):
        return frozendict(
            {
                name: (law.solve if type(law) is Phased else law)
                for name, law in value.items()
            }
        )
    return value


def _dtype_code(dtype: np.dtype) -> str:
    """Refuse records whose string code omits the names and layout of fields."""
    base = dtype
    while base.subdtype is not None:
        base = base.subdtype[0]
    if base.fields is not None:
        msg = (
            "Cannot fingerprint a structured NumPy dtype. Use field names as "
            "keys and store each field in a separate numeric array."
        )
        raise TypeError(msg)
    return dtype.str


def _semantic_fingerprint(value: _Reachable) -> str:
    """Return a durable digest for one nested semantic value.

    This private entry point also keeps the collision-focused tests small: they
    can exercise the serializer without constructing or solving a model.
    """
    hasher = _SemanticHasher()
    hasher.visit(value=value)
    return hasher.hexdigest()


def _function_annotations(
    function: types.FunctionType,
) -> dict[str, _Annotation]:  # noqa: IMM001 - Python: a function's `__annotations__` mapping
    """Read annotations, resolving forward references beartype cached as errors.

    The beartype claw evaluates annotations at definition time and re-raises the
    `NameError` of a reference defined later in the module; the same references
    resolve now.
    """
    try:
        return function.__annotations__
    except NameError:
        return annotationlib.get_annotations(
            function, format=annotationlib.Format.FORWARDREF
        )


type _DigestEvent = tuple[str, bytes] | SealedBinding | Array


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Entries:
    """Identities and bound methods a visit in progress entered or replayed."""

    identities: frozenset[tuple[int, bool]]
    bound_methods: frozenset[tuple[int, int]]


class _BackReference(Enum):
    """A back-reference emitted inside the visits in progress."""

    EMITTED = auto()


@dataclasses.dataclass(frozen=True, kw_only=True)
class _LogNode:
    """One event of the visits in progress, linked to the event before it."""

    event: _DigestEvent | _Entries | _BackReference
    previous: _VisitLog


# The events of the function visits in progress, newest first; None when empty.
type _VisitLog = _LogNode | None


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FunctionVisit:
    """The exact output of one completed, site-independent visit of a function.

    `events` holds, in order, each digest frame as `(label, payload)`, each
    reported `SealedBinding` and each reported array. `entered` holds the
    identities the visit walked, so a replay is refused where one of them is
    active and a full walk would emit a back-reference instead.
    """

    function: types.FunctionType
    events: tuple[_DigestEvent, ...]
    entered: frozenset[tuple[int, bool]]
    entered_bound_methods: frozenset[tuple[int, int]]


class _FunctionFingerprintError(TypeError):
    """The walk of a function met something it cannot hash; names the function."""

    def __init__(self, *, error: TypeError, function: types.FunctionType) -> None:
        super().__init__(
            f"{error} This happened in the function "
            f"{function.__module__}.{function.__qualname__}."
        )


class _IdentityMemberError(TypeError):
    """A set the fingerprint walks holds a member that compares by identity."""

    def __init__(
        self, *, member_type: type[_Reachable], owner: str | None = None
    ) -> None:
        self.member_type = member_type
        self.owner = owner
        type_name = f"{member_type.__module__}.{member_type.__qualname__}"
        where = "A set" if owner is None else f"{owner} captures a set that"
        super().__init__(
            f"{where} holds a member of type {type_name}, which compares by "
            "identity: two sets of equal-valued members can differ, and their "
            "iteration order is fixed by no value. Capture a tuple instead."
        )


def _identity_compared_type(value: _Reachable) -> type[_Reachable] | None:
    """Return the type of the first part of `value` that compares by identity.

    A part compares by value when two equal parts give one fingerprint: `None`,
    an enum member (a singleton), a tuple, frozenset or frozendict of such parts,
    a dataclass whose generated `__eq__` compares its fields (each such a part),
    and any other object whose type defines its own `__eq__` (numbers, strings,
    bytes). A part whose `__eq__` is `object.__eq__` compares by identity:
    functions, classes, `Phased` and other `eq=False` dataclasses, plain
    objects.
    """
    if value is None or isinstance(value, Enum):
        return None
    if isinstance(value, tuple | frozenset) and type(value) in (tuple, frozenset):
        parts: tuple[_Reachable, ...] = tuple(value)
    elif isinstance(value, frozendict) and type(value) is frozendict:
        parts = tuple(part for item in value.items() for part in item)  # noqa: MOR002 - any part that compares by identity refuses; the order only picks the type the message names
    elif type(value).__eq__ is object.__eq__:
        return type(value)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        parts = tuple(
            getattr(value, field.name)
            for field in dataclasses.fields(value)
            if field.compare
        )
    else:
        return None
    return next(
        (found for part in parts if (found := _identity_compared_type(part))),
        None,
    )


class _SemanticHasher:
    """Length-framed serializer feeding a SHA-256 digest.

    A function reached many times in one model (an output adapter wraps every
    user function, for example) is walked once: later visits replay the frames
    and recorder calls of the first, so the digest is the one a full walk gives.
    A visit that emitted a back-reference depends on where it was reached and
    is never replayed. A function always projects its own bindings as executable
    values, independent of how the visitor reached the function.
    """

    def __init__(
        self,
        *,
        array_recorder: Callable[[Array], None] | None = None,
    ) -> None:
        self._digest = hashlib.sha256()
        # A keyed visit cannot stand in for an executable one. A receiver can
        # store its own bound method in the namespace that method iterates.
        # The identities and bound methods on the walk's path, each with its
        # depth; replaced as each visit enters and leaves.
        self._active: frozendict[tuple[int, bool], int] = frozendict()
        self._active_bound_methods: frozendict[tuple[int, int], int] = frozendict()
        # The bindings read so far, once per (container, name). A model's
        # callables read a few hundred distinct globals and cells, so each new one
        # rebuilds both at little cost.
        self._bindings: tuple[SealedBinding, ...] = ()
        self._binding_keys: frozenset[tuple[int, str]] = frozenset()
        self._array_recorder = array_recorder
        # The events of the function visits in progress, newest first, linked
        # back to the oldest; where each open visit's events start; and the
        # completed replayable visits by function identity and guard mode.
        self._log: _VisitLog = None
        self._open_visits: tuple[_VisitLog, ...] = ()
        self._function_visits: frozendict[tuple[int, bool], _FunctionVisit] = (
            frozendict()
        )

    def hexdigest(self) -> str:
        return self._digest.hexdigest()

    def _push(self, event: _DigestEvent | _Entries | _BackReference) -> None:
        """Link one event onto the log while a function visit is in progress."""
        if self._open_visits:
            self._log = _LogNode(event=event, previous=self._log)  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping

    def _record_binding(
        self,
        *,
        owner: types.FunctionType,
        name: str,
        value: _Reachable,
        namespace: dict[str, _Reachable] | None = None,  # noqa: IMM001 - Python: the function's live `__globals__` a binding records
        cell: types.CellType | None = None,
    ) -> None:
        """Record one read binding."""
        binding = SealedBinding(
            owner=f"{owner.__module__}.{owner.__qualname__}",
            name=name,
            namespace=namespace,
            cell=cell,
            value=value,
        )
        self._push(binding)
        self._keep_binding(binding)

    @property
    def bindings(self) -> tuple[SealedBinding, ...]:
        """Every binding read so far, once each, in the order read."""
        return self._bindings

    def _keep_binding(self, binding: SealedBinding) -> None:
        container = binding.cell if binding.cell is not None else binding.namespace
        key = (id(container), binding.name)
        if key not in self._binding_keys:
            self._binding_keys |= {key}  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping
            self._bindings = (*self._bindings, binding)  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping

    def frame(self, *, label: str, payload: bytes = b"") -> None:
        self._push((label, payload))
        for part in (label.encode(), payload):
            self._digest.update(len(part).to_bytes(8, byteorder="big"))
            self._digest.update(part)

    def _back_reference(self, *, label: str, payload: bytes) -> None:
        """Emit a back-reference; the visits in progress depend on their site."""
        self._push(_BackReference.EMITTED)
        self.frame(label=label, payload=payload)

    def _enter(self, identity: tuple[int, bool]) -> None:
        self._active = self._active | {identity: len(self._active)}  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping
        self._push(
            _Entries(identities=frozenset({identity}), bound_methods=frozenset())
        )

    def _enter_bound_method(self, identity: tuple[int, int]) -> None:
        self._active_bound_methods = self._active_bound_methods | {  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping
            identity: len(self._active_bound_methods)
        }
        self._push(
            _Entries(identities=frozenset(), bound_methods=frozenset({identity}))
        )

    def _record_array(self, value: Array) -> None:
        if self._array_recorder is None:
            return
        self._push(value)
        self._array_recorder(value)

    def visit(
        self,
        *,
        value: _Reachable,
        _ignore_beartype_guards: bool = False,
        executable: bool = False,
    ) -> None:
        if (
            not isinstance(value, types.FunctionType)
            or (id(value), False) in self._active
        ):
            self._visit_value(
                value=value,
                _ignore_beartype_guards=_ignore_beartype_guards,
                executable=executable,
            )
            return
        key = (id(value), _ignore_beartype_guards)
        done = self._function_visits.get(key)
        if (
            done is not None
            and done.function is value
            and done.entered.isdisjoint(self._active)
            and done.entered_bound_methods.isdisjoint(self._active_bound_methods)
        ):
            self._replay(done)
            return
        start = self._log
        self._open_visits = (*self._open_visits, start)  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping
        try:
            self._visit_value(
                value=value, _ignore_beartype_guards=_ignore_beartype_guards
            )
        finally:
            self._open_visits = self._open_visits[:-1]  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping
        completed = self._completed_visit(function=value, start=start)
        if completed is not None:
            self._function_visits = self._function_visits | {key: completed}  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping
        if not self._open_visits:
            self._log = None  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping

    def _completed_visit(
        self, *, function: types.FunctionType, start: _VisitLog
    ) -> _FunctionVisit | None:
        """Read the visit whose events follow `start`; None if it is site-dependent.

        Its events include those of the visits it enclosed and replayed, so what
        it entered is what they entered too, and one back-reference in any of them
        makes it site-dependent.
        """
        events: list[_DigestEvent] = []
        identities: list[frozenset[tuple[int, bool]]] = []
        bound_methods: list[frozenset[tuple[int, int]]] = []
        node = self._log
        while node is not start:
            if node is None:
                msg = "A function visit's start is not on the visit log."
                raise RuntimeError(msg)
            event = node.event
            if event is _BackReference.EMITTED:
                return None
            if isinstance(event, _Entries):
                identities.append(event.identities)
                bound_methods.append(event.bound_methods)
            else:
                events.append(event)
            node = node.previous
        return _FunctionVisit(
            function=function,
            events=tuple(reversed(events)),
            entered=frozenset().union(*identities),
            entered_bound_methods=frozenset().union(*bound_methods),
        )

    def _replay(self, done: _FunctionVisit) -> None:
        """Repeat a completed visit's frames and recorder calls, in order."""
        self._push(
            _Entries(identities=done.entered, bound_methods=done.entered_bound_methods)
        )
        for event in done.events:
            if isinstance(event, tuple):
                label, payload = event
                self.frame(label=label, payload=payload)
            elif isinstance(event, SealedBinding):
                self._push(event)
                self._keep_binding(event)
            else:
                self._record_array(event)

    def _visit_value(  # noqa: C901, PLR0911, PLR0912, PLR0915
        self,
        *,
        value: _Reachable,
        _ignore_beartype_guards: bool = False,
        executable: bool = False,
        bound: bool = False,
    ) -> None:
        # A first-class namespace accessor can escape via a partial, closure,
        # container or default and be applied to an arbitrary function later.
        if value is _BUILTIN_VARS or value is _BUILTIN_GETATTR:
            raise TypeError("Unsupported durable callback namespace accessor.")
        if value is Ellipsis:
            self.frame(label="ellipsis")
            return
        if value is _DATACLASSES_MISSING:
            self.frame(label="dataclasses-missing")
            return
        if (marker_name := _dataclasses_field_marker_name(value)) is not None:
            self.frame(label="dataclasses-field-marker", payload=marker_name.encode())
            return
        if value is None or _has_exact_type(
            value=value, candidates=(bool, int, float, str, bytes)
        ):
            self.frame(label=type(value).__name__, payload=repr(value).encode())
            return
        if value is _beartype_decorator:
            self.frame(label="transparent-beartype-decorator")
            return
        if type(value) is slice:
            semantic_slice = cast("slice", value)
            self.frame(label="slice-start")
            self.visit(
                value=(semantic_slice.start, semantic_slice.stop, semantic_slice.step),
                executable=executable,
            )
            self.frame(label="slice-end")
            return
        if type(value) is typing.TypeAliasType:
            self.frame(label="type-alias")
            self._visit_annotation(value)
            return
        if type(value) is types.UnionType:
            # Stored adapter signatures also expose unions as semantic fields.
            self.frame(label="union-annotation")
            self._visit_annotation(value)
            return
        if isinstance(value, Fraction):
            if type(value) is not Fraction:
                msg = (
                    "Cannot durably fingerprint Fraction subclass semantic value "
                    f"{type(value).__module__}.{type(value).__qualname__}."
                )
                raise TypeError(msg)
            self.frame(
                label="Fraction",
                payload=f"{value.numerator}/{value.denominator}".encode(),
            )
            return
        if isinstance(value, Enum):
            if not _has_exact_type(
                value=value, candidates=_TRUSTED_DECLARATIVE_ENUM_TYPES
            ):
                msg = (
                    "Cannot durably fingerprint custom Enum semantic value "
                    f"{type(value).__module__}.{type(value).__qualname__}."
                )
                raise TypeError(msg)
            self.frame(
                label="Enum",
                payload=(
                    f"{type(value).__module__}.{type(value).__qualname__}:"
                    f"{value.value!r}"
                ).encode(),
            )
            return
        if isinstance(value, np.dtype):
            self.frame(label="dtype", payload=_dtype_code(value).encode())
            return
        is_exact_numpy_value = type(value) is np.ndarray or _has_exact_type(
            value=value, candidates=_NUMPY_SCALAR_TYPES
        )
        if isinstance(value, Array) or is_exact_numpy_value:
            if isinstance(value, Array):
                self._record_array(value)
            # The shape frame records the rank and shape the declaration actually
            # holds: a 0-d array is a different mathematical object from a
            # length-one vector even though their bytes agree. Memory order is
            # storage, not identity, and ``tobytes(order="C")`` serializes any
            # layout, so no contiguity normalization happens before framing.
            array = np.asarray(value)
            if array.dtype.hasobject:
                msg = "Object arrays cannot enter a durable model fingerprint."
                raise TypeError(msg)
            self.frame(
                label="array-shape", payload=json.dumps(list(array.shape)).encode()
            )
            self.frame(label="array-dtype", payload=_dtype_code(array.dtype).encode())
            self.frame(label="array-bytes", payload=array.tobytes(order="C"))
            return
        if isinstance(value, np.ndarray | np.generic):
            msg = (
                "Cannot durably fingerprint NumPy protocol subclass semantic value "
                f"{type(value).__module__}.{type(value).__qualname__}."
            )
            raise TypeError(msg)
        if value is _INSPECT_SIGNATURE_FUNCTION:
            if _INSPECT_SIGNATURE_FUNCTION.__code__ is not _INSPECT_SIGNATURE_CODE:
                msg = (
                    "Cannot durably fingerprint inspect.signature after its "
                    "captured code identity changed."
                )
                raise TypeError(msg)
            self.frame(label="inspect-signature-python-seal")
            self.visit(value=_PYTHON_IMPLEMENTATION_SEAL)
            return
        if (seal := _dependency_seal(value)) is not None:
            self.frame(label="dependency", payload=seal.encode())
            return
        if (seal := _jax_wrapper_seal(value)) is not None:
            # A jax transformation of a model function: jax's code is sealed by
            # its version, and only the public `__wrapped__` leads back to the
            # model. Its arguments, such as `in_axes`, live in jax's closures and
            # are not walked.
            self.frame(label="jax-wrapper", payload=seal.encode())
            wrapped = vars(value).get("__wrapped__")
            if wrapped is not None:
                self.visit(value=wrapped)
            return
        if self._visit_native_numeric_callable(value):
            return
        if _is_native_numeric_type(value) and isinstance(value, type):
            self._visit_native_numeric_type(value)
            return

        # Only actual bound methods may delegate their first argument to
        # receiver analysis. An unbound use of the same code must prove its
        # own observations even inside an active method visit.
        identity = (
            id(value),
            bound if isinstance(value, types.FunctionType) else executable,
        )
        if identity in self._active:
            self._back_reference(
                label="cycle-backreference",
                payload=(
                    f"{self._active[identity]}:"
                    f"{type(value).__module__}.{type(value).__qualname__}"
                ).encode(),
            )
            return
        # The anchor is its deterministic depth in the current traversal, never
        # the process-local object id. Tracking functions and classes as well as
        # containers is necessary because a helper method may refer back to the
        # class attribute through which it was reached.
        self._enter(identity)
        try:
            if isinstance(value, types.ModuleType):
                msg = (
                    "Cannot durably fingerprint direct module dependency "
                    f"{value.__name__}; reference a statically inspectable module "
                    "attribute instead."
                )
                raise TypeError(msg)
            if isinstance(value, DiscreteGrid):
                if type(value) is not DiscreteGrid:
                    msg = (
                        "Cannot durably fingerprint DiscreteGrid subclass semantic "
                        f"value {type(value).__module__}.{type(value).__qualname__}."
                    )
                    raise TypeError(msg)
                self.frame(
                    label="DiscreteGrid-start",
                    payload=f"{type(value).__module__}.{type(value).__qualname__}".encode(),
                )
                self.visit(value=value.categories)
                self.visit(value=value.codes)
                self.visit(value=value.ordered)
                if value.values is not None:
                    # Labels alone omit the precision the floats are stored at.
                    self.frame(label="DiscreteGrid-values")
                    self.visit(value=value.values_to_jax())
                    self.visit(value=value.tolerance)
                self.frame(label="DiscreteGrid-end")
                return
            if type(value) is DiscreteShock:
                # A categorical law consumes the validated category code/label
                # declaration, rather than arbitrary behavior of its class.
                self.frame(label="DiscreteShock-start")
                self.visit(value=DiscreteGrid(category_class=value.categories))
                self.visit(value=value.probs)
                self.frame(label="DiscreteShock-end")
                return
            if isinstance(value, Phased):
                if type(value) is not Phased:
                    msg = (
                        "Cannot durably fingerprint Phased subclass semantic value "
                        f"{type(value).__module__}.{type(value).__qualname__}."
                    )
                    raise TypeError(msg)
                # Both members bind: a simulate-phase decision primitive changes
                # what a stored solution is replayed with. Only the transition
                # slots are exempt from simulate truth, and the regime
                # declaration projects those before they reach the hasher.
                self.frame(label="Phased-solve-start")
                self.visit(value=value.solve, executable=executable)
                self.frame(label="Phased-solve-end")
                self.frame(label="Phased-simulate-start")
                self.visit(value=value.simulate, executable=executable)
                self.frame(label="Phased-simulate-end")
                return
            if isinstance(value, Decoupled):
                if type(value) is not Decoupled:
                    msg = (
                        "Cannot durably fingerprint Decoupled subclass semantic "
                        f"value {type(value).__module__}.{type(value).__qualname__}."
                    )
                    raise TypeError(msg)
                self.frame(label="Decoupled-objective-start")
                self.visit(value=value.objective, executable=executable)
                self.frame(label="Decoupled-objective-end")
                self.frame(label="Decoupled-value-start")
                self.visit(value=value.value, executable=executable)
                self.frame(label="Decoupled-value-end")
                return
            if isinstance(value, types.CodeType):
                self._visit_code(value)
                return
            if isinstance(value, type):
                if not _is_closed_direct_type(value):
                    msg = (
                        "Cannot durably fingerprint direct class dependency "
                        f"{value.__module__}.{value.__qualname__}."
                    )
                    raise TypeError(msg)
                self._visit_type(value)
                return
            if isinstance(value, Mapping):
                if not _has_exact_type(
                    value=value, candidates=(dict, frozendict, _CLASS_NAMESPACE_TYPE)
                ):
                    msg = (
                        "Cannot durably fingerprint custom Mapping semantic value "
                        f"{type(value).__module__}.{type(value).__qualname__}."
                    )
                    raise TypeError(msg)
                # Keyed declaration records keep their canonical projection.
                # A callback can inspect both the mapping kind and iteration order.
                if executable:
                    self.frame(
                        label="executable-mapping-kind",
                        payload=type(value).__name__.encode(),
                    )
                self.frame(label="mapping-start", payload=str(len(value)).encode())
                keys = value if executable else sorted(value, key=_semantic_sort_key)
                for key in keys:
                    self.visit(value=key, executable=executable)
                    self.visit(value=value[key], executable=executable)
                self.frame(label="mapping-end")
                return
            if _has_exact_type(
                value=value, candidates=(tuple, list, frozenset, set)
            ) and isinstance(value, tuple | list | frozenset | set):
                # Members sort by the digest of what is emitted for them, in the
                # same context, so an equal set gives one digest in every walk.
                # That holds only for members that compare by value.
                if isinstance(value, frozenset | set):
                    member_type = next(
                        (
                            found
                            for member in value
                            if (found := _identity_compared_type(member))
                        ),
                        None,
                    )
                    if member_type is not None:
                        raise _IdentityMemberError(member_type=member_type)
                children = (
                    sorted(
                        value,
                        key=_executable_sort_key if executable else _semantic_sort_key,
                    )
                    if isinstance(value, frozenset | set)
                    else value
                )
                self.frame(
                    label=type(value).__name__ + "-start",
                    payload=str(len(value)).encode(),
                )
                for child in children:
                    self.visit(value=child, executable=executable)
                self.frame(label=type(value).__name__ + "-end")
                return
            if isinstance(value, functools.partial):
                self._validate_partial_arguments(value)
                self.frame(label="partial-start")
                self.visit(value=value.func)
                self.visit(value=value.args, executable=True)
                self.visit(value=value.keywords, executable=True)
                self._visit_callback_attributes(value.__dict__)
                self.frame(label="partial-end")
                return
            if inspect.ismethod(value):
                self._visit_referenced_bound_method(value)
                return
            if inspect.isfunction(value):
                try:
                    self._visit_function(
                        function=value,
                        ignore_beartype_guards=_ignore_beartype_guards,
                        bound=bound,
                    )
                except _FunctionFingerprintError, _IdentityMemberError:
                    # The innermost function is named already.
                    raise
                except TypeError as error:
                    raise _FunctionFingerprintError(
                        error=error, function=value
                    ) from error
                return
            if inspect.isbuiltin(value):
                self.frame(
                    label="builtin",
                    payload=(
                        f"{getattr(value, '__module__', '')}."
                        f"{getattr(value, '__qualname__', value.__name__)}"
                    ).encode(),
                )
                owner = getattr(value, "__self__", None)
                if owner is not None and not isinstance(owner, types.ModuleType):
                    self.visit(value=owner, executable=True)
                return
            if _is_solver_instance(value):
                self._visit_solver(value)
                return
            if self._visit_certainty_equivalent(value):
                return
            if dataclasses.is_dataclass(value) and not isinstance(value, type):
                self._visit_dataclass(value=value, executable=executable)
                return
            if callable(value):
                self._visit_callable_object(value=value, executable=executable)
                return
            state = _instance_namespace(value)
            slots = _slot_state(value)
            if state or slots:
                self.frame(
                    label="object-state-start",
                    payload=f"{type(value).__module__}.{type(value).__qualname__}".encode(),
                )
                if executable and state:
                    self.visit(value=state, executable=True)
                else:
                    self._visit_named_state(state=state or {}, executable=executable)
                self._visit_named_state(state=slots, executable=executable)
                self.frame(label="object-state-end")
                return
            msg = (
                "Cannot durably fingerprint opaque semantic value of type "
                f"{type(value).__module__}.{type(value).__qualname__}."
            )
            raise TypeError(msg)
        finally:
            self._active = without_key(mapping=self._active, key=identity)  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping

    def _visit_code(self, code: types.CodeType) -> None:
        """Hash executable code without source paths or line-table noise."""
        self.frame(label="code-start")
        self.visit(
            value=(
                code.co_argcount,
                code.co_posonlyargcount,
                code.co_kwonlyargcount,
                code.co_nlocals,
                code.co_stacksize,
                code.co_flags,
            )
        )
        self.frame(label="code-bytes", payload=code.co_code)
        self.frame(label="exception-table", payload=code.co_exceptiontable)
        constants = code.co_consts
        # A function docstring is the first code constant but is not executable
        # mathematics. Comments and source locations are absent for the same reason.
        if constants and isinstance(constants[0], str):
            constants = constants[1:]
        self.visit(value=constants)
        self.visit(value=code.co_names)
        self.frame(label="code-end")

    def _visit_type(self, value: type[_Reachable]) -> None:
        self.frame(
            label="type-start",
            payload=f"{value.__module__}.{value.__qualname__}".encode(),
        )
        if _is_versioned_numeric_library_type(value):
            self.frame(label="numeric-library-type-version-seal")
            self.visit(value=_native_numeric_versions())
        # Category classes are dataclasses whose ordered flag and class-level
        # ScalarInt values carry meaning. Most types are identities only.
        if dataclasses.is_dataclass(value) and hasattr(value, "_ordered"):
            self.visit(value=bool(inspect.getattr_static(value, "_ordered")))
            for declaration in dataclasses.fields(value):
                self.frame(label="category-field", payload=declaration.name.encode())
                self.visit(value=getattr(value, declaration.name))
        self.frame(label="type-end")

    def _visit_native_numeric_callable(self, value: _Reachable) -> bool:
        """Hash supported native numerical callables without opaque object trust."""
        kind = _native_numeric_callable_kind(value)
        if kind is None:
            return False

        self.frame(label="native-numeric-callable-start", payload=kind.encode())
        self.visit(value=_native_numeric_versions())
        if kind == "jax-custom-jvp":
            self._visit_custom_jvp(cast("jax.custom_jvp[_CallResult]", value))
        elif kind == "jax-function":
            function = cast("types.FunctionType", value)
            self.frame(label="canonical-jax-function")
            self._visit_native_python_function_seal(function)
        elif kind == "jax-pjit":
            state = vars(value)
            function = state.get("_fun")
            if not isinstance(function, types.FunctionType):
                raise TypeError(
                    "A JAX PjitFunction has no statically inspectable Python function."
                )
            self.frame(
                label="native-callable-name",
                payload=(
                    f"{getattr(value, '__module__', '')}."
                    f"{getattr(value, '__qualname__', getattr(value, '__name__', ''))}"
                ).encode(),
            )
            if _is_captured_jax_pjit(value):
                # Installed JAX code is sealed by package versions, public identity,
                # and executable bytes. Walking all of its private global helpers
                # would turn implementation details into model dependencies.
                self.frame(label="canonical-jax-pjit")
                self._visit_native_python_function_seal(function)
            else:
                # A user-created jitted function has the same extension type. Hash
                # its complete Python semantics rather than trusting that type alone.
                self.frame(label="user-jax-pjit")
                self.visit(value=function)
        elif kind == "jax-ufunc":
            # A captured public ufunc is sealed by its identity and the package
            # versions; its private method table is JAX's implementation.
            self.frame(
                label="native-callable-name",
                payload=str(vars(value).get("__name__", "")).encode(),
            )
        elif kind == "numpy-array-function":
            self._visit_numpy_array_function(value)
        else:
            ufunc = cast("np.ufunc", value)
            self.visit(
                value=(
                    ufunc.__name__,
                    ufunc.nin,
                    ufunc.nout,
                    ufunc.nargs,
                    ufunc.identity,
                    tuple(ufunc.types),
                    getattr(ufunc, "signature", None),
                )
            )
        self.frame(label="native-numeric-callable-end")
        return True

    def _visit_numpy_array_function(self, value: _Reachable) -> None:
        """Seal a captured dispatcher without admitting mutable opaque state."""
        state = vars(value)
        metadata_fields = {
            "__annotate__",
            "__doc__",
            "__module__",
            "__name__",
            "__qualname__",
            "__type_params__",
            "__wrapped__",
        }
        if unexpected := set(state) - metadata_fields:
            raise TypeError(
                "Cannot durably fingerprint NumPy array-function dispatcher "
                f"with unknown state field(s): {sorted(unexpected)}."
            )
        for name, candidate, implementation, _code in _NUMPY_ARRAY_FUNCTION_DISPATCHERS:
            if value is candidate:
                if state.get("__wrapped__") is not implementation:
                    raise TypeError(
                        "A NumPy array-function dispatcher has changed wrapped "
                        "implementation."
                    )
                self.frame(
                    label="canonical-numpy-array-function",
                    payload=f"numpy.{name}".encode(),
                )
                self._visit_native_python_function_seal(implementation)
                return

    def _visit_custom_jvp(self, value: jax.custom_jvp[_CallResult]) -> None:
        """Hash an exact JAX custom-JVP wrapper through its semantic callables."""
        identity = (id(value), False)
        if identity in self._active:
            self._back_reference(
                label="cycle-backreference",
                payload=(
                    f"{self._active[identity]}:"
                    f"{type(value).__module__}.{type(value).__qualname__}"
                ).encode(),
            )
            return
        self._enter(identity)
        try:
            state = vars(value)
            metadata_fields = {
                "__annotate__",
                "__beartype_annotations",
                "__beartype_args_lens",
                "__beartype_wrapper",
                "__doc__",
                "__module__",
                "__name__",
                "__qualname__",
                "__type_params__",
                "__wrapped__",
            }
            semantic_fields = {"fun", "jvp", "nondiff_argnums", "symbolic_zeros"}
            if unexpected := set(state) - metadata_fields - semantic_fields:
                raise TypeError(
                    "Cannot durably fingerprint JAX custom_jvp with unknown state "
                    f"field(s): {sorted(unexpected)}."
                )
            function = state.get("fun")
            jvp = state.get("jvp")
            nondiff_argnums = state.get("nondiff_argnums")
            symbolic_zeros = state.get("symbolic_zeros")
            if not callable(function) or (jvp is not None and not callable(jvp)):
                raise TypeError("A JAX custom_jvp has an uninspectable callable state.")
            if type(nondiff_argnums) is not tuple or any(
                type(index) is not int for index in nondiff_argnums
            ):
                raise TypeError("A JAX custom_jvp has invalid nondiff_argnums state.")
            if symbolic_zeros is not None and type(symbolic_zeros) is not bool:
                raise TypeError("A JAX custom_jvp has invalid symbolic_zeros state.")
            self.visit(value=(function, jvp, nondiff_argnums, symbolic_zeros))
        finally:
            self._active = without_key(mapping=self._active, key=identity)  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping

    def _visit_native_python_function_seal(self, function: types.FunctionType) -> None:
        """Hash one captured library function without following private globals."""
        self.frame(
            label="native-python-function-start",
            payload=f"{function.__module__}.{function.__qualname__}".encode(),
        )
        cond_operand = function is _JAX_COND
        if cond_operand:
            _require_original_cond_operand_default(function=function)
            self.frame(label="jax-cond-original-code")
            self.visit(value=_JAX_COND_ORIGINAL_CODE)
        self._visit_signature(function=function, cond_operand=cond_operand)
        self.visit(value=function.__code__)
        self.visit(value=function.__defaults__, executable=True)
        self.visit(value=function.__kwdefaults__, executable=True)
        self.frame(label="native-python-function-end")

    def _visit_native_numeric_type(self, value: type[_Reachable]) -> None:
        """Seal concrete scalar dtypes and abstract NumPy category identities."""
        if _contains_identity(value=value, candidates=_NUMPY_SCALAR_CATEGORIES):
            self._visit_type(value)
            return
        self.frame(
            label="native-numeric-type-start",
            payload=f"{value.__module__}.{value.__qualname__}".encode(),
        )
        self.visit(value=_native_numeric_versions())
        self.frame(label="native-numeric-dtype", payload=np.dtype(value).str.encode())
        self.frame(label="native-numeric-type-end")

    def _visit_signature(
        self,
        *,
        function: Callable[..., _CallResult],
        cond_operand: bool = False,
    ) -> None:
        if cond_operand and function is not _JAX_COND:
            raise TypeError("Only original JAX cond has native operand metadata.")
        try:
            signature = inspect.signature(function)
        except NameError:
            # beartype caches a NameError for a forward reference it met at
            # definition time; resolve the same references now instead.
            signature = inspect.signature(
                function, annotation_format=annotationlib.Format.FORWARDREF
            )
        except TypeError, ValueError:
            self.frame(label="signature-unavailable")
            return
        self.frame(label="signature-start")
        for parameter in signature.parameters.values():
            self.frame(label="parameter", payload=parameter.name.encode())
            self.visit(value=parameter.kind.value)
            if parameter.default is inspect.Signature.empty:
                self.frame(label="default-empty")
            elif cond_operand and parameter.name == "operand":
                if parameter.default is not _JAX_COND_OPERAND_DEFAULT:
                    raise TypeError("Original JAX cond operand signature changed.")
                self.frame(label="jax-cond-omitted-operand")
            else:
                self.visit(value=parameter.default, executable=True)
            self._visit_annotation(parameter.annotation)
        self.frame(label="return-annotation")
        self._visit_annotation(signature.return_annotation)
        self.frame(label="signature-end")

    def _visit_annotation(  # noqa: C901, PLR0911, PLR0912
        self,
        annotation: _Annotation,
    ) -> None:
        """Hash type metadata without treating an annotation as executable input."""
        if isinstance(annotation, annotationlib.ForwardRef):
            annotation = annotation.evaluate()
        if annotation is inspect.Signature.empty:
            self.frame(label="annotation-empty")
            return
        if annotation is None:
            self.frame(label="annotation-none")
            return
        if _has_exact_type(value=annotation, candidates=(bool, int, float, str, bytes)):
            self.frame(label="annotation-literal", payload=repr(annotation).encode())
            return
        if annotation is Ellipsis:
            self.frame(label="annotation-ellipsis")
            return
        if _has_exact_type(value=annotation, candidates=(list, tuple)) and isinstance(
            annotation, list | tuple
        ):
            self.frame(
                label="annotation-arguments-start",
                payload=f"{type(annotation).__name__}:{len(annotation)}".encode(),
            )
            for argument in annotation:
                self._visit_annotation(argument)
            self.frame(label="annotation-arguments-end")
            return
        if type(annotation) is dict:
            self.frame(label="annotation-outputs-start")
            for name, output_annotation in annotation.items():
                if type(name) is not str:
                    raise TypeError(
                        "Named output annotations require exact string keys."
                    )
                self.frame(label="annotation-output-name", payload=name.encode())
                self._visit_annotation(output_annotation)
            self.frame(label="annotation-outputs-end")
            return
        if isinstance(annotation, type):
            self.frame(
                label="annotation-type",
                payload=f"{annotation.__module__}.{annotation.__qualname__}".encode(),
            )
            return

        origin = typing.get_origin(annotation)
        if origin is not None:
            self.frame(label="annotation-generic-start")
            self._visit_annotation(origin)
            for argument in typing.get_args(annotation):
                self._visit_annotation(argument)
            self.frame(label="annotation-generic-end")
            return

        if isinstance(annotation, typing.TypeVar):
            self.frame(
                label="annotation-typevar-start", payload=annotation.__name__.encode()
            )
            self.visit(value=annotation.__covariant__)
            self.visit(value=annotation.__contravariant__)
            self._visit_annotation(annotation.__bound__)
            for constraint in annotation.__constraints__:
                self._visit_annotation(constraint)
            self.frame(label="annotation-typevar-end")
            return

        module = getattr(annotation, "__module__", None)
        qualname = getattr(annotation, "__qualname__", None)
        if isinstance(module, str) and isinstance(qualname, str):
            self.frame(
                label="annotation-identity", payload=f"{module}.{qualname}".encode()
            )
            return
        name = getattr(annotation, "__name__", None)
        if isinstance(module, str) and isinstance(name, str):
            self.frame(label="annotation-identity", payload=f"{module}.{name}".encode())
            return
        msg = (
            "Cannot durably fingerprint unsupported function annotation of type "
            f"{type(annotation).__module__}.{type(annotation).__qualname__}."
        )
        raise TypeError(msg)

    def _visit_function_annotations(
        self,
        annotations: dict[str, _Annotation],  # noqa: IMM001 - Python: a function's `__annotations__` mapping
    ) -> None:
        """Hash a function's raw annotation mapping via metadata-only traversal."""
        self.frame(label="function-annotations-start")
        for name in sorted(annotations):
            self.frame(label="function-annotation", payload=name.encode())
            self._visit_annotation(annotations[name])
        self.frame(label="function-annotations-end")

    def _visit_function(
        self,
        *,
        function: types.FunctionType,
        ignore_beartype_guards: bool = False,
        bound: bool,
    ) -> None:
        wrapped = _unwrap_exact_beartype_wrapper(function)
        if wrapped is not None:
            self.frame(
                label="transparent-beartype-start",
                payload=f"{function.__module__}.{function.__qualname__}".encode(),
            )
            self._visit_signature(function=function)
            self.visit(value=wrapped, _ignore_beartype_guards=True)
            self.frame(label="transparent-beartype-end")
            return
        self._validate_function_defaults(function)
        self.frame(
            label="function-start",
            payload=f"{function.__module__}.{function.__qualname__}".encode(),
        )
        self._visit_signature(function=function)
        self.visit(value=function.__code__)
        self.visit(value=function.__defaults__, executable=True)
        self.visit(value=function.__kwdefaults__, executable=True)
        self._visit_function_annotations(_function_annotations(function))
        self.frame(label="function-type-params-start")
        for type_parameter in getattr(function, "__type_params__", ()):
            self._visit_annotation(type_parameter)
        self.frame(label="function-type-params-end")
        if function.__closure__:
            self.frame(label="closure-start")
            closure_references = _referenced_closure_attribute_paths(
                code=function.__code__,
                ignore_beartype_guards=ignore_beartype_guards,
            )
            for name, cell in zip(
                function.__code__.co_freevars,
                function.__closure__,
                strict=True,
            ):
                self.frame(label="closure", payload=name.encode())
                try:
                    value = cell.cell_contents
                except ValueError:
                    self.frame(label="empty-cell")
                    continue
                self._record_binding(owner=function, name=name, value=value, cell=cell)
                paths = closure_references.get(name, frozenset({()}))
                self._visit_function_binding(
                    function=function, name=name, value=value, paths=paths
                )
            self.frame(label="closure-end")
        self.frame(label="globals-start")
        references = _referenced_global_attribute_paths(
            code=function.__code__,
            ignore_beartype_guards=ignore_beartype_guards,
        )
        for name in sorted(references):
            if name in function.__globals__:
                self.frame(label="global", payload=name.encode())
                value = function.__globals__[name]
                if value is _BEARTYPE_CLAW_STATE:
                    self.frame(label="transparent-beartype-claw-state")
                    continue
                self._record_binding(
                    owner=function,
                    name=name,
                    value=value,
                    namespace=function.__globals__,
                )
                if isinstance(value, types.ModuleType):
                    self._visit_module_reference(
                        module=value,
                        attribute_paths=references[name],
                    )
                else:
                    self._visit_function_binding(
                        function=function,
                        name=name,
                        value=value,
                        paths=references[name],
                    )
        self.frame(label="globals-end")
        _validate_namespace_consumers(
            function=function, code=function.__code__, bound=bound
        )
        # The import-time beartype claw annotates the original function with
        # cached signature metadata. The signature and annotations above already
        # carry their content. Raw key observations are bound at the reference,
        # before a self-reference can terminate in a cycle anchor.
        function_state = {
            name: member
            for name, member in function.__dict__.items()
            if name not in _FUNCTION_METADATA
        }
        self._visit_callback_attributes(function_state)
        self.frame(label="function-end")

    def _visit_function_binding(
        self,
        *,
        function: types.FunctionType,
        name: str,
        value: _Reachable,
        paths: frozenset[tuple[str, ...]],
    ) -> None:
        """Bind metadata positions only where a callback consumes namespace keys."""
        try:
            self._visit_bound_value(
                function=function, name=name, value=value, paths=paths
            )
        except _IdentityMemberError as error:
            if error.owner is not None:
                raise
            raise _IdentityMemberError(
                member_type=error.member_type,
                owner=f"{function.__module__}.{function.__qualname__} (name {name!r})",
            ) from None

    def _visit_bound_value(
        self,
        *,
        function: types.FunctionType,
        name: str,
        value: _Reachable,
        paths: frozenset[tuple[str, ...]],
    ) -> None:
        raw = frozenset(path for path in paths if path[:1] == ("__dict__",))
        if (
            type(value) is types.FunctionType
            and (
                raw or (() in paths and not _FUNCTION_METADATA.isdisjoint(vars(value)))
            )
            and _reads_function_keys(
                function=function, code=function.__code__, name=name
            )
        ):
            self.frame(label="callback-namespace-keys")
            if type(vars(value)) is not dict or any(
                type(key) is not str for key in vars(value)
            ):
                raise TypeError("Unsupported durable callback namespace keys.")
            self.visit(value=tuple(vars(value)))
            paths = (paths - raw) | frozenset({()})
        if any(paths):
            self._visit_object_reference(value=value, attribute_paths=paths)
        else:
            self._visit_direct_global_reference(value)

    @staticmethod
    def _validate_function_defaults(function: types.FunctionType) -> None:
        """Fail closed when a Python default's executable semantics are not sealed."""
        positional_names = function.__code__.co_varnames[
            : function.__code__.co_argcount
        ]
        positional_defaults = function.__defaults__ or ()
        positional_default_names = positional_names[
            len(positional_names) - len(positional_defaults) :
        ]
        defaults = (*zip(positional_default_names, positional_defaults, strict=True),)
        defaults += tuple((function.__kwdefaults__ or {}).items())  # noqa: MOR002 - each default is validated alone; nothing is hashed here
        for parameter_name, default in defaults:
            if _is_closed_terminal_reference(value=default):
                continue
            msg = (
                "Cannot durably fingerprint default dependency for parameter "
                f"{parameter_name!r} of function "
                f"{function.__module__}.{function.__qualname__}."
            )
            raise TypeError(msg)

    @staticmethod
    def _validate_partial_arguments(value: functools.partial[_CallResult]) -> None:
        """Fail closed when a partial binds an argument with unsealed semantics."""
        if type(value) is not functools.partial:
            msg = (
                "Unsupported durable callback identity: a partial subclass can "
                "override the wrapped function."
            )
            raise TypeError(msg)
        keywords = frozendict(value.keywords or {})
        errors = (
            *(
                f"Cannot durably fingerprint partial bound positional argument {index}."
                for index, argument in enumerate(value.args)
                if not _is_closed_terminal_reference(value=argument)
            ),
            *(
                f"Cannot durably fingerprint partial bound keyword argument {name!r}."
                for name in in_message_order(keywords)
                if not _is_closed_terminal_reference(value=keywords[name])
            ),
        )
        if errors:
            raise TypeError(format_messages(errors))

    def _visit_object_reference(
        self,
        *,
        value: _Reachable,
        attribute_paths: frozenset[tuple[str, ...]],
    ) -> None:
        """Hash only the class/object attributes that bytecode actually reads."""
        owner_type = value if isinstance(value, type) else type(value)
        self.frame(
            label="object-reference-start",
            payload=f"{owner_type.__module__}.{owner_type.__qualname__}".encode(),
        )
        for path in sorted(attribute_paths):
            self.frame(label="object-attribute-path", payload=".".join(path).encode())
            if not path:
                # If the object itself is consumed, no narrower semantic
                # projection is justified.
                self._visit_direct_global_reference(value)
                continue
            current = value
            for attribute in path:
                current = self._resolve_referenced_attribute(
                    value=current,
                    attribute=attribute,
                    path=path,
                )
            if inspect.ismethod(current):
                self._visit_referenced_bound_method(current)
            else:
                self._visit_terminal_reference(current)
        self.frame(label="object-reference-end")

    def _visit_direct_global_reference(self, value: _Reachable) -> None:
        """Hash a direct global value only when its complete semantics are closed."""
        self._visit_terminal_reference(value)

    def _visit_terminal_reference(
        self,
        value: _Reachable,
    ) -> None:
        """Hash one consumed reference or reject mutable protocol dispatch."""
        if inspect.ismethod(value):
            self._visit_referenced_bound_method(value)
            return
        if _is_closed_terminal_reference(value=value):
            self.visit(value=value, executable=True)
            return
        if type(value) is typing.TypeVar:
            # A PEP 695 type parameter closed over by deferred annotations.
            self._visit_annotation(value)
            return
        value_type = value if isinstance(value, type) else type(value)
        kind = "class" if isinstance(value, type) else "object"
        type_name = f"{value_type.__module__}.{value_type.__qualname__}"
        msg = (
            f"Cannot durably fingerprint direct {kind} dependency {type_name}; "
            "reference a statically inspectable attribute instead."
            f"{_constant_hint(value)}"
        )
        raise TypeError(msg)

    def _visit_referenced_bound_method(self, method: types.MethodType) -> None:
        """Hash a method and exactly the receiver attributes its code reads."""
        raw_function = method.__func__
        if not isinstance(raw_function, types.FunctionType):
            callable_type = (
                f"{type(raw_function).__module__}.{type(raw_function).__qualname__}"
            )
            msg = (
                "Cannot durably fingerprint non-Python bound method callable "
                f"{callable_type}."
            )
            raise TypeError(msg)
        wrapped = _unwrap_exact_beartype_wrapper(raw_function)
        ignore_beartype_guards = wrapped is not None
        function = raw_function if wrapped is None else wrapped
        receiver = method.__self__
        identity = (id(function), id(receiver))
        if identity in self._active_bound_methods:
            receiver_type = receiver if isinstance(receiver, type) else type(receiver)
            self._back_reference(
                label="bound-method-cycle-backreference",
                payload=(
                    f"{self._active_bound_methods[identity]}:"
                    f"{function.__module__}.{function.__qualname__}:"
                    f"{receiver_type.__module__}.{receiver_type.__qualname__}"
                ).encode(),
            )
            return

        self._enter_bound_method(identity)
        try:
            self.frame(
                label="referenced-bound-method-start",
                payload=f"{function.__module__}.{function.__qualname__}".encode(),
            )
            # Bound code must not populate or reuse the unbound function memo.
            self._visit_value(
                value=function,
                bound=type(receiver) is not types.FunctionType,
                _ignore_beartype_guards=ignore_beartype_guards,
            )
            reads = _receiver_reads(
                receiver=receiver,
                function=function,
                ignore_beartype_guards=ignore_beartype_guards,
            )
            if reads.full:
                _validate_static_attribute_access(value=receiver, path=("__dict__",))
                _validate_receiver_namespace(receiver)
                self.frame(label="bound-receiver-full")
                self.visit(value=receiver, executable=True)
            if reads.class_fields:
                self._visit_receiver_class_fields(
                    receiver=receiver, names=reads.class_fields
                )
            for helper in reads.helpers:
                self._visit_referenced_bound_method(types.MethodType(helper, receiver))
            receiver_type = receiver if isinstance(receiver, type) else type(receiver)
            self.frame(
                label="bound-receiver-type",
                payload=f"{receiver_type.__module__}.{receiver_type.__qualname__}".encode(),
            )
            if reads.paths:
                self._visit_object_reference(
                    value=receiver,
                    attribute_paths=reads.paths,
                )
            self.frame(label="referenced-bound-method-end")
        except _FunctionFingerprintError, _IdentityMemberError:
            # The innermost function is named already.
            raise
        except TypeError as error:
            raise _FunctionFingerprintError(error=error, function=function) from error
        finally:
            self._active_bound_methods = without_key(  # noqa: IMM007 - hasher being fed: the semantic hasher's own visit bookkeeping
                mapping=self._active_bound_methods, key=identity
            )

    def _visit_receiver_class_fields(
        self, *, receiver: _Reachable, names: frozenset[str]
    ) -> None:
        """Bind static MRO lookups separately from the receiver's own attributes."""
        owner = type(receiver)
        _validate_static_attribute_access(value=receiver, path=("__class__",))
        if (
            type(owner) is not type
            or inspect.getattr_static(receiver, "__class__")
            is not object.__dict__["__class__"]
        ):
            raise TypeError("Unsupported durable receiver use: dynamic receiver class.")
        # On an ordinary class the built-in type descriptor has priority over
        # any same-named entry in the class dictionary. Static inspection alone
        # would return the descriptor instead of the class name.
        if "__name__" in names:
            self.frame(label="receiver-class-name", payload=owner.__name__.encode())
            names = names - {"__name__"}
        self.frame(label="receiver-class-fields")
        self._visit_object_reference(
            value=owner,
            attribute_paths=frozenset((name,) for name in names),
        )

    def _resolve_referenced_attribute(
        self,
        *,
        value: _Reachable,
        attribute: str,
        path: tuple[str, ...],
    ) -> _Reachable:
        """Resolve a statically inspectable attribute without executing user code."""
        _validate_static_attribute_access(value=value, path=path)
        try:
            member = inspect.getattr_static(value, attribute)
        except AttributeError as error:
            dotted = ".".join(path)
            msg = f"Cannot durably fingerprint missing referenced attribute {dotted!r}."
            raise TypeError(msg) from error
        return _bind_referenced_member(
            value=value,
            attribute=attribute,
            member=member,
            path=path,
        )

    def _visit_module_reference(
        self,
        *,
        module: types.ModuleType,
        attribute_paths: frozenset[tuple[str, ...]],
    ) -> None:
        """Hash exact module-qualified values referenced by callable bytecode."""
        self.frame(label="module-reference-start", payload=module.__name__.encode())
        version = vars(module).get("__version__")
        if _has_exact_type(value=version, candidates=(str, int, float)):
            self.frame(label="module-version")
            self.visit(value=version)
        for path in sorted(attribute_paths):
            if not path:
                msg = (
                    "Cannot durably fingerprint direct module dependency "
                    f"{module.__name__}; reference a statically inspectable module "
                    "attribute instead."
                )
                raise TypeError(msg)
            self.frame(label="module-attribute-path", payload=".".join(path).encode())
            current: _Reachable = module
            for attribute in path:
                if isinstance(current, types.ModuleType):
                    _validate_static_attribute_access(value=current, path=path)
                    try:
                        current = inspect.getattr_static(current, attribute)
                    except AttributeError as error:
                        dotted = ".".join(path)
                        msg = (
                            "Cannot durably fingerprint dynamic or missing module "
                            f"attribute {module.__name__}.{dotted}."
                        )
                        raise TypeError(msg) from error
                else:
                    current = self._resolve_referenced_attribute(
                        value=current,
                        attribute=attribute,
                        path=path,
                    )
            self._visit_terminal_reference(current)
        self.frame(label="module-reference-end")

    def _visit_dataclass(self, *, value: DataclassInstance, executable: bool) -> None:
        executable_fields = executable or (
            callable(value) and not _is_engine_callable_dataclass(value)
        )
        self.frame(
            label="dataclass-start",
            payload=f"{type(value).__module__}.{type(value).__qualname__}".encode(),
        )
        # An extension can inspect the runtime namespace, including extra
        # attributes absent from fields() and assignment order unlike field order.
        state = self._visit_extension_namespace(value) if executable else None
        for declaration in dataclasses.fields(value):
            if state and declaration.name in state:
                continue
            # An optional field left at its default hashes like its absence, so
            # declarations that never use it keep their durable fingerprint.
            if declaration.metadata.get("fingerprint_omit_if_default") and (
                _matches_semantic_default(
                    value=getattr(value, declaration.name),
                    default=declaration.default,
                )
            ):
                continue
            self.frame(label="field", payload=declaration.name.encode())
            self.visit(
                value=getattr(value, declaration.name), executable=executable_fields
            )
        # Exact pylcm declarations have their implementation sealed by the
        # separately checked pylcm version; their fully traversed fields carry
        # instance semantics. Extension dataclasses still bind their own call code.
        if callable(value) and not _has_exact_type(
            value=value, candidates=_TRUSTED_TERMINAL_OBJECT_TYPES
        ):
            call = inspect.getattr_static(type(value), "__call__", None)
            if not inspect.isfunction(call):
                self._raise_uninspectable_callable(value)
            self.frame(label="dataclass-call")
            self._visit_referenced_bound_method(types.MethodType(call, value))
        self.frame(label="dataclass-end")

    def _visit_callable_object(
        self,
        *,
        value: Callable[..., _CallResult],
        executable: bool,
    ) -> None:
        self.frame(
            label="callable-object-start",
            payload=f"{type(value).__module__}.{type(value).__qualname__}".encode(),
        )
        self._visit_signature(function=value)
        self.frame(
            label="callable-name",
            payload=str(
                getattr(value, "__qualname__", getattr(value, "__name__", ""))
            ).encode(),
        )
        # A named __call__ uses the keyed projection. An opaque use below
        # revisits the receiver in executable mode, as does a nested capture.
        if not executable or self._visit_extension_namespace(value) is None:
            # Shipped adapters use these attributes solely for introspection.
            # Their annotations are already bound by _visit_signature.
            self._visit_named_state(
                state={
                    name: member
                    for name, member in (_instance_namespace(value) or {}).items()
                    if name not in {"__annotations__", "__signature__"}
                }
            )
        self._visit_named_state(state=_slot_state(value))
        call = inspect.getattr_static(type(value), "__call__", None)
        if not inspect.isfunction(call):
            self._raise_uninspectable_callable(value)
        self._visit_referenced_bound_method(types.MethodType(call, value))
        self.frame(label="callable-object-end")

    @staticmethod
    def _raise_uninspectable_callable(
        value: Callable[..., _CallResult],
    ) -> None:
        callable_type = f"{type(value).__module__}.{type(value).__qualname__}"
        msg = (
            "Cannot durably fingerprint callable object with non-Python __call__: "
            f"{callable_type}."
        )
        raise TypeError(msg)

    def _visit_solver(self, value: _SolverInstance) -> None:
        """Hash a Solver's public compatibility identity and instance state.

        A stateless solver's class implementation and class attributes are covered by
        its exact versioned ``SolverIdentity`` contract. Instance configuration is
        still traversed, so an opaque state token cannot hide a semantic branch.
        """
        _validate_static_attribute_access(value=value, path=("identity",))
        identity = getattr(value, "identity", None)
        if type(identity) is not SolverIdentity:
            msg = (
                "Cannot durably fingerprint Solver with a non-exact SolverIdentity: "
                f"{type(value).__module__}.{type(value).__qualname__}."
            )
            raise TypeError(msg)
        self.frame(
            label="solver-start",
            payload=f"{type(value).__module__}.{type(value).__qualname__}".encode(),
        )
        self.visit(value=identity)
        state = self._visit_extension_namespace(value)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            for declaration in dataclasses.fields(cast("DataclassInstance", value)):
                if state and declaration.name in state:
                    continue
                if declaration.metadata.get("fingerprint_omit_if_default") and (
                    _matches_semantic_default(
                        value=getattr(value, declaration.name),
                        default=declaration.default,
                    )
                ):
                    continue
                self.frame(label="solver-field", payload=declaration.name.encode())
                self.visit(value=getattr(value, declaration.name), executable=True)
        else:
            if state is None:
                self._visit_named_state(state=_instance_namespace(value) or {})
            self._visit_named_state(state=_slot_state(value))
        self.frame(label="solver-end")

    def _visit_certainty_equivalent(self, value: _Reachable) -> bool:
        """Hash a CE extension through state and its three protocol operations."""
        if not isinstance(value, CertaintyEquivalent):
            return False
        for name in ("param_names", "aggregate", "aggregate_scaled"):
            _validate_static_attribute_access(value=value, path=(name,))

        self.frame(
            label="certainty-equivalent-start",
            payload=f"{type(value).__module__}.{type(value).__qualname__}".encode(),
        )
        if self._visit_extension_namespace(value) is None:
            self._visit_named_state(state=_instance_namespace(value) or {})
        self._visit_named_state(state=_slot_state(value))

        # Shipped implementations are sealed by the exact pylcm version checked
        # alongside every durable solution. User implementations have no package
        # seal, so bind their complete protocol implementation here.
        if not _has_exact_type(
            value=value, candidates=_TRUSTED_CERTAINTY_EQUIVALENT_TYPE_OBJECTS
        ):
            for name in ("param_names", "aggregate", "aggregate_scaled"):
                self.frame(
                    label="certainty-equivalent-operation", payload=name.encode()
                )
                if name == "param_names":
                    descriptor = inspect.getattr_static(type(value), name, None)
                    if type(descriptor) is not property or not inspect.isfunction(
                        descriptor.fget
                    ):
                        msg = (
                            "Cannot durably fingerprint CertaintyEquivalent property "
                            f"{type(value).__module__}.{type(value).__qualname__}."
                            "param_names."
                        )
                        raise TypeError(msg)
                    operation = types.MethodType(descriptor.fget, value)
                else:
                    operation = self._resolve_referenced_attribute(
                        value=value,
                        attribute=name,
                        path=(name,),
                    )
                    if not inspect.ismethod(operation):
                        msg = (
                            "Cannot durably fingerprint CertaintyEquivalent operation "
                            f"{type(value).__module__}.{type(value).__qualname__}."
                            f"{name}."
                        )
                        raise TypeError(msg)
                self._visit_referenced_bound_method(operation)
        self.frame(label="certainty-equivalent-end")
        return True

    def _visit_extension_namespace(
        self, value: _Reachable
    ) -> dict[str, _Reachable] | None:  # noqa: IMM001 - Python: an instance `__dict__`, hashed as the dict it is
        """Bind the namespace a user extension can iterate, before any back-reference.

        Shipped adapters are sealed by package version and use named fields.
        Return the visited state so declared fields stored there are walked once.
        """
        state = _instance_namespace(value)
        if not state or _is_shipped_pylcm_type(type(value)):
            return None
        self.visit(value=state, executable=True)
        return state

    def _visit_callback_attributes(self, state: dict[str, _Reachable]) -> None:  # noqa: IMM001 - Python: a function's or partial's attribute `__dict__`
        """Preserve order of user attributes on functions and partials."""
        if len(state) > 1:
            self.visit(value=state, executable=True)
        else:
            # Empty and singleton attribute tables have only one possible order.
            self._visit_named_state(state=state)

    def _visit_named_state(
        self,
        *,
        state: dict[str, _Reachable] | frozendict[str, _Reachable],  # noqa: IMM001 - Python: an instance `__dict__` or a frozen field table
        executable: bool = True,
    ) -> None:
        entries = state
        self.frame(label="state-start", payload=str(len(entries)).encode())
        for name in sorted(entries):
            self.frame(label="state-field", payload=name.encode())
            self.visit(value=entries[name], executable=executable)
        self.frame(label="state-end")


def _is_shipped_pylcm_module_name(name: str) -> bool:
    return name in {"_lcm", "lcm"} or name.startswith(("_lcm.", "lcm."))


def _nested_code_names(code: types.CodeType) -> frozenset[str]:
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names.update(_nested_code_names(constant))
    return frozenset(names)


def _has_beartype_written_body(function: types.FunctionType) -> bool:
    """Whether beartype compiled this exact function object's body.

    `functools.wraps` copies the wrapped function's attributes onto its wrapper,
    beartype's `__beartype_wrapper` mark included, so an ordinary adapter that
    forwards to a guarded callee advertises marks it did not earn. Its code object
    does not lie: beartype compiles a guard under a `<@beartype(...)>` filename,
    while a function written in a source file keeps that file. An adapter is
    therefore hashed as the function it is, and the callee it closes over enters
    the identity through the closure.
    """
    return function.__code__.co_filename.startswith(_BEARTYPE_BODY_FILENAME_PREFIX)


def _capture_shipped_beartype_wrappers() -> tuple[  # noqa: C901, PLR0912
    tuple[types.FunctionType, types.CodeType, types.FunctionType], ...
]:
    """Capture exact wrapper/code/wrappee identities from shipped dependency roots."""
    explicit_roots = (
        additive_shock_declarations,
        certainty_equivalent_declarations,
        constraint_ir,
        functools_declarations,
        golden_section_declarations,
        grid_declarations,
        grid_machinery,
        interp_declarations,
        koopmans_declarations,
        power_mean_declarations,
        probability_declarations,
        zero_safe_declarations,
    )
    loaded_roots = tuple(
        module
        for name, module in tuple(sys.modules.items())  # noqa: MOR002 - reachability walk of the code fingerprint
        if isinstance(module, types.ModuleType) and _is_shipped_pylcm_module_name(name)
    )
    queue: list[_Reachable] = [*explicit_roots, *loaded_roots]
    seen: set[int] = set()
    captures: list[tuple[types.FunctionType, types.CodeType, types.FunctionType]] = []

    while queue:
        value = queue.pop()
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)

        if isinstance(value, types.ModuleType):
            if _is_shipped_pylcm_module_name(value.__name__):
                queue.extend(tuple(vars(value).values()))  # noqa: MOR002 - reachability walk of the code fingerprint
            continue

        if type(value) is _JAX_CUSTOM_JVP_TYPE:
            state = vars(value)
            queue.extend((state.get("fun"), state.get("jvp")))
            continue

        if isinstance(value, types.FunctionType):
            if not _is_shipped_pylcm_module_name(value.__module__):
                continue
            state = value.__dict__
            wrapped = state.get("__wrapped__")
            keyword_defaults = value.__kwdefaults__
            if (
                state.get("__beartype_wrapper") is True
                and isinstance(wrapped, types.FunctionType)
                and type(keyword_defaults) is dict
                and keyword_defaults.get("__beartype_func") is wrapped
                and _has_beartype_written_body(value)
            ):
                captures.append((value, value.__code__, wrapped))
                queue.append(wrapped)
            queue.extend(
                value.__globals__[name]
                for name in _nested_code_names(value.__code__)
                if name in value.__globals__
            )
            if value.__closure__:
                for cell in value.__closure__:
                    try:
                        queue.append(cell.cell_contents)
                    except ValueError:
                        continue
            continue

        if isinstance(value, type) and _is_shipped_pylcm_module_name(value.__module__):
            for member in tuple(vars(value).values()):  # noqa: MOR002 - reachability walk of the code fingerprint
                if isinstance(member, staticmethod | classmethod):
                    queue.append(member.__func__)
                elif isinstance(member, property):
                    queue.extend((member.fget, member.fset, member.fdel))
                else:
                    queue.append(member)

    return tuple(captures)


_TRUSTED_BEARTYPE_WRAPPER_CAPTURES = _capture_shipped_beartype_wrappers()


def _unwrap_exact_beartype_wrapper(
    function: types.FunctionType,
) -> types.FunctionType | None:
    """Return a wrapper's exact beartype-bound function or fail closed."""
    state = function.__dict__
    if state.get("__beartype_wrapper") is not True:
        return None
    capture = next(
        (
            candidate
            for candidate in _TRUSTED_BEARTYPE_WRAPPER_CAPTURES
            if function is candidate[0]
        ),
        None,
    )
    if capture is None:
        if not _has_beartype_written_body(function):
            return None
        return _unwrap_downstream_beartype_wrapper(function)

    _, captured_code, captured_wrapped = capture
    wrapped = state.get("__wrapped__")
    keyword_defaults = function.__kwdefaults__
    is_exact_wrapper = (
        function.__code__ is captured_code
        and wrapped is captured_wrapped
        and type(keyword_defaults) is dict
        and keyword_defaults.get("__beartype_func") is captured_wrapped
        and _has_beartype_written_body(function)
    )
    if not is_exact_wrapper:
        msg = (
            "Cannot durably fingerprint an inexact transparent beartype wrapper "
            f"{function.__module__}.{function.__qualname__}."
        )
        raise TypeError(msg)
    return captured_wrapped


def _unwrap_downstream_beartype_wrapper(
    function: types.FunctionType,
) -> types.FunctionType:
    """Authenticate a beartype wrapper created after the import-time capture.

    Shipped modules and downstream model functions can load after the durable
    wrapper snapshot. Such a guard is transparent only if beartype itself
    reproduces it: decorating the bound
    callee with the wrapper's own configuration must yield the same code. A wrapper
    whose marks disagree, or whose code beartype does not regenerate, is refused
    because its body may do more than check the callee's annotations.
    """
    label = f"{function.__module__}.{function.__qualname__}"
    state = function.__dict__
    keyword_defaults = function.__kwdefaults__
    wrapped = state.get("__wrapped__")
    conf = (
        keyword_defaults.get("__beartype_conf")
        if type(keyword_defaults) is dict
        else None
    )
    if not (
        isinstance(wrapped, types.FunctionType)
        and type(keyword_defaults) is dict
        and keyword_defaults.get("__beartype_func") is wrapped
        and isinstance(conf, BeartypeConf)
        and _has_beartype_written_body(function)
    ):
        msg = (
            "Cannot durably fingerprint an uncaptured transparent beartype wrapper "
            f"{label}: its beartype marks do not name one bound callee."
        )
        raise TypeError(msg)
    regenerated = _beartype_decorator(conf=conf)(wrapped)
    code = function.__code__
    if (
        regenerated is wrapped
        or not isinstance(regenerated, types.FunctionType)
        or regenerated.__code__.co_code != code.co_code
        or regenerated.__code__.co_consts != code.co_consts
        or regenerated.__code__.co_names != code.co_names
    ):
        msg = (
            "Cannot durably fingerprint an uncaptured transparent beartype wrapper "
            f"{label}: beartype does not regenerate its code from the bound callee."
        )
        raise TypeError(msg)
    return wrapped


def _matches_semantic_default(*, value: _Reachable, default: _Reachable) -> bool:
    """Keep restored built-in defaults stable without invoking user equality."""
    if value is default:
        return True
    if type(value) is not type(default):
        return False
    if _has_exact_type(value=default, candidates=(str, int)):
        return cast("str | int", value) == default
    if _has_exact_type(value=default, candidates=(tuple, frozenset, frozendict)):
        original = cast("Sized", default)
        restored = cast("Sized", value)
        return len(original) == 0 and len(restored) == 0
    return False


def _is_solver_instance(value: _Reachable) -> TypeIs[_SolverInstance]:
    """Recognize the one stateless extension object sealed by public identity."""
    return isinstance(value, Solver)


def _slot_state(value: _Reachable) -> frozendict[str, _Reachable]:
    """Read inherited slot state without invoking arbitrary properties."""
    result: dict[str, _Reachable] = {}
    for owner in type(value).__mro__:
        declared = owner.__dict__.get("__slots__", ())
        names = (declared,) if isinstance(declared, str) else declared
        for raw_name in names:
            if raw_name in {"__dict__", "__weakref__"}:
                continue
            name = (
                f"_{owner.__name__.lstrip('_')}{raw_name}"
                if raw_name.startswith("__") and not raw_name.endswith("__")
                else raw_name
            )
            try:
                result[raw_name] = object.__getattribute__(value, name)
            except AttributeError:
                continue
    return frozendict(result)


def _contains_identity[Candidate](
    *, value: Candidate, candidates: tuple[Candidate, ...] | frozenset[Candidate]
) -> bool:
    """Check a captured runtime allowlist without invoking overloaded equality."""
    return any(value is candidate for candidate in candidates)


def _has_exact_type[Candidate](
    *,
    value: Candidate,
    candidates: tuple[type[Candidate], ...] | frozenset[type[Candidate]],
) -> bool:
    """Classify a value by type identity without invoking metaclass equality."""
    return _contains_identity(value=type(value), candidates=candidates)


def _require_original_cond_operand_default(*, function: types.FunctionType) -> None:
    """Authenticate only cond's original omission marker before native sealing."""
    original = _JAX_COND_ORIGINAL
    module = _JAX_COND_MODULE
    if (
        function is not _JAX_COND
        or function.__code__ is not _JAX_COND_CODE
        or module is None
        or vars(module).get("cond") is not function
        or vars(jax.lax).get("cond") is not function
        or not isinstance(original, types.FunctionType)
        or original.__code__ is not _JAX_COND_ORIGINAL_CODE
        or original.__globals__ is not vars(module)
        or vars(function).get("__wrapped__") is not original
        or "__signature__" in vars(function)
        or "__signature__" in vars(original)
        or "__wrapped__" in vars(original)
        or type(_JAX_COND_OPERAND_DEFAULT) is not object
        or vars(module).get("_no_operand_sentinel") is not _JAX_COND_OPERAND_DEFAULT
        or original.__defaults__ is not None
        or original.__kwdefaults__ is None
        or original.__kwdefaults__.keys() != {"operand"}
        or original.__kwdefaults__["operand"] is not _JAX_COND_OPERAND_DEFAULT
        # The API-boundary wrapper has no defaults; these are still walked below.
        or function.__defaults__ is not None
        or function.__kwdefaults__ is not None
    ):
        raise TypeError("Original JAX cond operand default origin changed.")
    cells = function.__closure__ or ()
    if len(cells) != len(function.__code__.co_freevars):
        raise TypeError("Original JAX cond boundary closure changed.")
    for name, cell in zip(function.__code__.co_freevars, cells, strict=True):
        if name == "fun":
            try:
                if cell.cell_contents is original:
                    return
            except ValueError:
                pass
    raise TypeError("Original JAX cond boundary callable changed.")


def _is_captured_jax_python_function(value: _Reachable) -> bool:
    """Whether this is an unchanged function captured from a public JAX module."""
    return isinstance(value, types.FunctionType) and any(
        value is candidate and value.__code__ is code
        for candidate, code in _JAX_NUMERIC_PYTHON_FUNCTIONS
    )


def _is_captured_jax_pjit(value: _Reachable) -> bool:
    """Whether this is an unchanged PjitFunction captured from public JAX APIs."""
    if type(value) is not _JAX_PJIT_FUNCTION_TYPE:
        return False
    function = vars(value).get("_fun")
    code = getattr(function, "__code__", None)
    return any(
        value is candidate and function is captured_function and code is captured_code
        for candidate, captured_function, captured_code in _JAX_NUMERIC_PJIT_FUNCTIONS
    )


def _dependency_seal(value: _Reachable) -> str | None:
    """Name a callable, class or module of a dependency, sealed by its version.

    The fingerprint walks pylcm's and the model's own code only. A function, class
    or callable object defined in the standard library or in a declared dependency
    is identified by its qualified name and that package's version; what it does
    internally is the package's business. A `functools.partial` and a bound method
    are not stopped here: their target and receiver may be the model's own.
    """
    if isinstance(value, functools.partial) or inspect.ismethod(value):
        return None
    if isinstance(value, types.ModuleType):
        module = value.__name__
        name = module
    elif (
        inspect.isfunction(value) or inspect.isbuiltin(value) or isinstance(value, type)
    ):
        module = getattr(value, "__module__", None)
        name = getattr(value, "__qualname__", getattr(value, "__name__", ""))
    elif callable(value):
        # An instance's own `__module__`; a wrapper such as `jax.jit` of a model
        # function records the model's module there, not the wrapper's.
        state = _instance_namespace(value)
        module = state.get("__module__") if isinstance(state, dict) else None
        if module is None and type(value) is _JAX_UFUNC_TYPE:
            module = type(value).__module__
        name = getattr(value, "__qualname__", getattr(value, "__name__", ""))
    else:
        return None
    if not isinstance(module, str):
        return None
    version = _dependency_versions().get(module.partition(".")[0])
    return None if version is None else f"{version}:{module}.{name}"


def _jax_wrapper_seal(value: _Reachable) -> str | None:
    """Name a function jax defines around a model function, sealed by jax's version.

    `jax.grad`, `jax.vmap` and `jnp.vectorize` return a Python function whose code
    is jax's, but `functools.wraps` gives it the model function's `__module__`, so
    `_dependency_seal` does not stop it. Its own module and qualified name are
    those of its code.

    The transformation's arguments (`argnums`, `in_axes`, `signature`) and, for
    `jax.grad` against `jax.vmap`, the transformation itself live only in jax's
    closures, which the fingerprint does not enter. Such wrappers of one model
    function therefore share a fingerprint.
    """
    if not isinstance(value, types.FunctionType):
        return None
    module = value.__globals__.get("__name__")
    if not isinstance(module, str) or module.partition(".")[0] != "jax":
        return None
    version = _dependency_versions().get("jax")
    return (
        None if version is None else f"{version}:{module}.{value.__code__.co_qualname}"
    )


@functools.cache
def _dependency_versions() -> frozendict[str, str]:
    """Map each top-level module of Python or a declared dependency to its version.

    The dependencies are pylcm's own declared requirements, so every package whose
    code a model reaches is listed in `pyproject.toml`, not merely installed.
    """
    declared = {
        _normalized_distribution(re.split(r"[<>=!~ ;\[]", requirement, maxsplit=1)[0])
        for requirement in importlib.metadata.requires("pylcm") or ()
        if "extra ==" not in requirement
    }
    python = f"python=={platform.python_version()}"
    versions = dict.fromkeys(sys.stdlib_module_names, python)
    for module, distributions in importlib.metadata.packages_distributions().items():
        for distribution in distributions:
            if _normalized_distribution(distribution) in declared:
                versions[module] = (
                    f"{distribution}=={importlib.metadata.version(distribution)}"
                )
    return frozendict(versions)


def _normalized_distribution(name: str) -> str:
    """Normalize a distribution name as packaging does (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _native_numeric_versions() -> tuple[tuple[str, str], ...]:
    """Return the implementation seals for supported native numerical objects."""
    return (
        ("jax", jax.__version__),
        ("jaxlib", jaxlib.__version__),
        ("numpy", np.__version__),
    )


def _native_numeric_callable_kind(value: _Reachable) -> str | None:
    """Classify only native callables whose executable semantics can be sealed."""
    if type(value) is _JAX_CUSTOM_JVP_TYPE:
        return "jax-custom-jvp"
    if _is_captured_jax_python_function(value):
        return "jax-function"
    if type(value) is _JAX_PJIT_FUNCTION_TYPE:
        return "jax-pjit"
    if type(value) is _JAX_UFUNC_TYPE and _contains_identity(
        value=value, candidates=_JAX_NUMPY_UFUNCS
    ):
        return "jax-ufunc"
    if type(value) is np.ufunc and _contains_identity(
        value=value, candidates=_NUMPY_UFUNCS
    ):
        return "numpy-ufunc"
    return "numpy-array-function" if _is_captured_numpy_array_function(value) else None


def _is_captured_numpy_array_function(value: _Reachable) -> bool:
    """Recognize unchanged genuine public NumPy array-function dispatchers."""
    if type(value) is not _NUMPY_ARRAY_FUNCTION_DISPATCHER_TYPE:
        return False
    implementation = getattr(value, "_implementation", None)
    code = getattr(implementation, "__code__", None)
    return any(
        value is candidate
        and implementation is captured_implementation
        and code is captured_code
        for _name, candidate, captured_implementation, captured_code in (
            _NUMPY_ARRAY_FUNCTION_DISPATCHERS
        )
    )


def _is_native_numeric_type(value: _Reachable) -> bool:
    """Whether a class is a captured genuine NumPy/JAX scalar constructor."""
    return _contains_identity(
        value=value, candidates=_JAX_NUMERIC_SCALAR_TYPES + _NUMPY_SCALAR_TYPES
    )


def _is_versioned_numeric_library_type(value: type[_Reachable]) -> bool:
    """Whether a class is a captured genuine public NumPy/JAX class."""
    return _contains_identity(
        value=value,
        candidates=_JAX_PUBLIC_NUMERIC_TYPE_OBJECTS + _NUMPY_PUBLIC_TYPE_OBJECTS,
    )


def _is_closed_terminal_reference(  # noqa: C901, PLR0911, PLR0912
    *,
    value: _Reachable,
    _active: frozenset[int] = frozenset(),
) -> bool:
    """Whether the semantic serializer closes direct use of this exact value."""
    if value is Ellipsis or value is _DATACLASSES_MISSING:
        return True
    if _dataclasses_field_marker_name(value) is not None:
        return True
    if value is None or _has_exact_type(
        value=value, candidates=(bool, int, float, str, bytes)
    ):
        return True
    if value is _beartype_decorator:
        return True
    if _has_exact_type(value=value, candidates=(slice, typing.TypeAliasType)):
        return True
    if _has_exact_type(
        value=value, candidates=_TRUSTED_TERMINAL_OBJECT_TYPES
    ) or isinstance(value, CertaintyEquivalent):
        return True
    if isinstance(value, Fraction | Enum | DiscreteGrid | Phased | AgeRange):
        return True
    if isinstance(value, Array | np.dtype):
        return True
    if isinstance(value, np.ndarray | np.generic):
        return True
    if _native_numeric_callable_kind(value) is not None or _is_native_numeric_type(
        value
    ):
        return True
    if inspect.isfunction(value) or inspect.isbuiltin(value):
        return True
    if isinstance(value, type):
        return _is_closed_direct_type(value)

    engine_callable = _is_engine_callable_dataclass(value)
    if (
        not engine_callable
        and not isinstance(value, functools.partial)
        and not _has_exact_type(
            value=value,
            candidates=(
                tuple,
                list,
                frozenset,
                set,
                dict,
                frozendict,
                _CLASS_NAMESPACE_TYPE,
            ),
        )
    ):
        return False

    identity = id(value)
    if identity in _active:
        return False
    active = _active | {identity}
    if engine_callable:
        # The class is pylcm's, so its `__call__` is sealed by the pylcm
        # version; what varies per instance is its fields.
        return all(
            _is_closed_terminal_reference(
                value=getattr(value, field.name), _active=active
            )
            for field in dataclasses.fields(cast("DataclassInstance", value))
        )
    if isinstance(value, functools.partial):
        return _is_closed_terminal_reference(value=value.func, _active=active) and all(
            _is_closed_terminal_reference(value=item, _active=active)
            for item in (*value.args, *(value.keywords or {}).values())
        )
    if _has_exact_type(
        value=value, candidates=(tuple, list, frozenset, set)
    ) and isinstance(value, tuple | list | frozenset | set):
        return all(
            _is_closed_terminal_reference(value=item, _active=active) for item in value
        )
    if isinstance(value, Mapping):
        return all(
            _is_closed_terminal_reference(value=item, _active=active)
            for pair in value.items()
            for item in pair
        )
    return False


def _is_engine_callable_dataclass(value: _Reachable) -> bool:
    """Whether `value` is a callable dataclass instance of a shipped pylcm class."""
    value_type = type(value)
    return (
        dataclasses.is_dataclass(value_type)
        and callable(value)
        and _is_shipped_pylcm_module_name(value_type.__module__)
    )


def _is_closed_direct_type(value: type[_Reachable]) -> bool:
    """Whether a class consumed directly enters the digest by identity alone.

    Builtin and versioned numeric-library classes are sealed by their library
    versions, and so is every class a shipped pylcm module defines: its
    implementation is fixed by the separately checked pylcm version, so its name
    is its identity. Any other class binds behaviour the digest cannot see.
    """
    return (
        _contains_identity(value=value, candidates=_BUILTIN_TYPE_OBJECTS)
        or _contains_identity(value=value, candidates=_TRUSTED_DIRECT_TYPE_OBJECTS)
        or _is_versioned_numeric_library_type(value)
        or _is_shipped_pylcm_type(value)
    )


def _is_shipped_pylcm_type(value: type[_Reachable]) -> bool:
    """Whether a class is the object a shipped pylcm module binds at its name.

    A class's `__module__` and `__qualname__` are writable, so the claim alone
    proves nothing: the module named must be one pylcm ships, and walking the
    qualified name through that module must arrive at this very class object.
    """
    module = sys.modules.get(value.__module__)
    if not isinstance(module, types.ModuleType) or not _is_shipped_pylcm_module(module):
        return False
    resolved: _Reachable = module
    for part in value.__qualname__.split("."):
        try:
            resolved = inspect.getattr_static(resolved, part)
        except AttributeError:
            return False
    return resolved is value


def _is_shipped_pylcm_module(module: types.ModuleType) -> bool:
    """Whether a module object is one of the pylcm packages' own source modules."""
    if not _is_shipped_pylcm_module_name(module.__name__):
        return False
    origin = getattr(getattr(module, "__spec__", None), "origin", None)
    if not isinstance(origin, str):
        return False
    resolved_origin = str(pathlib.Path(origin).resolve())
    return resolved_origin.startswith(_SHIPPED_PYLCM_PACKAGE_ROOTS)


def _dataclasses_field_marker_name(value: _Reachable) -> str | None:
    """Return the stable name of one exact stdlib dataclass field marker."""
    return next(
        (name for name, marker in _DATACLASSES_FIELD_MARKERS if value is marker),
        None,
    )


def _validate_receiver_namespace(value: _Reachable) -> None:
    """Refuse dynamic namespaces before reading a receiver's dictionary."""
    descriptor = inspect.getattr_static(type(value), "__dict__", None)
    if descriptor is None or isinstance(
        descriptor, types.GetSetDescriptorType | types.MemberDescriptorType
    ):
        return
    msg = "Unsupported durable receiver state: dynamic receiver __dict__."
    raise TypeError(msg)


def _instance_namespace(value: _Reachable) -> dict[str, _Reachable] | None:  # noqa: IMM001 - Python: the instance `__dict__` itself
    """Read ordinary instance state without running user-defined accessors."""
    _validate_receiver_namespace(value)
    try:
        return object.__getattribute__(value, "__dict__")
    except AttributeError:
        return None


def _validate_static_attribute_access(
    *,
    value: _Reachable,
    path: tuple[str, ...],
) -> None:
    """Reject lookup hooks whose runtime value static inspection cannot reproduce."""
    if isinstance(value, types.ModuleType):
        accessor = inspect.getattr_static(type(value), "__getattribute__", None)
        if accessor is types.ModuleType.__getattribute__:
            return
        dotted = ".".join(path)
        msg = (
            "Cannot durably fingerprint dynamic module attribute lookup on "
            f"{type(value).__module__}.{type(value).__qualname__} at referenced "
            f"attribute {dotted!r}."
        )
        raise TypeError(msg)
    value_type = type(value)
    accessor = inspect.getattr_static(value_type, "__getattribute__", None)
    standard_accessor = (
        type.__getattribute__ if isinstance(value, type) else object.__getattribute__
    )
    if accessor is not standard_accessor:
        dotted = ".".join(path)
        msg = (
            "Cannot durably fingerprint dynamic attribute lookup on "
            f"{value_type.__module__}.{value_type.__qualname__} at referenced "
            f"attribute {dotted!r}."
        )
        raise TypeError(msg)


def _bind_referenced_member(
    *,
    value: _Reachable,
    attribute: str,
    member: _Reachable,
    path: tuple[str, ...],
) -> _Reachable:
    """Apply only descriptor bindings whose semantics can be inspected statically."""
    binding_context = _descriptor_binding_context(
        value=value,
        attribute=attribute,
        member=member,
    )
    if binding_context is None:
        # A descriptor stored in an instance dictionary is an ordinary value:
        # Python does not invoke its ``__get__`` protocol there.
        return member

    binding_instance, binding_owner = binding_context
    resolved = member
    if type(member) is staticmethod:
        resolved = member.__func__
    elif type(member) is classmethod and inspect.isfunction(member.__func__):
        resolved = types.MethodType(member.__func__, binding_owner)
    elif inspect.isfunction(member):
        resolved = (
            member
            if binding_instance is None
            else types.MethodType(member, binding_instance)
        )
    elif (
        type(member) is types.MethodDescriptorType
        and binding_instance is not None
        and _has_exact_type(value=binding_instance, candidates=_BUILTIN_TYPE_OBJECTS)
    ):
        # Exact built-in descriptors have interpreter-sealed binding semantics.
        resolved = member.__get__(binding_instance, binding_owner)
    elif (
        isinstance(member, types.MemberDescriptorType) and binding_instance is not None
    ):
        try:
            resolved = member.__get__(binding_instance, binding_owner)
        except AttributeError as error:
            dotted = ".".join(path)
            msg = (
                "Cannot durably fingerprint unset slot at referenced attribute "
                f"{dotted!r}."
            )
            raise TypeError(msg) from error
    elif (
        metadata := _read_array_metadata(
            binding_instance=binding_instance, attribute=attribute, member=member
        )
    ) is not _NOT_ARRAY_METADATA:
        resolved = metadata
    elif inspect.getattr_static(type(member), "__get__", None) is not None:
        dotted = ".".join(path)
        descriptor_type = f"{type(member).__module__}.{type(member).__qualname__}"
        msg = (
            "Cannot durably fingerprint dynamic descriptor "
            f"{descriptor_type} at referenced attribute {dotted!r}."
            f"{_constant_hint(value)}"
        )
        raise TypeError(msg)
    return resolved


def _constant_hint(value: _Reachable) -> str:
    """Say how a function can use a number that it computes from a class."""
    if not isinstance(value, type):
        return ""
    name = value.__name__
    example = (
        f", for example `N_{name.strip('_').upper()} = len(fields({name}))`"
        if dataclasses.is_dataclass(value)
        else ""
    )
    return (
        f" Compute what the function needs from {name} outside the function and "
        f"use the constant inside it{example}."
    )


def _read_array_metadata(
    *,
    binding_instance: _Reachable | None,
    attribute: str,
    member: _Reachable,
) -> tuple[int, ...] | int | np.dtype | Literal[_NotArrayMetadata.NOT_ARRAY_METADATA]:
    """Read shape metadata an array constant already fixes, else the sentinel.

    `shape`, `size`, `ndim` and `dtype` of a JAX or NumPy array are functions of the
    array itself, and the reference already digests that array, so binding them
    contributes no state the fingerprint does not already cover.

    The array type's own descriptor is the thing being trusted, not the attribute
    name: JAX's array type accepts attribute assignment, so a descriptor called
    `size` is not by itself a promise about what it computes. The bound value is
    therefore required to be the metadata it claims to be, and anything else falls
    through to the refusal that covers dynamic descriptors in general.
    """
    expected = _ARRAY_METADATA_READS.get(attribute)
    if expected is None or not isinstance(binding_instance, Array | np.ndarray):
        return _NOT_ARRAY_METADATA
    if not isinstance(member, property | types.GetSetDescriptorType):
        return _NOT_ARRAY_METADATA
    try:
        resolved = member.__get__(binding_instance, type(binding_instance))
    except AttributeError, TypeError, ValueError:
        return _NOT_ARRAY_METADATA
    if attribute == "shape":
        readable = isinstance(resolved, tuple) and all(
            type(entry) is int for entry in resolved
        )
    else:
        readable = isinstance(resolved, expected)
    return resolved if readable else _NOT_ARRAY_METADATA


def _descriptor_binding_context(
    *,
    value: _Reachable,
    attribute: str,
    member: _Reachable,
) -> tuple[_Reachable | None, type[_Reachable]] | None:
    """Return the standard descriptor arguments when ``member`` comes from a type."""
    if not isinstance(value, type):
        instance_state = _instance_namespace(value)
        if isinstance(instance_state, Mapping) and (
            instance_state.get(attribute, _MISSING) is member
        ):
            return None
        for owner in type(value).__mro__:
            if owner.__dict__.get(attribute, _MISSING) is member:
                return value, type(value)
        return None

    for owner in value.__mro__:
        if owner.__dict__.get(attribute, _MISSING) is member:
            return None, value
    for owner in type(value).__mro__:
        if owner.__dict__.get(attribute, _MISSING) is member:
            return value, type(value)
    return None


def _bound_method_receiver_name(function: types.FunctionType) -> str:
    """Return the positional receiver name for one Python bound method."""
    if function.__code__.co_argcount < 1:
        msg = (
            "Cannot durably fingerprint bound method "
            f"{function.__module__}.{function.__qualname__}: no receiver argument."
        )
        raise TypeError(msg)
    return function.__code__.co_varnames[0]


def _is_annotationlib_thunk(code: types.CodeType) -> bool:
    """Whether code is Python 3.14's generated lazy-annotation evaluator."""
    return code.co_name == "__annotate__"


def _beartype_local_annotation_guard_offsets(
    instructions: tuple[dis.Instruction, ...],
) -> frozenset[int]:
    """Locate exact straight-line local-annotation guards injected by beartype."""
    guarded: set[int] = set()
    branch_opcodes = frozenset((*dis.hasjabs, *dis.hasjrel))
    terminators = {
        "POP_TOP",
        "RAISE_VARARGS",
        "RERAISE",
        "RETURN_CONST",
        "RETURN_VALUE",
        "YIELD_VALUE",
    }
    for start, instruction in enumerate(instructions):
        if (
            instruction.opname != "LOAD_GLOBAL"
            or instruction.argval != "__die_if_unbearable_beartype__"
            or instruction.is_jump_target
        ):
            continue

        for end in range(start + 1, len(instructions)):
            following = instructions[end]
            if (
                following.is_jump_target
                or following.opcode in branch_opcodes
                or following.opname in terminators
            ):
                break
            if following.opname in {"CALL", "CALL_KW"}:
                pop = end + 1
                if (
                    pop < len(instructions)
                    and instructions[pop].opname == "POP_TOP"
                    and not instructions[pop].is_jump_target
                ):
                    guarded.update(
                        item.offset for item in instructions[start : pop + 1]
                    )
                break
            if following.opname.startswith("CALL"):
                break
    return frozenset(guarded)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ReceiverReads:
    """Closed dependency projection of one Python receiver argument."""

    paths: frozenset[tuple[str, ...]]
    class_fields: frozenset[str]
    helpers: tuple[types.FunctionType, ...]
    full: bool


def _receiver_reads(
    *, receiver: _Reachable, function: types.FunctionType, ignore_beartype_guards: bool
) -> _ReceiverReads:
    """Require a known consumer for every load of the first argument.

    An attribute consumes the last operand of a fused load. Passing a receiver
    as a value instead requires a proven call target and argument position.
    Helpers are traversed as bound methods, so the same rules and cycle guards
    apply transitively. Never guess a consumer across a control-flow join.
    """
    name = _bound_method_receiver_name(function)
    instructions = tuple(dis.get_instructions(function))
    ignored = (
        _beartype_local_annotation_guard_offsets(instructions)
        if ignore_beartype_guards
        else frozenset()
    )
    paths: set[tuple[str, ...]] = set()
    class_fields: set[str] = set()
    helpers: list[types.FunctionType] = []
    full = False
    for index, instruction in enumerate(instructions):
        loaded = _loaded_local_names(instruction)
        if name not in loaded or instruction.offset in ignored:
            continue
        if name in loaded[:-1]:
            raise _unsupported_receiver(function)
        path = _receiver_attribute_path(instructions[index + 1 :])
        if path:
            if path[0] == "__class__":
                if len(path) == 1:
                    raise _unsupported_receiver(function)
                class_fields.add(path[1])
            else:
                paths.add(path)
            continue
        target = _receiver_consumer(
            receiver=receiver, function=function, instructions=instructions, index=index
        )
        if target == "class":
            # Resolve the selected field, including inherited data, before
            # methods on the field (e.g. dict.values) can obscure the read.
            path = _receiver_attribute_path(instructions[index + 2 :])
            if not path:
                raise _unsupported_receiver(function)
            class_fields.add(path[0])
        elif isinstance(target, types.FunctionType):
            helpers.append(target)
        else:
            full = True
    return _ReceiverReads(
        paths=frozenset(paths),
        class_fields=frozenset(class_fields),
        helpers=tuple(helpers),
        full=full,
    )


def _receiver_attribute_path(
    instructions: tuple[dis.Instruction, ...],
) -> tuple[str, ...]:
    names: list[str] = []
    for op in instructions:
        if op.opname not in {"LOAD_ATTR", "LOAD_METHOD"} or op.is_jump_target:
            break
        names.append(str(op.argval))
    return tuple(names)


def _unsupported_receiver(function: types.FunctionType) -> TypeError:
    return TypeError(
        f"Unsupported durable receiver use in {function.__qualname__}: "
        "use named attributes, vars(receiver) or a static type(receiver).field."
    )


def _receiver_consumer(
    *,
    receiver: _Reachable,
    function: types.FunctionType,
    instructions: tuple[dis.Instruction, ...],
    index: int,
) -> types.FunctionType | Literal["class", "full"]:
    """Recognize direct receiver dispatch and exact unary function application."""
    load = instructions[index]
    call = instructions[index + 1]
    if call.opname == "PUSH_NULL" and not call.is_jump_target:
        # The receiver itself is invoked. Its __call__ is part of the full walk.
        return "full"
    target = instructions[index - 1]
    if (
        len(_loaded_local_names(load)) != 1
        or load.is_jump_target
        or target.opname != "LOAD_GLOBAL"
        or not ((target.arg or 0) & 1)
        or call.is_jump_target
        or call.opname != "CALL"
        or call.arg != 1
    ):
        raise _unsupported_receiver(function)
    consumer = _resolved_global(function=function, instruction=target)
    if consumer is _BUILTIN_TYPE:
        return "class"
    if consumer is _BUILTIN_VARS:
        _validate_namespace_read(
            receiver=receiver, function=function, instructions=instructions, index=index
        )
        return "full"
    if type(consumer) is types.FunctionType and consumer.__code__.co_argcount == 1:
        return consumer
    raise _unsupported_receiver(function)


def _resolved_global(
    *, function: types.FunctionType, instruction: dis.Instruction
) -> _Reachable:
    name = str(instruction.argval)
    return function.__globals__.get(name, function.__builtins__.get(name))


def _validate_namespace_read(
    *,
    receiver: _Reachable,
    function: types.FunctionType,
    instructions: tuple[dis.Instruction, ...],
    index: int,
) -> None:
    """A namespace must not leak an alias carrying unprojected class state.

    Arbitrary consumers may see closed data. With back-references we require
    a proven observation of a closed entry. In both cases the executable walk
    still binds the whole ordered namespace, including its cycle anchors.
    """
    _validate_static_attribute_access(value=receiver, path=("__dict__",))
    namespace = _instance_namespace(receiver)
    if type(namespace) is not dict:
        raise _unsupported_receiver(function)
    if _namespace_data(namespace):
        return
    view = _first_namespace_view(
        function=function, instructions=instructions, index=index
    )
    if view is None:
        raise _unsupported_receiver(function)
    key, entry = next(iter(namespace.items()))
    if view != "values" and not _namespace_data(key):
        raise _unsupported_receiver(function)
    if view != "keys" and not _namespace_data(entry):
        raise _unsupported_receiver(function)


def _namespace_data(value: _Reachable) -> bool:
    """Only acyclic trees of data can escape as arbitrary namespace observations."""
    if not _is_closed_terminal_reference(value=value):
        return False
    if isinstance(value, tuple | list | frozenset | set):
        return all(_namespace_data(item) for item in value)
    if isinstance(value, Mapping):
        return all(_namespace_data(item) for pair in value.items() for item in pair)
    return (
        value is None
        or _has_exact_type(
            value=value, candidates=(bool, int, float, str, bytes, Fraction)
        )
        or isinstance(value, Array | np.ndarray | np.generic)
    )


def _first_namespace_view(
    *,
    function: types.FunctionType,
    instructions: tuple[dis.Instruction, ...],
    index: int,
) -> str | None:
    """Recognize a straight-line first-element observation on an exact dict."""
    outer_index = index - 3
    if outer_index < 0 or index + 5 >= len(instructions):
        return None
    outer, inner = instructions[outer_index : index - 1]
    if any(op.is_jump_target for op in instructions[index - 2 : index + 6]):
        return None
    for target, expected in ((outer, _BUILTIN_NEXT), (inner, _BUILTIN_ITER)):
        if (
            target.opname != "LOAD_GLOBAL"
            or not ((target.arg or 0) & 1)
            or _resolved_global(function=function, instruction=target) is not expected
        ):
            return None
    view = instructions[index + 2]
    calls = instructions[index + 3 : index + 6]
    if (
        view.opname == "LOAD_ATTR"
        and (view.arg or 0) & 1
        and view.argval in {"keys", "items", "values"}
        and all(op.opname == "CALL" for op in calls)
        and tuple(op.arg for op in calls) == (0, 1, 1)
    ):
        return str(view.argval)
    return None


def _validate_namespace_consumers(
    *, function: types.FunctionType, code: types.CodeType, bound: bool
) -> None:
    """Check namespace consumers independently of how a subject is carried.

    Only direct function bindings get a raw-key projection. The first
    argument of a bound method has its own receiver proof. Inspecting an
    unknown value can otherwise reveal metadata lost on a normalized visit,
    even if that visit ended at a memo or active-cycle reference.
    """
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType) and not _is_annotationlib_thunk(
            constant
        ):
            _validate_namespace_consumers(function=function, code=constant, bound=False)
    if function.__builtins__ is builtins.__dict__ and _NAMESPACE_NAMES.isdisjoint(
        code.co_names
    ):
        return
    instructions = tuple(dis.get_instructions(code))
    for index, op in enumerate(instructions):
        if op.opname in {"LOAD_ATTR", "LOAD_METHOD", "IMPORT_FROM"}:
            if op.argval in _FUNCTION_METADATA or op.argval in {
                "__getattribute__",
                "getattr",
                "vars",
            }:
                raise _unsupported_namespace(function)
            if op.argval == "__dict__":
                _require_namespace_subject(
                    function=function,
                    instructions=instructions,
                    index=index - 1,
                    bound=bound,
                )
        elif op.opname in {"LOAD_GLOBAL", "LOAD_NAME"}:
            _validate_namespace_global(
                function=function, instructions=instructions, index=index, bound=bound
            )


def _validate_namespace_global(
    *,
    function: types.FunctionType,
    instructions: tuple[dis.Instruction, ...],
    index: int,
    bound: bool,
) -> None:
    op = instructions[index]
    target = _resolved_global(function=function, instruction=op)
    if target is _BUILTIN_VARS:
        if not (op.arg or 0) & 1:
            raise _unsupported_namespace(function)
        _require_namespace_subject(
            function=function,
            instructions=instructions,
            index=index + 1,
            bound=bound,
        )
    elif target is _BUILTIN_GETATTR and not _ordinary_getattr(
        instructions=instructions, index=index
    ):
        if bound:
            raise _unsupported_receiver(function)
        raise _unsupported_namespace(function)


_NAMESPACE_NAMES = _FUNCTION_METADATA | {
    "vars",
    "getattr",
    "__dict__",
    "__getattribute__",
}


def _unsupported_namespace(function: types.FunctionType) -> TypeError:
    return TypeError(
        f"Unsupported durable callback namespace access in {function.__qualname__}: "
        "use named fields or observe the keys of a directly bound function."
    )


def _ordinary_getattr(*, instructions: tuple[dis.Instruction, ...], index: int) -> bool:
    """A fixed ordinary field name cannot select the raw namespace."""
    if index + 3 >= len(instructions):
        return False
    target, subject, name = instructions[index : index + 3]
    loads = {"LOAD_DEREF", "LOAD_GLOBAL", "LOAD_FAST", "LOAD_FAST_BORROW"}
    if (
        not (target.arg or 0) & 1
        or subject.opname not in loads
        or name.opname != "LOAD_CONST"
        or type(name.argval) is not str
        or name.argval in _NAMESPACE_NAMES
    ):
        return False
    # Without a proven call boundary, the apparent literal might instead be
    # a subscript on the subject. Allow a simple value or unary default.
    end = index + 3
    default = instructions[end]
    arity = _GETATTR_WITHOUT_DEFAULT
    if default.opname in loads or default.opname in {
        "LOAD_CONST",
        "LOAD_COMMON_CONSTANT",
        "LOAD_SMALL_INT",
    }:
        arity = _GETATTR_WITH_DEFAULT
        end += 1
        if default.opname == "LOAD_GLOBAL" and (default.arg or 0) & 1:
            if (
                end + 2 >= len(instructions)
                or instructions[end].opname not in loads
                or instructions[end + 1].opname != "CALL"
                or instructions[end + 1].arg != 1
            ):
                return False
            end += 2
    return (
        end < len(instructions)
        and instructions[end].opname == "CALL"
        and instructions[end].arg == arity
        and not any(op.is_jump_target for op in instructions[index + 1 : end + 1])
    )


def _require_namespace_subject(
    *,
    function: types.FunctionType,
    instructions: tuple[dis.Instruction, ...],
    index: int,
    bound: bool,
) -> None:
    load = instructions[index]
    if bound and _loaded_local_names(load) == (_bound_method_receiver_name(function),):
        if any(
            op.opname.startswith("STORE_")
            and (
                op.argval == load.argval
                or (isinstance(op.argval, tuple) and load.argval in op.argval)
            )
            for op in instructions
        ):
            raise _unsupported_namespace(function)
        following = instructions[index + 1]
        if (following.opname == "CALL" and following.arg == 1) or (
            following.opname == "LOAD_ATTR" and following.argval == "__dict__"
        ):
            return
        raise _unsupported_namespace(function)
    if load.opname == "LOAD_GLOBAL" and load.argval in function.__globals__:
        subject = function.__globals__[load.argval]
    elif (
        load.opname == "LOAD_DEREF"
        and function.__closure__ is not None
        and load.argval in function.__code__.co_freevars
    ):
        slot = function.__code__.co_freevars.index(load.argval)
        subject = function.__closure__[slot].cell_contents
    else:
        raise _unsupported_namespace(function)
    if type(subject) is not types.FunctionType or not _is_key_observation(
        function=function, instructions=instructions, index=index
    ):
        raise _unsupported_namespace(function)


def _reads_function_keys(
    *, function: types.FunctionType, code: types.CodeType, name: str
) -> bool:
    """Classify every load of a function carrying normalized cache metadata."""
    instructions = tuple(dis.get_instructions(code))
    observed = False
    for index, load in enumerate(instructions):
        if load.argval != name or load.opname not in {
            "LOAD_GLOBAL",
            "LOAD_NAME",
            "LOAD_DEREF",
            "LOAD_CLASSDEREF",
            "LOAD_FROM_DICT_OR_DEREF",
        }:
            continue
        following = instructions[index + 1]
        if (load.opname == "LOAD_GLOBAL" and (load.arg or 0) & 1) or (
            following.opname == "PUSH_NULL" and not following.is_jump_target
        ):
            continue
        if (
            following.opname == "LOAD_ATTR"
            and following.argval != "__dict__"
            and not following.is_jump_target
        ):
            continue
        if not _is_key_observation(
            function=function, instructions=instructions, index=index
        ):
            raise TypeError(
                f"Unsupported durable callback use in {function.__qualname__}: "
                f"cannot seal a possible metadata payload read through {name!r}."
            )
        observed = True
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType) and not _is_annotationlib_thunk(
            constant
        ):
            observed |= _reads_function_keys(
                function=function, code=constant, name=name
            )
    return observed


def _is_key_observation(
    *,
    function: types.FunctionType,
    instructions: tuple[dis.Instruction, ...],
    index: int,
) -> bool:
    """Prove that a direct consumer can observe keys but no cache payload."""
    op = instructions[index + 1]
    if op.opname == "LOAD_ATTR" and op.argval == "__dict__":
        start = index - 1
    elif (
        op.opname == "CALL"
        and op.arg == 1
        and _is_global_call(
            function=function,
            target=instructions[index - 1],
            consumers=(_BUILTIN_VARS,),
        )
    ):
        start = index - 2
    else:
        return False
    if start < 0 or index + 2 >= len(instructions):
        return False
    call = instructions[index + 2]
    return (
        call.opname == "CALL"
        and call.arg == 1
        and not any(op.is_jump_target for op in instructions[start + 1 : index + 3])
        and _is_global_call(
            function=function, target=instructions[start], consumers=_KEY_OBSERVERS
        )
    )


def _is_global_call(
    *,
    function: types.FunctionType,
    target: dis.Instruction,
    consumers: tuple[_Reachable, ...],
) -> bool:
    return (
        target.opname == "LOAD_GLOBAL"
        and bool((target.arg or 0) & 1)
        and _contains_identity(
            value=_resolved_global(function=function, instruction=target),
            candidates=consumers,
        )
    )


def _referenced_closure_attribute_paths(  # noqa: C901
    *,
    code: types.CodeType,
    ignore_beartype_guards: bool = False,
) -> frozendict[str, frozenset[tuple[str, ...]]]:
    """Collect static attribute chains rooted at closure-cell loads."""
    collected: dict[str, set[tuple[str, ...]]] = {}
    instructions = tuple(dis.get_instructions(code))
    ignored_offsets = (
        _beartype_local_annotation_guard_offsets(instructions)
        if ignore_beartype_guards
        else frozenset()
    )
    for index, instruction in enumerate(instructions):
        if instruction.offset in ignored_offsets:
            continue
        if instruction.opname not in {
            "LOAD_DEREF",
            "LOAD_CLASSDEREF",
            "LOAD_FROM_DICT_OR_DEREF",
        }:
            continue
        name = str(instruction.argval)
        attributes: list[str] = []
        for following in instructions[index + 1 :]:
            if following.offset in ignored_offsets:
                break
            if following.opname not in {"LOAD_ATTR", "LOAD_METHOD"}:
                break
            attributes.append(str(following.argval))
        collected.setdefault(name, set()).add(tuple(attributes))

    for constant in code.co_consts:
        if not isinstance(constant, types.CodeType):
            continue
        if _is_annotationlib_thunk(constant):
            continue
        nested = _referenced_closure_attribute_paths(
            code=constant,
            ignore_beartype_guards=ignore_beartype_guards,
        )
        for name, paths in nested.items():
            collected.setdefault(name, set()).update(paths)
    return frozendict({name: frozenset(paths) for name, paths in collected.items()})


def _loaded_local_names(instruction: dis.Instruction) -> tuple[str, ...]:
    """Return local/cell names pushed by one regular or fused load opcode."""
    if instruction.opname == "STORE_FAST_LOAD_FAST":
        # The first operand is a destination, only the second is read.
        return (str(instruction.argval[1]),)
    is_local_load = instruction.opname.startswith("LOAD_FAST")
    is_cell_load = instruction.opname in {
        "LOAD_DEREF",
        "LOAD_CLASSDEREF",
        "LOAD_FROM_DICT_OR_DEREF",
    }
    if not is_local_load and not is_cell_load:
        return ()
    value = instruction.argval
    if isinstance(value, tuple):
        return tuple(str(name) for name in value)
    return (str(value),)


def _referenced_global_attribute_paths(  # noqa: C901
    *,
    code: types.CodeType,
    ignore_beartype_guards: bool = False,
) -> frozendict[str, frozenset[tuple[str, ...]]]:
    """Collect each global plus consecutive module attribute chains it reads."""
    collected: dict[str, set[tuple[str, ...]]] = {}
    instructions = tuple(dis.get_instructions(code))
    ignored_offsets = (
        _beartype_local_annotation_guard_offsets(instructions)
        if ignore_beartype_guards
        else frozenset()
    )
    for index, instruction in enumerate(instructions):
        if instruction.offset in ignored_offsets:
            continue
        if instruction.opname not in {"LOAD_GLOBAL", "LOAD_NAME"}:
            continue
        name = str(instruction.argval)
        attributes: list[str] = []
        for following in instructions[index + 1 :]:
            if following.offset in ignored_offsets:
                break
            if following.opname not in {"LOAD_ATTR", "LOAD_METHOD"}:
                break
            attributes.append(str(following.argval))
        collected.setdefault(name, set()).add(tuple(attributes))

    for constant in code.co_consts:
        if not isinstance(constant, types.CodeType):
            continue
        if _is_annotationlib_thunk(constant):
            continue
        nested = _referenced_global_attribute_paths(
            code=constant,
            ignore_beartype_guards=ignore_beartype_guards,
        )
        for name, paths in nested.items():
            collected.setdefault(name, set()).update(paths)

    return frozendict({name: frozenset(paths) for name, paths in collected.items()})


def _semantic_sort_key(value: _Reachable) -> tuple[str, str]:
    """Return the ordering key of a member of an unordered declaration container."""
    return _member_sort_key(value=value, executable=False)


def _executable_sort_key(value: _Reachable) -> tuple[str, str]:
    """Return the ordering key of a member of a set a callback can observe."""
    return _member_sort_key(value=value, executable=True)


def _member_sort_key(*, value: _Reachable, executable: bool) -> tuple[str, str]:
    """Return the ordering key of a member of an unordered container.

    Args:
        value: The member.
        executable: Whether the member is emitted in executable context.

    Returns:
        The member's type name and the digest of what is emitted for it.

    Raises:
        TypeError: If the member has no durable fingerprint.
    """
    type_name = f"{type(value).__module__}.{type(value).__qualname__}"
    hasher = _SemanticHasher()
    try:
        hasher.visit(value=value, executable=executable)
    except TypeError as error:
        msg = (
            "Cannot order a member of an unordered container: a member of type "
            f"{type_name} has no durable fingerprint ({error})"
        )
        raise TypeError(msg) from error
    return type_name, hasher.hexdigest()


__all__ = [
    "ModelStructureFingerprint",
    "SealedBinding",
    "fingerprint_model",
    "fingerprint_model_programs",
    "fingerprint_model_structure",
    "fingerprint_solution_support",
    "project_solution_params",
    "solution_param_projection",
]
