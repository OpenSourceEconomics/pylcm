"""Collision-focused tests for durable solution fingerprints."""

import dataclasses
import inspect
import itertools
from abc import ABCMeta
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from functools import partial, singledispatch
from types import CodeType, FunctionType, ModuleType, SimpleNamespace
from typing import ClassVar, Protocol, TypeAliasType, TypedDict, Unpack, cast

import dags.exceptions as dags_exceptions
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import pytest
from dags import concatenate_functions

import lcm.grids as grid_declarations
import lcm.model as lcm_model
from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.constraints.ir import And
from _lcm.egm.query_data import QueryNodeKind
from _lcm.engine import Regime as EngineRegime
from _lcm.grids.categorical import DataclassInstance
from _lcm.identity_transition import _IdentityTransition
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.regime_building import schedules
from _lcm.regime_law import RegimeLaws, bind_regime_law
from _lcm.solution import fingerprint as fingerprints
from _lcm.solution.contract import UserRegimesMapping
from _lcm.time import TimeAxis
from _lcm.typing import (
    EconFunction,
    EconFunctionArg,
    FlatParams,
    FlatRegimeParams,
    RegimeNamesToIds,
    TransitionFunction,
)
from _lcm.utils.functools import _PositionalAdapter, allow_args
from lcm import (
    AgeGrid,
    Decoupled,
    DiscreteGrid,
    InitialNodes,
    LinearExpectation,
    LinSpacedGrid,
    Phased,
    case_boundary,
    categorical,
    ref,
)
from lcm.case_piece import CaseBoundary
from lcm.exceptions import ModelInitializationError
from lcm.execution import (
    ExecutionConfig,
    InvariantBlockSchedule,
    WidthSearch,
    WidthSearchPolicy,
)
from lcm.regime import FunctionEntry, StateTransitionEntry
from lcm.regime import Regime as UserRegime
from lcm.shocks import GaussHermite, Normal, Product, ShockGroup
from lcm.solver_api import (
    ArtifactChannel,
    ArtifactDescriptor,
    ArtifactKey,
    AxisDescriptor,
    AxisRole,
    PersistencePolicy,
    SolverExecutionCapabilities,
    SolverIdentity,
)
from lcm.solvers import (
    DCEGM,
    SolutionKernels,
    Solver,
    SolverBuildContext,
)
from lcm.typing import (
    ContinuousState,
    FloatND,
    FunctionName,
    IntND,
    RegimeName,
    ScalarInt,
    StateName,
    UserFunction,
)
from tests.test_models.taste_shocks_toy import (
    get_model as get_toy_model,
)
from tests.test_models.taste_shocks_toy import (
    get_params as get_toy_params,
)


def _next_regime_code() -> int:
    """Stand in for the law of a non-terminal regime."""
    return 0


_NON_TERMINAL_LAW = bind_regime_law(transition=_next_regime_code)


@categorical(ordered=False)
class _LowHigh:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=False)
class _HighLow:
    high: ScalarInt
    low: ScalarInt


@categorical(ordered=True)
class _OrderedLowHigh:
    low: ScalarInt
    high: ScalarInt


_GLOBAL_OFFSET = 1
_CE_OFFSET = 1
_SPOOFED_CE_OFFSET = 1
_LIST_APPEND_DEPENDENCY = [1]
_HELPER_MODULE = ModuleType("tests.fingerprint_helper")
_HELPER_MODULE.OFFSET = 1  # ty: ignore[missing-attribute]


def _module_utility_a(value: int) -> int:
    return value + 1


def _module_utility_b(value: int) -> int:
    return value + 2


# keyword-only-exempt: library-callback=builtins.classmethod
def _module_class_utility_a(
    cls: type[_DynamicMethodDescriptorDependency],  # noqa: ARG001
    value: int,
) -> int:
    return value + 1


_HELPER_MODULE.utility = _module_utility_a  # ty: ignore[missing-attribute]


class _DynamicModuleDependency(ModuleType):
    live_offset = 1

    def __getattribute__(self, name: str) -> object:  # noqa: PAN001 - Python attribute lookup may return any bound value.
        if name == "OFFSET":
            return type(self).live_offset
        return super().__getattribute__(name)


_DYNAMIC_HELPER_MODULE = _DynamicModuleDependency("tests.dynamic_fingerprint_helper")
_DYNAMIC_HELPER_MODULE.OFFSET = 0  # ty: ignore[missing-attribute]


class _ClassDependency:
    utility = staticmethod(_module_utility_a)
    profiling_epoch = 1


@dataclass
class _ObjectDependency:
    offset: int
    profiling_epoch: int


_OBJECT_DEPENDENCY = _ObjectDependency(offset=1, profiling_epoch=1)


@dataclass
class _ObjectMethodDependency:
    offset: int
    profiling_epoch: int

    def utility(self, value: int) -> int:
        return value + self.offset


_OBJECT_METHOD_DEPENDENCY = _ObjectMethodDependency(offset=1, profiling_epoch=1)
_HELPER_MODULE.object_dependency = _OBJECT_METHOD_DEPENDENCY  # ty: ignore[missing-attribute]


class _StatelessObjectMethodDependency:
    offset = 1

    def utility(self, value: int) -> int:
        return value + self.offset


_STATELESS_OBJECT_METHOD_DEPENDENCY = _StatelessObjectMethodDependency()


class _ClassClosureMethodDependency:
    offset = 1

    def utility(self, value: int) -> int:
        return value + __class__.offset


_CLASS_CLOSURE_METHOD_DEPENDENCY = _ClassClosureMethodDependency()


class _BaseMethodDependency:
    def utility(self, value: int) -> int:
        return value + 1


class _SuperMethodDependency(_BaseMethodDependency):
    def utility(self, value: int) -> int:
        return super().utility(value)


_SUPER_METHOD_DEPENDENCY = _SuperMethodDependency()


class _ClassMethodDependency:
    offset = 1
    profiling_epoch = 1

    @classmethod
    def utility(cls, value: int) -> int:
        return value + cls.offset


class _MetaClassMethodDependency(type):  # noqa: LCM002 - Metaclass fixture requires the runtime built-in base.
    offset = 1

    @classmethod
    def utility(cls, value: int) -> int:
        return value + cls.offset


class _ClassUsingMeta(metaclass=_MetaClassMethodDependency):
    offset = 100


class _RecursiveClassDependency:
    offset = 1

    @staticmethod
    def utility(value: int) -> int:
        if value:
            return _RecursiveClassDependency.utility(value - 1)
        return value + _RecursiveClassDependency.offset


class _DynamicDescriptor:
    # keyword-only-exempt: library-callback=builtins.object.__getattribute__
    def __get__(self, instance: object, owner: type[object]) -> int:  # noqa: PAN001 - Descriptor protocol accepts arbitrary instances and classes.
        return 1


class _DescriptorDependency:
    dynamic = _DynamicDescriptor()


class _DynamicStaticMethod(staticmethod):
    # keyword-only-exempt: library-callback=builtins.staticmethod.__get__
    def __get__(
        self,
        instance: object,  # noqa: PAN001 - Descriptor protocol accepts arbitrary instances.
        owner: type[object] | None = None,
    ) -> Callable[[int], int]:
        return _module_utility_b


class _DynamicClassMethod(classmethod):
    # keyword-only-exempt: library-callback=builtins.classmethod.__get__
    def __get__(
        self,
        instance: object,  # noqa: PAN001 - Descriptor protocol accepts arbitrary instances.
        owner: type[object] | None = None,
    ) -> Callable[[int], int]:
        return _module_utility_b


class _DynamicMethodDescriptorDependency:
    static_utility = _DynamicStaticMethod(_module_utility_a)
    class_utility = _DynamicClassMethod(_module_class_utility_a)


class _CustomLookupDependency:
    value = 1

    def __getattribute__(self, name: str) -> object:  # noqa: PAN001 - Python attribute lookup may return any bound value.
        if name == "value":
            return 2
        return object.__getattribute__(self, name)


_CUSTOM_LOOKUP_DEPENDENCY = _CustomLookupDependency()


class _DirectClassDependency:
    def __init__(self, value: int) -> None:
        self.value = value


_HELPER_MODULE.DirectClass = _DirectClassDependency  # ty: ignore[missing-attribute]


class _DirectCallableClassDependency:
    offset = 1

    def __new__(cls, value: int) -> int:
        return value + cls.offset


class _AnnotationOnlyDependency:
    metadata = 1


class _ModuleCallableDependency:
    def __call__(self, value: int) -> int:
        return value + 1


_ModuleCallableDependency.__module__ = "jax.numpy"
_HELPER_MODULE.callable_dependency = (  # ty: ignore[missing-attribute]
    _ModuleCallableDependency()
)
_OPAQUE_CALLABLE_DEPENDENCY = staticmethod(_module_utility_a)


class _SpoofedBuiltinClassDependency:
    def __init__(self, value: int) -> None:
        self.value = value


_SpoofedBuiltinClassDependency.__module__ = "builtins"


class _BuiltinEqualitySpoofMeta(type):  # noqa: LCM002 - Metaclass fixture requires the runtime built-in base.
    def __hash__(cls) -> int:
        return hash(int)

    def __eq__(cls, other: object) -> bool:
        return cls is other or other is int


class _EqualitySpoofedBuiltinClassDependency(metaclass=_BuiltinEqualitySpoofMeta):
    pass


class _DirectObjectDependency:
    def __add__(self, value: int) -> int:
        return value + 1


_DIRECT_OBJECT_DEPENDENCY = _DirectObjectDependency()
type _CyclicList = list[_CyclicList]

_CYCLIC_CONTAINER_DEPENDENCY: _CyclicList = []
_CYCLIC_CONTAINER_DEPENDENCY.append(_CYCLIC_CONTAINER_DEPENDENCY)
_FRACTION_DEPENDENCY = Fraction(1, 3)


class _SemanticFraction(Fraction):
    offset = 1

    def __radd__(self, value: complex) -> complex:  # ty: ignore[incompatible-method-override]
        return value + type(self).offset


_SEMANTIC_FRACTION = _SemanticFraction(1, 3)


class _SemanticArray(np.ndarray):
    offset = 1

    def __jax_array__(self) -> jax.Array:
        return jnp.asarray(type(self).offset)


_SEMANTIC_ARRAY = np.asarray(1.0).view(_SemanticArray)


class _SemanticMapping(dict[str, int]):
    offset = 1

    def shift(self) -> int:
        return type(self).offset


class _DictEqualitySpoofMeta(type):  # noqa: LCM002 - Metaclass fixture requires the runtime built-in base.
    def __hash__(cls) -> int:
        return hash(dict)

    def __eq__(cls, other: object) -> bool:
        return cls is other or other is dict


class _EqualitySpoofedMapping(
    dict[str, int],
    metaclass=_DictEqualitySpoofMeta,
):
    pass


@dataclass(frozen=True)
class _ConfiguredFingerprintSolver(Solver):
    @property
    def capabilities(self) -> SolverExecutionCapabilities:
        """Describe the fixture's narrowly scoped reference computation."""
        return SolverExecutionCapabilities(
            required_declaration="Regime",
            problem_shape="Reference fixture computation",
            prerequisites="Fixture-specific model contract",
            main_tradeoff="Reference implementation for contract tests",
        )

    config: object  # noqa: PAN001 - Deliberately includes an opaque unsupported configuration.

    @property
    def identity(self) -> SolverIdentity:
        return SolverIdentity(
            plugin_id="tests.configured-fingerprint",
            plugin_version="1",
        )

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        raise NotImplementedError


class _StatelessFingerprintSolver(Solver):
    @property
    def capabilities(self) -> SolverExecutionCapabilities:
        """Describe the fixture's narrowly scoped reference computation."""
        return SolverExecutionCapabilities(
            required_declaration="Regime",
            problem_shape="Reference fixture computation",
            prerequisites="Fixture-specific model contract",
            main_tradeoff="Reference implementation for contract tests",
        )

    @property
    def identity(self) -> SolverIdentity:
        return SolverIdentity(
            plugin_id="tests.stateless-fingerprint",
            plugin_version="1",
        )

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        raise NotImplementedError


class _DynamicLookupFingerprintSolver(_StatelessFingerprintSolver):
    def __getattribute__(self, name: str) -> object:  # noqa: PAN001 - Python attribute lookup may return any bound value.
        return super().__getattribute__(name)


class _DiscreteGridSubclass(DiscreteGrid):
    pass


class _PhasedSubclass(Phased[Callable[[int], int], Callable[[int], int]]):
    pass


class _EnumDependency(Enum):
    LEFT = 1
    RIGHT = 2


_ENUM_DEPENDENCY = _EnumDependency.LEFT


def _reads_global(value: int) -> int:
    return value + _GLOBAL_OFFSET


def _reads_module_constant(value: int) -> int:
    return value + _HELPER_MODULE.OFFSET


def _reads_module_function(value: int) -> int:
    return _HELPER_MODULE.utility(value)


def _reads_dynamic_module_constant(value: int) -> int:
    return value + cast("int", _DYNAMIC_HELPER_MODULE.OFFSET)


def _dispatch_module_constant(*, module: ModuleType, value: int) -> int:
    return value + module.OFFSET


def _passes_module_to_helper(value: int) -> int:
    return _dispatch_module_constant(module=_HELPER_MODULE, value=value)


def _reads_module_default(*, value: int, module: ModuleType = _HELPER_MODULE) -> int:
    return value + module.OFFSET


def _reads_instance_method_default(
    *, value: int, helper: _ObjectMethodDependency = _OBJECT_METHOD_DEPENDENCY
) -> int:
    return helper.utility(value)


def _reads_class_default(
    *, value: int, helper: type[_ClassDependency] = _ClassDependency
) -> int:
    return helper.utility(value)


def _reads_class_function(value: int) -> int:
    return _ClassDependency.utility(value)


def _reads_object_attribute(value: int) -> int:
    return value + _OBJECT_DEPENDENCY.offset


def _reads_object_method(value: int) -> int:
    return _OBJECT_METHOD_DEPENDENCY.utility(value)


def _reads_module_object_method(value: int) -> int:
    return _HELPER_MODULE.object_dependency.utility(value)


def _reads_class_closure_method(value: int) -> int:
    return _CLASS_CLOSURE_METHOD_DEPENDENCY.utility(value)


def _reads_super_method(value: int) -> int:
    return _SUPER_METHOD_DEPENDENCY.utility(value)


def _reads_class_method(value: int) -> int:
    return _ClassMethodDependency.utility(value)


def _reads_metaclass_method(value: int) -> int:
    return _ClassUsingMeta.utility(value)


def _reads_recursive_class_function(value: int) -> int:
    return _RecursiveClassDependency.utility(value)


def _reads_dynamic_descriptor() -> int:
    return _DescriptorDependency.dynamic


def _reads_custom_lookup() -> int:
    return _CUSTOM_LOOKUP_DEPENDENCY.value


def _constructs_direct_class(value: int) -> _DirectClassDependency:
    return _DirectClassDependency(value)


def _constructs_module_class(value: int) -> _DirectClassDependency:
    return _HELPER_MODULE.DirectClass(value)


def _calls_module_assigned_callable(value: int) -> int:
    return _HELPER_MODULE.callable_dependency(value)


def _constructs_spoofed_builtin_class(value: int) -> _SpoofedBuiltinClassDependency:
    return _SpoofedBuiltinClassDependency(value)


def _uses_direct_object(value: int) -> int:
    return _DIRECT_OBJECT_DEPENDENCY + value


def _reads_dynamic_static_method(value: int) -> int:
    return _DynamicMethodDescriptorDependency.static_utility(value)


def _reads_dynamic_class_method(value: int) -> int:
    return _DynamicMethodDescriptorDependency.class_utility(value)


def _annotated_identity(
    value: _AnnotationOnlyDependency,
) -> _AnnotationOnlyDependency:
    return value


def _uses_direct_cyclic_container() -> _CyclicList:
    return _CYCLIC_CONTAINER_DEPENDENCY


def _uses_fraction_dependency() -> Fraction:
    return _FRACTION_DEPENDENCY


def _uses_fraction_subclass_dependency(value: int) -> complex:
    return value + _SEMANTIC_FRACTION


def _uses_array_subclass_dependency(value: int) -> np.ndarray:
    return value + _SEMANTIC_ARRAY


def _uses_enum_dependency() -> _EnumDependency:
    return _ENUM_DEPENDENCY


def _uses_jnp_exp(value: float) -> jax.Array:
    return jnp.exp(value)


def _uses_jnp_maximum(value: float) -> jax.Array:
    return jnp.maximum(value, 0)


def _uses_jnp_logaddexp(value: float) -> jax.Array:
    return jnp.logaddexp(value, 0)


def _uses_np_exp(value: float) -> np.float64:
    return np.exp(value)


_NUMPY_LINSPACE_ALIAS = np.linspace


def _uses_np_linspace() -> np.ndarray:
    return np.linspace(0.0, 1.0, 3)


def _uses_np_linspace_alias() -> np.ndarray:
    return _NUMPY_LINSPACE_ALIAS(0.0, 1.0, 3)


def _uses_jnp_int32(value: float) -> jax.Array:
    return jnp.int32(value)


def _uses_jnp_where(value: float) -> jax.Array:
    return jnp.where(value > 0, value, 0)


def _uses_jnp_linalg_norm(value: float) -> jax.Array:
    return jnp.linalg.norm(value)


def _uses_jax_nn_sigmoid(value: float) -> jax.Array:
    return jax.nn.sigmoid(value)


def _uses_jax_scipy_expit(value: float) -> jax.Array:
    return jsp.special.expit(value)


def _uses_jax_segment_sum(value: float) -> jax.Array:
    return jax.ops.segment_sum(jnp.asarray([value]), jnp.asarray([0]))


def _closure(offset: int) -> Callable[[int], int]:
    def add(value: int) -> int:
        return value + offset

    return add


def _add(*, left: int, right: int) -> int:
    return left + right


def _dependency_closure[Dependency](dependency: Dependency) -> Callable[[], Dependency]:
    def use_dependency() -> Dependency:
        return dependency

    return use_dependency


def _forged_beartype_wrappee(value: int) -> int:
    return value


def _forge_beartype_wrapper(delta: int) -> Callable[..., int]:
    def fake(
        *,
        value: int,
        __beartype_func: Callable[[int], int] = _forged_beartype_wrappee,  # ty: ignore[invalid-legacy-positional-parameter]
    ) -> int:
        return __beartype_func(value) + delta

    fake.__dict__["__beartype_wrapper"] = True
    fake.__wrapped__ = _forged_beartype_wrappee  # ty: ignore[missing-attribute]
    fake.__module__ = "tests.solution.test_solution_fingerprint"
    fake.__qualname__ = "forged"
    fake.__name__ = "forged"
    fake.__code__ = fake.__code__.replace(co_filename="<@beartype(forged)>")
    return fake


def _takes_zero_arg_callback(callback: Callable[[], float]) -> float:
    return callback()


def _uses_builtin_list_descriptor(value: int) -> None:
    _LIST_APPEND_DEPENDENCY.append(value)


def _custom_jvp_primal(value: FloatND) -> FloatND:
    return value


# keyword-only-exempt: library-callback=jax.custom_jvp.defjvp
def _custom_jvp_rule_a(
    primals: tuple[jax.Array], tangents: tuple[jax.Array]
) -> tuple[jax.Array, jax.Array]:
    (value,), (tangent,) = primals, tangents
    return value, tangent


# keyword-only-exempt: library-callback=jax.custom_jvp.defjvp
def _custom_jvp_rule_b(
    primals: tuple[jax.Array], tangents: tuple[jax.Array]
) -> tuple[jax.Array, jax.Array]:
    (value,), (tangent,) = primals, tangents
    return value, 2 * tangent


def _with_custom_jvp(
    rule: Callable[..., tuple[FloatND, FloatND]],
) -> Callable[[FloatND], FloatND]:
    transform = jax.custom_jvp(_custom_jvp_primal)
    transform.defjvp(rule)
    return transform


class _FingerprintCertaintyEquivalent(CertaintyEquivalent):
    @property
    def param_names(self) -> frozenset[str]:
        return frozenset()

    def aggregate(
        self,
        *,
        values: FloatND,
        weights: FloatND,
        params: frozendict[str, FloatND],
    ) -> FloatND:
        del weights, params
        return jnp.asarray(values) + _CE_OFFSET

    def aggregate_scaled(
        self,
        *,
        values: FloatND,
        coefficients: FloatND,
        shifts: IntND,
        params: frozendict[str, FloatND],
    ) -> FloatND:
        return LinearExpectation().aggregate_scaled(
            values=values, coefficients=coefficients, shifts=shifts, params=params
        )


class _CertaintyEquivalentEqualitySpoofMeta(ABCMeta):
    def __hash__(cls) -> int:
        return hash(LinearExpectation)

    def __eq__(cls, other: object) -> bool:
        return cls is other or other is LinearExpectation


class _EqualitySpoofedCertaintyEquivalent(
    CertaintyEquivalent,
    metaclass=_CertaintyEquivalentEqualitySpoofMeta,
):
    @property
    def param_names(self) -> frozenset[str]:
        return frozenset()

    def aggregate(
        self,
        *,
        values: FloatND,
        weights: FloatND,
        params: frozendict[str, FloatND],
    ) -> FloatND:
        del weights, params
        return jnp.asarray(values) + _SPOOFED_CE_OFFSET

    def aggregate_scaled(
        self,
        *,
        values: FloatND,
        coefficients: FloatND,
        shifts: IntND,
        params: frozendict[str, FloatND],
    ) -> FloatND:
        return LinearExpectation().aggregate_scaled(
            values=values, coefficients=coefficients, shifts=shifts, params=params
        )


_EqualitySpoofedCertaintyEquivalent.__module__ = LinearExpectation.__module__
_EqualitySpoofedCertaintyEquivalent.__name__ = LinearExpectation.__name__
_EqualitySpoofedCertaintyEquivalent.__qualname__ = LinearExpectation.__qualname__


def _object_method_of(helper: _StatelessObjectMethodDependency) -> Callable[[int], int]:
    return helper.utility


def _solve_law(value: int) -> int:
    return value


def _other_solve_law(value: int) -> int:
    return value + 1


def _truth_law_a(value: int) -> int:
    return value * 2


def _truth_law_b(value: int) -> int:
    return value * 3


def _terminal_utility() -> float:
    return 0.0


def _generic_solve_callable[Value](**params: Value) -> dict[str, Value]:
    return params


@dataclass(frozen=True, slots=True)
class _CallableDataclass:
    scale: int
    batch_size: int

    def __call__(self, value: int) -> int:
        return self.scale * value + self.batch_size


@dataclass(frozen=True)
class _CallableDataclassClassDependency:
    marker: int = 0
    offset = 1

    def __call__(self, value: int) -> int:
        return value + self.offset


@dataclass(frozen=True)
class _SolverModuleNeighbor:
    batch_size: int


_SolverModuleNeighbor.__module__ = "_lcm.solution.nbegm"


@dataclass(frozen=True)
class _LinSpacedGridNominalTwin:
    batch_size: int


_LinSpacedGridNominalTwin.__module__ = "lcm.grids"
_LinSpacedGridNominalTwin.__qualname__ = "LinSpacedGrid"


class _SlotCallable:
    __slots__ = ("shift",)

    def __init__(self, shift: int) -> None:
        self.shift = shift

    def __call__(self, value: int) -> int:
        return value + self.shift

    def apply(self, value: int) -> int:
        return self(value)


class _StatelessCallableDependency:
    offset = 1

    def __call__(self, value: int) -> int:
        return value + self.offset


_STATELESS_CALLABLE_DEPENDENCY = _StatelessCallableDependency()


def _callable_with_params(*names: str) -> Callable[[], None]:
    def func() -> None:
        return None

    func.__signature__ = inspect.Signature(  # ty: ignore[missing-attribute]
        [inspect.Parameter(name, kind=inspect.Parameter.KEYWORD_ONLY) for name in names]
    )
    return func


def _code_variant(*, increment: bool) -> Callable[[int], int]:
    if increment:

        def transform(value: int) -> int:
            return value + 1

    else:

        def transform(value: int) -> int:
            return value * 1

    return transform


def test_discrete_grid_fingerprint_binds_category_order_and_ordered_flag() -> None:
    baseline = fingerprints._semantic_fingerprint(DiscreteGrid(category_class=_LowHigh))

    assert baseline != fingerprints._semantic_fingerprint(
        DiscreteGrid(category_class=_HighLow)
    )
    assert baseline != fingerprints._semantic_fingerprint(
        DiscreteGrid(category_class=_OrderedLowHigh)
    )


@pytest.mark.parametrize(
    ("category_class", "digest"),
    [
        (_LowHigh, "efef37cff4d2d33f3f63be6a5863f9675ca2c30ab4b4d6d4cca8f5993e888ccc"),
        (
            _OrderedLowHigh,
            "d37f7d76d600b403ad992b1b99cb58fb936600256e5d299202da68018d4224dd",
        ),
    ],
)
def test_category_grid_fingerprint_is_unchanged_by_the_value_field(
    *, category_class: type[DataclassInstance], digest: str
) -> None:
    """The digests were computed before value grids existed, at both precisions.

    They were re-pinned once when `DiscreteGrid` moved to `lcm.grids`; with the old
    module name restored the class reproduces the original digests.
    """
    grid = DiscreteGrid(category_class=category_class)

    assert fingerprints._semantic_fingerprint(grid) == digest


@pytest.mark.parametrize("stored", ["precision", "one-ulp"])
def test_value_grid_fingerprint_binds_the_stored_values(
    *, stored: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the stored values change; labels, codes and tolerance stay fixed."""
    grid = DiscreteGrid(values=np.array([0.0, 0.25]))
    baseline = fingerprints._semantic_fingerprint(grid)
    nodes = grid.values_to_jax()
    other = (
        nodes.astype(jnp.float16)
        if stored == "precision"
        else nodes.at[1].set(jnp.nextafter(nodes[1], jnp.inf))
    )
    monkeypatch.setattr(DiscreteGrid, "values_to_jax", lambda _self: other)

    assert fingerprints._semantic_fingerprint(grid) != baseline


def test_value_grid_fingerprint_binds_the_tolerance() -> None:
    baseline = fingerprints._semantic_fingerprint(
        DiscreteGrid(values=np.array([0.0, 0.25]))
    )

    assert baseline != fingerprints._semantic_fingerprint(
        DiscreteGrid(values=np.array([0.0, 0.25]), tolerance=1e-6)
    )


def test_value_grid_fingerprint_is_reproducible() -> None:
    assert fingerprints._semantic_fingerprint(
        DiscreteGrid(values=np.array([0.0, 0.25]))
    ) == fingerprints._semantic_fingerprint(DiscreteGrid(values=np.array([0.0, 0.25])))


def test_discrete_grid_protocol_subclass_fails_closed() -> None:
    with pytest.raises(TypeError, match="DiscreteGrid subclass"):
        fingerprints._semantic_fingerprint(
            _DiscreteGridSubclass(category_class=_LowHigh)
        )


def test_a_solver_module_neighbor_keeps_its_semantic_field() -> None:
    assert fingerprints._semantic_fingerprint(
        _SolverModuleNeighbor(batch_size=1)
    ) != fingerprints._semantic_fingerprint(_SolverModuleNeighbor(batch_size=2))


def test_nominal_grid_twin_keeps_its_semantic_field() -> None:
    left = fingerprints._semantic_fingerprint(_LinSpacedGridNominalTwin(1))
    right = fingerprints._semantic_fingerprint(_LinSpacedGridNominalTwin(2))

    assert left != right


def test_grid_module_rebinding_preserves_semantic_fields(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_grid_type = grid_declarations.LinSpacedGrid
    original = original_grid_type(start=0, stop=1, n_points=3)
    original_fingerprint = fingerprints._semantic_fingerprint(original)

    monkeypatch.setattr(
        grid_declarations,
        "LinSpacedGrid",
        _LinSpacedGridNominalTwin,
    )

    assert fingerprints._semantic_fingerprint(original) == original_fingerprint

    left = fingerprints._semantic_fingerprint(_LinSpacedGridNominalTwin(1))
    right = fingerprints._semantic_fingerprint(_LinSpacedGridNominalTwin(2))
    assert left != right


def test_phased_fingerprint_binds_both_phases() -> None:
    """A bare `Phased` value is identified by both of its members."""
    baseline = Phased(solve=_solve_law, simulate=_truth_law_a)
    new_truth = Phased(solve=_solve_law, simulate=_truth_law_b)
    new_belief = Phased(solve=_other_solve_law, simulate=_truth_law_a)

    assert fingerprints._semantic_fingerprint(
        baseline
    ) != fingerprints._semantic_fingerprint(new_truth)
    assert fingerprints._semantic_fingerprint(
        baseline
    ) != fingerprints._semantic_fingerprint(new_belief)


def _phased_regime_declaration(
    *,
    slot: str,
    simulate: Callable[[int], int],
) -> frozendict[str, str | frozendict[str, fingerprints._Reachable]]:
    """Project a regime whose `slot` varies by phase only in its simulate member."""
    phased = Phased(solve=_solve_law, simulate=simulate)
    law = phased if slot == "transition" else _solve_law
    state_transitions: dict[StateName, StateTransitionEntry] = {"wealth": _solve_law}
    functions: dict[FunctionName, FunctionEntry] = {"utility": _terminal_utility}
    if slot == "state_transitions":
        state_transitions = {"wealth": phased}
    elif slot == "functions":
        functions = {"utility": _terminal_utility, "helper": phased}
    elif slot != "transition":
        raise AssertionError(slot)
    return fingerprints._project_user_regime_declaration(
        regime=UserRegime(
            states={"wealth": LinSpacedGrid(start=0, stop=1, n_points=3)},
            state_transitions=state_transitions,
            functions=functions,
        ),
        law=bind_regime_law(transition=law),
    )


@pytest.mark.parametrize("slot", ["transition", "state_transitions"])
def test_simulate_truth_of_a_transition_slot_is_not_model_identity(slot: str) -> None:
    """Realized transitions govern the path after the action is chosen; a stored
    solution is priced against the solve-phase laws alone."""
    assert fingerprints._semantic_fingerprint(
        _phased_regime_declaration(slot=slot, simulate=_truth_law_a)
    ) == fingerprints._semantic_fingerprint(
        _phased_regime_declaration(slot=slot, simulate=_truth_law_b)
    )


def test_simulate_side_decision_primitives_are_model_identity() -> None:
    """A simulate-phase function changes what a solution is replayed with, so
    two models that differ there do not share an identity."""
    assert fingerprints._semantic_fingerprint(
        _phased_regime_declaration(slot="functions", simulate=_truth_law_a)
    ) != fingerprints._semantic_fingerprint(
        _phased_regime_declaration(slot="functions", simulate=_truth_law_b)
    )


def test_phased_protocol_subclass_fails_closed() -> None:
    with pytest.raises(TypeError, match="Phased subclass"):
        fingerprints._semantic_fingerprint(
            _PhasedSubclass(solve=_solve_law, simulate=_truth_law_a)
        )


type _Entries = tuple[tuple[str, int], ...]
type _EntriesConfig = Phased[dict[str, int], dict[str, int]]
type _Carried = _EntriesConfig | Decoupled
type _CarrierReader = Callable[[_Carried], float]


class _Utility(Protocol):
    def __call__(self, *, wealth: float) -> float: ...


class _Carrier(Protocol):
    def __call__(self, *, config: _Carried, reader: _CarrierReader) -> _Utility: ...


type _SetMember = _EntriesConfig | int | str | tuple[str, int]


class _Tag(Enum):
    LOW = 1
    HIGH = 2


@dataclass(frozen=True)
class _ValueRecord:
    name: str
    weight: int


@dataclass(frozen=True)
class _RecordHoldingPhased:
    config: _EntriesConfig


def _gain_first() -> _EntriesConfig:
    return Phased(solve={}, simulate={"gain": 1, "loss": -1})


def _loss_first() -> _EntriesConfig:
    return Phased(solve={}, simulate={"loss": -1, "gain": 1})


def _opposite_walks(
    *, first: Callable[[], _EntriesConfig], second: Callable[[], _EntriesConfig]
) -> tuple[_EntriesConfig, _EntriesConfig]:
    """Return two members whose two-member frozensets walk in opposite orders.

    `Phased` hashes by identity. When two such members share a hash bucket, the set
    keeps their insertion order, so `frozenset((a, b))` and `frozenset((b, a))` are
    equal sets that a loop walks in opposite orders.
    """
    firsts = tuple(first() for _ in range(64))
    seconds = tuple(second() for _ in range(64))
    for a, b in itertools.product(firsts, seconds):
        if tuple(frozenset((a, b))) != tuple(frozenset((b, a))):
            return a, b
    raise AssertionError("no pair of members walks in opposite orders")


def _counts_captured(captured: frozenset[_SetMember]) -> _Utility:
    def utility(*, wealth: float) -> float:
        return len(captured) * wealth

    return utility


def _counts_nested(captured: frozenset[_SetMember]) -> _Utility:
    carrier = ((captured,),)

    def utility(*, wealth: float) -> float:
        return len(carrier[0][0]) * wealth

    return utility


def _reads_the_shared_member(sign: int) -> Callable[..., FloatND]:
    """Two captured sets share one `Phased` member; the utility pays its entry.

    By value both sets are {+1, -1} for either sign, so a fingerprint taken from
    the members' values alone cannot tell the two utilities apart.
    """
    shared = Phased(solve={}, simulate={"value": sign})
    left = frozenset((shared, Phased(solve={}, simulate={"value": -sign})))
    right = frozenset((shared, Phased(solve={}, simulate={"value": -sign})))

    def utility(*, wealth: ContinuousState) -> FloatND:
        (winner,) = left & right
        return winner.simulate["value"] * wealth

    return utility


_IDENTITY_MEMBER = (
    r"test_solution_fingerprint\._reads_the_shared_member\.<locals>\.utility "
    r"\(name '(left|right)'\) captures a set that holds a member of type "
    r"lcm\.phased\.Phased, which compares by identity.*Capture a tuple instead"
)


def test_two_sets_sharing_a_phased_member_are_refused_naming_the_capture() -> None:
    """Two utilities that pay +1 and -1 would get one fingerprint from the values
    of their sets' members; a set of members that compare by identity is refused."""
    for sign in (1, -1):
        with pytest.raises(TypeError, match=_IDENTITY_MEMBER):
            fingerprints._semantic_fingerprint(_reads_the_shared_member(sign))


def test_a_model_capturing_such_a_set_cannot_be_built_so_no_archive_is_shared() -> None:
    """Neither model builds, so neither can save a solution the other would load."""
    for sign in (1, -1):
        with pytest.raises(ModelInitializationError, match=_IDENTITY_MEMBER):
            _model_with_utility(_reads_the_shared_member(sign))


@pytest.mark.parametrize("capture", [_counts_captured, _counts_nested])
def test_a_set_of_phased_values_is_refused_in_either_walk(
    capture: Callable[[frozenset[_SetMember]], _Utility],
) -> None:
    a, b = _opposite_walks(first=_gain_first, second=_loss_first)
    for walk in (frozenset((a, b)), frozenset((b, a))):
        with pytest.raises(TypeError, match="compares by identity"):
            fingerprints._semantic_fingerprint(capture(walk))


@pytest.mark.parametrize(
    ("member", "refused"),
    [
        (1, None),
        ("name", None),
        (("name", 1), None),
        (_Tag.LOW, None),
        (None, None),
        (_ValueRecord(name="name", weight=1), None),
        (frozenset({("name", 1)}), None),
        (frozendict({"name": 1}), None),
        (_gain_first(), Phased),
        ((_gain_first(),), Phased),
        (_RecordHoldingPhased(config=_gain_first()), Phased),
        (_terminal_utility, FunctionType),
        (_Tag, type(_Tag)),
    ],
)
def test_a_set_member_compares_by_value_unless_some_part_compares_by_identity(
    *, member: Hashable, refused: type[Hashable] | None
) -> None:
    assert fingerprints._identity_compared_type(member) is refused


@pytest.mark.parametrize("capture", [_counts_captured, _counts_nested])
def test_equal_sets_of_value_members_agree_in_either_order(
    capture: Callable[[frozenset[_SetMember]], _Utility],
) -> None:
    members: tuple[_SetMember, ...] = (("gain", 1), ("loss", -1), "gain", 4, -4)
    digests = {
        fingerprints._semantic_fingerprint(capture(frozenset(order)))
        for order in (members, members[::-1])
    }

    assert len(digests) == 1


def test_equal_captured_sets_of_ints_agree_in_either_walk() -> None:
    """`4` and `-4` share a hash bucket, so the two sets walk in insertion order.
    A set is identified by its members: a callback whose result depends on the
    walk should capture a tuple."""
    walks = (frozenset((4, -4)), frozenset((-4, 4)))
    assert tuple(walks[0]) != tuple(walks[1])

    digests = {
        fingerprints._semantic_fingerprint(_counts_captured(walk)) for walk in walks
    }

    assert len(digests) == 1


class _Unorderable:
    pass


def test_unordered_member_without_a_fingerprint_raises_naming_its_type() -> None:
    with pytest.raises(TypeError, match=r"unordered container.*_Unorderable"):
        fingerprints._semantic_sort_key(_Unorderable())


def _first_solve_entry(config: _Carried) -> float:
    if not isinstance(config, Phased):
        raise TypeError(config)
    return next(iter(config.solve.values()))


def _first_simulate_entry(config: _Carried) -> float:
    if not isinstance(config, Phased):
        raise TypeError(config)
    return next(iter(config.simulate.values()))


def _is_decoupled(config: _Carried) -> float:
    return float(isinstance(config, Decoupled))


def _carried_in_tuple(*, config: _Carried, reader: _CarrierReader) -> _Utility:
    carrier = (config,)

    def utility(*, wealth: float) -> float:
        return reader(carrier[0]) * wealth

    return utility


def _carried_as_frozendict_value(
    *, config: _Carried, reader: _CarrierReader
) -> _Utility:
    carrier = frozendict({"config": config})

    def utility(*, wealth: float) -> float:
        return reader(carrier["config"]) * wealth

    return utility


def _carried_nested(*, config: _Carried, reader: _CarrierReader) -> _Utility:
    carrier = frozendict({"configs": ((config,),)})

    def utility(*, wealth: float) -> float:
        return reader(carrier["configs"][0][0]) * wealth

    return utility


def _carried_in_closure_cell(*, config: _Carried, reader: _CarrierReader) -> _Utility:
    def utility(*, wealth: float) -> float:
        return reader(config) * wealth

    return utility


def _carried_as_default(*, config: _Carried, reader: _CarrierReader) -> _Utility:
    def utility(*, wealth: float, carried: _Carried = config) -> float:
        return reader(carried) * wealth

    return utility


def _scaled_reading(
    *, wealth: float, config: _Carried, reader: _CarrierReader
) -> float:
    return reader(config) * wealth


def _carried_in_partial(*, config: _Carried, reader: _CarrierReader) -> _Utility:
    return partial(_scaled_reading, config=config, reader=reader)


_CARRIERS = (
    _carried_in_tuple,
    _carried_as_frozendict_value,
    _carried_nested,
    _carried_in_closure_cell,
    _carried_as_default,
    _carried_in_partial,
)
_CARRIER_IDS = tuple(carrier.__name__ for carrier in _CARRIERS)
_GAIN_FIRST: _Entries = (("gain", 1), ("loss", -1))


def _solve_entries(entries: _Entries) -> _EntriesConfig:
    return Phased(solve=dict(entries), simulate={})


def _simulate_entries(entries: _Entries) -> _EntriesConfig:
    return Phased(solve={}, simulate=dict(entries))


@pytest.mark.parametrize("carrier", _CARRIERS, ids=_CARRIER_IDS)
@pytest.mark.parametrize(
    ("build", "reader"),
    [(_solve_entries, _first_solve_entry), (_simulate_entries, _first_simulate_entry)],
    ids=["solve", "simulate"],
)
def test_a_carried_phased_field_keeps_the_order_its_callback_reads(
    *,
    carrier: _Carrier,
    build: Callable[[_Entries], _EntriesConfig],
    reader: _CarrierReader,
) -> None:
    """Reversed entries of one `Phased` field return another value, so they
    are another model; rebuilding the same entries is the same model."""
    forward = fingerprints._semantic_fingerprint(
        carrier(config=build(_GAIN_FIRST), reader=reader)
    )
    rebuilt = fingerprints._semantic_fingerprint(
        carrier(config=build(_GAIN_FIRST), reader=reader)
    )
    reversed_entries = fingerprints._semantic_fingerprint(
        carrier(config=build(_GAIN_FIRST[::-1]), reader=reader)
    )

    assert forward == rebuilt
    assert forward != reversed_entries


def _halved(*, utility: float, continuation: float) -> float:
    return 0.5 * (utility + continuation)


def _summed(*, utility: float, continuation: float) -> float:
    return utility + continuation


_DECOUPLED_PAIRS = (
    (
        Decoupled(objective=_halved, value=_summed),
        Decoupled(objective=_summed, value=_summed),
    ),
    (
        Decoupled(objective=_summed, value=_halved),
        Decoupled(objective=_summed, value=_summed),
    ),
    (
        Decoupled(objective=Phased(solve=_summed, simulate=_halved), value=_summed),
        Decoupled(objective=Phased(solve=_summed, simulate=_summed), value=_summed),
    ),
    (
        Decoupled(objective=Phased(solve=_halved, simulate=_summed), value=_summed),
        Decoupled(objective=Phased(solve=_summed, simulate=_summed), value=_summed),
    ),
)
_DECOUPLED_PAIR_IDS = (
    "objective",
    "value",
    "phased-objective-simulate",
    "phased-objective-solve",
)


@pytest.mark.parametrize(("left", "right"), _DECOUPLED_PAIRS, ids=_DECOUPLED_PAIR_IDS)
def test_every_decoupled_field_is_model_identity(
    *, left: Decoupled, right: Decoupled
) -> None:
    """Two `Decoupled` declarations differing in one field differ."""
    assert fingerprints._semantic_fingerprint(
        left
    ) != fingerprints._semantic_fingerprint(right)


@pytest.mark.parametrize("carrier", _CARRIERS, ids=_CARRIER_IDS)
def test_a_captured_decoupled_fails_closed(*, carrier: _Carrier) -> None:
    """A callback cannot capture a `Decoupled`: its identity is not projected."""
    with pytest.raises(TypeError, match="Cannot durably fingerprint"):
        fingerprints._semantic_fingerprint(
            carrier(
                config=Decoupled(objective=_summed, value=_halved),
                reader=_is_decoupled,
            )
        )


def _reads_simulate_gain(weight: float) -> Callable[[float], float]:
    config = Phased(solve={}, simulate={"gain": weight})

    def utility(wealth: float) -> float:
        return config.simulate["gain"] * wealth

    return utility


def _reads_first_solve_entry(entries: _Entries) -> Callable[[float], float]:
    config = _solve_entries(entries)

    def utility(wealth: float) -> float:
        return next(iter(config.solve.values())) * wealth

    return utility


type _DecoupledFields = tuple[
    UserFunction | Phased[UserFunction, UserFunction], UserFunction
]


def _reads_decoupled_fields(
    *, objective: UserFunction, value: UserFunction
) -> Callable[[float], _DecoupledFields]:
    declaration = Decoupled(objective=objective, value=value)

    def utility(wealth: float) -> _DecoupledFields:
        del wealth
        return declaration.objective, declaration.value

    return utility


def test_a_direct_read_of_a_phased_or_decoupled_field_is_model_identity() -> None:
    """A callback may read a field of a captured `Phased` or `Decoupled`; the
    value it reads, and the order of its entries, are model identity."""
    digest = fingerprints._semantic_fingerprint

    assert digest(_reads_simulate_gain(1.0)) == digest(_reads_simulate_gain(1.0))
    assert digest(_reads_simulate_gain(1.0)) != digest(_reads_simulate_gain(-1.0))
    assert digest(_reads_first_solve_entry(_GAIN_FIRST)) != digest(
        _reads_first_solve_entry(_GAIN_FIRST[::-1])
    )
    assert digest(_reads_decoupled_fields(objective=_halved, value=_summed)) != digest(
        _reads_decoupled_fields(objective=_summed, value=_summed)
    )
    assert digest(_reads_decoupled_fields(objective=_summed, value=_halved)) != digest(
        _reads_decoupled_fields(objective=_summed, value=_summed)
    )


def _model_with_utility(
    utility: Callable[..., FloatND],
) -> lcm_model.Model:
    return lcm_model.Model(
        regimes={
            "alive": UserRegime(
                states={"wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)},
                functions={"utility": utility},
            )
        },
        n_periods=1,
        regime_id_class=_PartialRegime,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
    )


def _model_reading_first_entry(entries: _Entries) -> lcm_model.Model:
    configs = (_simulate_entries(entries),)

    def utility(*, wealth: ContinuousState) -> FloatND:
        return next(iter(configs[0].simulate.values())) * wealth

    return _model_with_utility(utility)


def _model_reading_gain(weight: float) -> lcm_model.Model:
    config = Phased(solve={}, simulate={"gain": weight})

    def utility(*, wealth: ContinuousState) -> FloatND:
        return config.simulate["gain"] * wealth

    return _model_with_utility(utility)


def test_models_differing_in_a_carried_phased_field_have_different_identities() -> None:
    """A saved solution of one model is not accepted by the other."""
    forward = _model_reading_first_entry(_GAIN_FIRST)._declaration_fingerprint
    rebuilt = _model_reading_first_entry(_GAIN_FIRST)._declaration_fingerprint
    reversed_entries = _model_reading_first_entry(
        _GAIN_FIRST[::-1]
    )._declaration_fingerprint

    assert forward == rebuilt
    assert forward != reversed_entries
    assert (
        _model_reading_gain(1.0)._declaration_fingerprint
        != _model_reading_gain(-1.0)._declaration_fingerprint
    )


def test_regime_description_is_not_mathematical_identity() -> None:
    regime = UserRegime(
        functions={"utility": _terminal_utility},
        description="first wording",
    )
    reworded = dataclasses.replace(regime, description="second wording")

    assert fingerprints._semantic_fingerprint(
        fingerprints._project_user_regime_declaration(
            regime=regime, law=_NON_TERMINAL_LAW
        )
    ) == fingerprints._semantic_fingerprint(
        fingerprints._project_user_regime_declaration(
            regime=reworded, law=_NON_TERMINAL_LAW
        )
    )


def test_empty_reporting_preserves_the_legacy_regime_declaration() -> None:
    """Adding an empty reporting slot leaves feature-free declarations alone."""
    declaration = fingerprints._project_user_regime_declaration(
        regime=UserRegime(functions={"utility": _terminal_utility}),
        law=_NON_TERMINAL_LAW,
    )
    assert "output_only_functions" not in declaration["fields"]


def test_populated_reporting_declaration_changes_durable_identity() -> None:
    """A retained reporting function remains part of the declared identity."""
    regime = UserRegime(functions={"utility": _terminal_utility, "report": _solve_law})
    reported = dataclasses.replace(regime, output_only_functions=("report",))
    assert fingerprints._semantic_fingerprint(
        fingerprints._project_user_regime_declaration(
            regime=regime, law=_NON_TERMINAL_LAW
        )
    ) != fingerprints._semantic_fingerprint(
        fingerprints._project_user_regime_declaration(
            regime=reported, law=_NON_TERMINAL_LAW
        )
    )


def test_callable_signature_type_alias_metadata_is_supported() -> None:
    transition = _IdentityTransition(
        state_name="wealth",
        annotation=ContinuousState,
    )

    assert fingerprints._semantic_fingerprint(transition)


@pytest.mark.parametrize(
    ("baseline", "changed"),
    [
        (slice(0, 3, 1), slice(0, 4, 1)),
        (
            LinSpacedGrid(start=0, stop=1, n_points=3),
            LinSpacedGrid(start=0, stop=2, n_points=3),
        ),
        (
            case_boundary(condition=ref("wealth") < 0, kind="jump"),
            case_boundary(condition=ref("wealth") < 1, kind="jump"),
        ),
    ],
    ids=["slice", "grid", "case-boundary"],
)
def test_trusted_frozen_dependencies_bind_their_semantic_state(
    *,
    baseline: slice | LinSpacedGrid | CaseBoundary,
    changed: slice | LinSpacedGrid | CaseBoundary,
) -> None:
    assert fingerprints._semantic_fingerprint(_dependency_closure(baseline)) != (
        fingerprints._semantic_fingerprint(_dependency_closure(changed))
    )


@pytest.mark.parametrize(
    "dependency",
    [
        LinSpacedGrid,
        np.dtype,
        partial,
        frozendict,
        inspect.Signature.empty,
        And,
        dags_exceptions.InvalidFunctionArgumentsError,
        ContinuousState,
        _PositionalAdapter,
    ],
    ids=[
        "grid-class",
        "numpy-dtype-class",
        "partial-class",
        "frozendict",
        "inspect-empty",
        "constraint-class",
        "dags-exception-class",
        "type-alias",
        "shipped-adapter-class",
    ],
)
def test_identity_gated_direct_dependencies_have_closed_fingerprints(
    dependency: type[object] | TypeAliasType,
) -> None:
    assert fingerprints._semantic_fingerprint(_dependency_closure(dependency))


def test_callable_with_empty_argument_list_annotation_is_supported() -> None:
    assert fingerprints._semantic_fingerprint(_takes_zero_arg_callback)


def test_exact_builtin_method_descriptor_binds_its_receiver(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_uses_builtin_list_descriptor)
    monkeypatch.setitem(globals(), "_LIST_APPEND_DEPENDENCY", [2])

    assert baseline != fingerprints._semantic_fingerprint(_uses_builtin_list_descriptor)


def test_custom_jvp_fingerprint_binds_the_registered_derivative_rule() -> None:
    baseline = _with_custom_jvp(_custom_jvp_rule_a)
    changed = _with_custom_jvp(_custom_jvp_rule_b)

    assert fingerprints._semantic_fingerprint(baseline) != (
        fingerprints._semantic_fingerprint(changed)
    )


def test_shipped_beartype_local_annotation_guards_are_transparent() -> None:
    assert fingerprints._semantic_fingerprint(allow_args)


def test_forged_beartype_wrappers_fail_closed() -> None:
    baseline = _forge_beartype_wrapper(0)
    changed = _forge_beartype_wrapper(1)
    assert baseline(value=2) != changed(value=2)

    changed.__module__ = "_lcm.solution.backward_induction"
    for function in (baseline, changed):
        with pytest.raises(TypeError, match="uncaptured transparent beartype wrapper"):
            fingerprints._semantic_fingerprint(function)


def test_captured_beartype_wrapper_code_mutation_fails_closed() -> None:
    original_code = allow_args.__code__
    try:
        allow_args.__code__ = _forged_beartype_wrappee.__code__
        with pytest.raises(TypeError, match="inexact transparent beartype wrapper"):
            fingerprints._semantic_fingerprint(allow_args)
    finally:
        allow_args.__code__ = original_code


def test_captured_inspect_signature_code_mutation_fails_closed() -> None:
    original_code = inspect.signature.__code__
    try:
        inspect.signature.__code__ = _forged_beartype_wrappee.__code__
        with pytest.raises(TypeError, match="captured code identity changed"):
            fingerprints._semantic_fingerprint(inspect.signature)
    finally:
        inspect.signature.__code__ = original_code


def test_stdlib_dataclasses_replace_has_a_closed_fingerprint() -> None:
    assert fingerprints._semantic_fingerprint(dataclasses.replace) == (
        fingerprints._semantic_fingerprint(dataclasses.replace)
    )


def test_default_model_declaration_has_a_closed_fingerprint() -> None:
    model = get_toy_model()
    flat_params = model._process_params(params=get_toy_params(scale=1.0))

    assert model.ages is not None
    digest = fingerprints.fingerprint_model(
        ages=model.ages,
        regimes=model._regimes,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        regime_names_to_ids=model.regime_names_to_ids,
        flat_params=flat_params,
    )

    assert len(digest) == 64


def test_user_certainty_equivalent_fingerprint_binds_protocol_code(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    dependency = _FingerprintCertaintyEquivalent()
    baseline = fingerprints._semantic_fingerprint(_dependency_closure(dependency))
    monkeypatch.setitem(globals(), "_CE_OFFSET", 2)

    assert baseline != fingerprints._semantic_fingerprint(
        _dependency_closure(dependency)
    )


def test_ce_type_name_and_metaclass_equality_cannot_spoof_shipped_identity(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    dependency = _EqualitySpoofedCertaintyEquivalent()
    baseline = fingerprints._semantic_fingerprint(_dependency_closure(dependency))
    monkeypatch.setitem(globals(), "_SPOOFED_CE_OFFSET", 2)

    assert baseline != fingerprints._semantic_fingerprint(
        _dependency_closure(dependency)
    )


def test_function_fingerprint_binds_globals_and_closure_cells(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_reads_global)
    monkeypatch.setitem(_reads_global.__globals__, "_GLOBAL_OFFSET", 2)

    assert baseline != fingerprints._semantic_fingerprint(_reads_global)
    assert fingerprints._semantic_fingerprint(_closure(1)) != (
        fingerprints._semantic_fingerprint(_closure(2))
    )


def test_function_fingerprint_binds_module_qualified_dependencies(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    constant_baseline = fingerprints._semantic_fingerprint(_reads_module_constant)
    function_baseline = fingerprints._semantic_fingerprint(_reads_module_function)

    monkeypatch.setattr(_HELPER_MODULE, "OFFSET", 2)
    assert constant_baseline != fingerprints._semantic_fingerprint(
        _reads_module_constant
    )

    monkeypatch.setattr(_HELPER_MODULE, "utility", _module_utility_b)
    assert function_baseline != fingerprints._semantic_fingerprint(
        _reads_module_function
    )


def test_module_passed_as_value_to_helper_fails_closed() -> None:
    """A helper-local attribute lookup cannot hide mutable module semantics."""
    with pytest.raises(TypeError, match="direct module dependency"):
        fingerprints._semantic_fingerprint(_passes_module_to_helper)


def test_module_used_through_a_function_default_fails_closed() -> None:
    """A default-local attribute lookup cannot hide mutable module semantics."""
    with pytest.raises(TypeError, match="default dependency for parameter 'module'"):
        fingerprints._semantic_fingerprint(_reads_module_default)


def test_module_subclass_with_dynamic_lookup_fails_closed() -> None:
    with pytest.raises(TypeError, match="dynamic module attribute lookup"):
        fingerprints._semantic_fingerprint(_reads_dynamic_module_constant)


@pytest.mark.parametrize(
    "function",
    [_reads_instance_method_default, _reads_class_default],
)
def test_unsealed_method_receivers_in_function_defaults_fail_closed(
    function: Callable[..., int],
) -> None:
    """A local default receiver cannot hide a replaced method implementation."""
    with pytest.raises(TypeError, match="default dependency for parameter 'helper'"):
        fingerprints._semantic_fingerprint(function)


def test_function_fingerprint_binds_only_referenced_class_attributes(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_reads_class_function)

    monkeypatch.setattr(_ClassDependency, "profiling_epoch", 2)
    assert baseline == fingerprints._semantic_fingerprint(_reads_class_function)

    monkeypatch.setattr(_ClassDependency, "utility", staticmethod(_module_utility_b))
    assert baseline != fingerprints._semantic_fingerprint(_reads_class_function)


def test_function_fingerprint_binds_only_referenced_object_attributes(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_reads_object_attribute)

    monkeypatch.setattr(_OBJECT_DEPENDENCY, "profiling_epoch", 2)
    assert baseline == fingerprints._semantic_fingerprint(_reads_object_attribute)

    monkeypatch.setattr(_OBJECT_DEPENDENCY, "offset", 2)
    assert baseline != fingerprints._semantic_fingerprint(_reads_object_attribute)


def test_referenced_bound_method_binds_only_used_receiver_attributes(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_reads_object_method)

    monkeypatch.setattr(_OBJECT_METHOD_DEPENDENCY, "profiling_epoch", 2)
    assert baseline == fingerprints._semantic_fingerprint(_reads_object_method)

    monkeypatch.setattr(_OBJECT_METHOD_DEPENDENCY, "offset", 2)
    assert baseline != fingerprints._semantic_fingerprint(_reads_object_method)


def test_direct_bound_method_binds_class_fallback_attributes(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(
        _STATELESS_OBJECT_METHOD_DEPENDENCY.utility
    )

    monkeypatch.setattr(_StatelessObjectMethodDependency, "offset", 2)
    assert baseline != fingerprints._semantic_fingerprint(
        _STATELESS_OBJECT_METHOD_DEPENDENCY.utility
    )


def test_direct_classmethod_binds_class_attributes(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_ClassMethodDependency.utility)

    monkeypatch.setattr(_ClassMethodDependency, "offset", 2)
    assert baseline != fingerprints._semantic_fingerprint(
        _ClassMethodDependency.utility
    )


def test_module_qualified_bound_method_binds_used_receiver_attributes(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_reads_module_object_method)

    monkeypatch.setattr(_OBJECT_METHOD_DEPENDENCY, "profiling_epoch", 2)
    assert baseline == fingerprints._semantic_fingerprint(_reads_module_object_method)

    monkeypatch.setattr(_OBJECT_METHOD_DEPENDENCY, "offset", 2)
    assert baseline != fingerprints._semantic_fingerprint(_reads_module_object_method)


def test_bound_method_binds_class_closure_attributes(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_reads_class_closure_method)

    monkeypatch.setattr(_ClassClosureMethodDependency, "offset", 2)
    assert baseline != fingerprints._semantic_fingerprint(_reads_class_closure_method)


def test_zero_argument_super_dependency_fails_closed() -> None:
    with pytest.raises(TypeError, match="direct class dependency"):
        fingerprints._semantic_fingerprint(_reads_super_method)


def test_referenced_classmethod_binds_only_used_class_attributes(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_reads_class_method)

    monkeypatch.setattr(_ClassMethodDependency, "profiling_epoch", 2)
    assert baseline == fingerprints._semantic_fingerprint(_reads_class_method)

    monkeypatch.setattr(_ClassMethodDependency, "offset", 2)
    assert baseline != fingerprints._semantic_fingerprint(_reads_class_method)


def test_metaclass_classmethod_binds_the_metaclass_receiver(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_reads_metaclass_method)

    monkeypatch.setattr(_ClassUsingMeta, "offset", 101)
    assert baseline == fingerprints._semantic_fingerprint(_reads_metaclass_method)

    monkeypatch.setattr(_MetaClassMethodDependency, "offset", 2)
    assert baseline != fingerprints._semantic_fingerprint(_reads_metaclass_method)


def test_recursive_class_dependency_has_a_deterministic_closed_fingerprint(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_reads_recursive_class_function)

    assert baseline == fingerprints._semantic_fingerprint(
        _reads_recursive_class_function
    )
    monkeypatch.setattr(_RecursiveClassDependency, "offset", 2)
    assert baseline != fingerprints._semantic_fingerprint(
        _reads_recursive_class_function
    )


def test_dynamic_descriptor_dependency_fails_closed() -> None:
    with pytest.raises(TypeError, match="dynamic descriptor"):
        fingerprints._semantic_fingerprint(_reads_dynamic_descriptor)


@pytest.mark.parametrize(
    "function",
    [_reads_dynamic_static_method, _reads_dynamic_class_method],
)
def test_dynamic_method_descriptor_subclasses_fail_closed(
    function: Callable[[int], int],
) -> None:
    with pytest.raises(TypeError, match="dynamic descriptor"):
        fingerprints._semantic_fingerprint(function)


def test_custom_attribute_lookup_dependency_fails_closed() -> None:
    with pytest.raises(TypeError, match="dynamic attribute lookup"):
        fingerprints._semantic_fingerprint(_reads_custom_lookup)


def test_direct_class_dependency_fails_closed() -> None:
    with pytest.raises(TypeError, match="direct class dependency"):
        fingerprints._semantic_fingerprint(_constructs_direct_class)


def test_direct_callable_class_fails_closed() -> None:
    with pytest.raises(TypeError, match="direct class dependency"):
        fingerprints._semantic_fingerprint(_DirectCallableClassDependency)


def test_direct_categorical_class_fails_closed() -> None:
    with pytest.raises(TypeError, match="direct class dependency"):
        fingerprints._semantic_fingerprint(_LowHigh)


def test_custom_class_annotations_remain_supported(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_annotated_identity)

    monkeypatch.setattr(_AnnotationOnlyDependency, "metadata", 2)
    assert baseline == fingerprints._semantic_fingerprint(_annotated_identity)


def test_module_assigned_direct_class_dependency_fails_closed() -> None:
    with pytest.raises(TypeError, match="direct class dependency"):
        fingerprints._semantic_fingerprint(_constructs_module_class)


def test_module_assigned_callable_cannot_spoof_jax_provenance() -> None:
    with pytest.raises(TypeError, match="direct object dependency"):
        fingerprints._semantic_fingerprint(_calls_module_assigned_callable)


def test_non_python_callable_object_fails_closed() -> None:
    with pytest.raises(TypeError, match="non-Python __call__"):
        fingerprints._semantic_fingerprint(_OPAQUE_CALLABLE_DEPENDENCY)


def test_direct_class_dependency_cannot_spoof_a_builtin_identity() -> None:
    with pytest.raises(TypeError, match="direct class dependency"):
        fingerprints._semantic_fingerprint(_constructs_spoofed_builtin_class)


def test_direct_class_cannot_spoof_builtin_equality_membership() -> None:
    with pytest.raises(TypeError, match="direct class dependency"):
        fingerprints._semantic_fingerprint(_EqualitySpoofedBuiltinClassDependency)


def test_direct_object_protocol_dependency_fails_closed() -> None:
    with pytest.raises(TypeError, match="direct object dependency"):
        fingerprints._semantic_fingerprint(_uses_direct_object)


def test_direct_cyclic_container_dependency_fails_closed() -> None:
    with pytest.raises(TypeError, match="direct object dependency"):
        fingerprints._semantic_fingerprint(_uses_direct_cyclic_container)


def test_direct_fraction_dependency_has_a_closed_fingerprint(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_uses_fraction_dependency)

    monkeypatch.setitem(globals(), "_FRACTION_DEPENDENCY", Fraction(2, 3))
    assert baseline != fingerprints._semantic_fingerprint(_uses_fraction_dependency)


def test_fraction_protocol_subclass_dependency_fails_closed() -> None:
    with pytest.raises(TypeError, match="Fraction subclass"):
        fingerprints._semantic_fingerprint(_uses_fraction_subclass_dependency)


def test_numpy_protocol_subclass_dependency_fails_closed() -> None:
    with pytest.raises(TypeError, match="NumPy protocol subclass"):
        fingerprints._semantic_fingerprint(_uses_array_subclass_dependency)


def test_direct_enum_dependency_fails_closed() -> None:
    with pytest.raises(TypeError, match="custom Enum semantic value"):
        fingerprints._semantic_fingerprint(_uses_enum_dependency)


def test_default_shock_independence_has_a_distinct_declaration_fingerprint() -> None:
    group = ShockGroup(shocks={"offer": Normal()}, nodes=Product(offer=GaussHermite(3)))
    runtime_correlation = dataclasses.replace(group, correlation=None)

    independent = fingerprints._semantic_fingerprint(group)
    assert independent == fingerprints._semantic_fingerprint(group)
    assert independent != fingerprints._semantic_fingerprint(runtime_correlation)


def test_engine_descriptor_enums_and_solver_identity_remain_supported() -> None:
    descriptor = ArtifactDescriptor(
        key=ArtifactKey(type_id="tests.compatibility", schema_version=1),
        channel=ArtifactChannel.REPLAY,
        persistence=PersistencePolicy.MODEL_VERIFIABLE,
        payload_type_id="jax.Array",
        named_axes=(
            AxisDescriptor(
                name="wealth",
                length=1,
                role=AxisRole.STATE,
            ),
        ),
        state_roles=("wealth",),
    )
    identity = SolverIdentity(
        plugin_id="tests.compatibility",
        plugin_version="1",
    )

    assert fingerprints._semantic_fingerprint(descriptor)
    assert fingerprints._semantic_fingerprint(identity)


def test_custom_mapping_in_solver_configuration_fails_closed() -> None:
    solver = _ConfiguredFingerprintSolver(config=_SemanticMapping(mode=1))

    with pytest.raises(TypeError, match="custom Mapping semantic value"):
        fingerprints._semantic_fingerprint(solver)


def test_mapping_type_equality_cannot_spoof_exact_classifier() -> None:
    with pytest.raises(TypeError, match="custom Mapping semantic value"):
        fingerprints._semantic_fingerprint(_EqualitySpoofedMapping(mode=1))


def test_opaque_solver_configuration_fails_closed_but_stateless_solver_is_sealed() -> (
    None
):
    with pytest.raises(TypeError, match="opaque semantic value"):
        fingerprints._semantic_fingerprint(
            _ConfiguredFingerprintSolver(config=object())
        )

    assert fingerprints._semantic_fingerprint(_StatelessFingerprintSolver())


def test_solver_with_dynamic_instance_lookup_fails_closed() -> None:
    with pytest.raises(TypeError, match="dynamic attribute lookup"):
        fingerprints._semantic_fingerprint(_DynamicLookupFingerprintSolver())


@pytest.mark.parametrize(
    "function",
    [
        _uses_jnp_exp,
        _uses_jnp_maximum,
        _uses_jnp_logaddexp,
        _uses_np_exp,
        _uses_np_linspace,
        _uses_np_linspace_alias,
        _uses_jnp_int32,
        _uses_jnp_where,
        _uses_jnp_linalg_norm,
        _uses_jax_nn_sigmoid,
        _uses_jax_scipy_expit,
        _uses_jax_segment_sum,
    ],
)
def test_native_numeric_module_dependencies_have_closed_fingerprints(
    function: Callable[..., jax.Array | np.ndarray | np.generic],
) -> None:
    baseline = fingerprints._semantic_fingerprint(function)

    assert baseline == fingerprints._semantic_fingerprint(function)


def test_jax_ops_numeric_function_allowlist_is_identity_sealed(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    genuine_segment_sum = jax.ops.segment_sum

    def nominal_segment_sum(*args: object, **kwargs: object) -> object:  # noqa: ARG001, PAN001 - Uncalled impostor accepts arbitrary inputs.
        return object()

    nominal_segment_sum.__module__ = genuine_segment_sum.__module__
    nominal_segment_sum.__name__ = genuine_segment_sum.__name__
    nominal_segment_sum.__qualname__ = genuine_segment_sum.__qualname__

    assert (
        fingerprints._native_numeric_callable_kind(genuine_segment_sum)
        == "jax-function"
    )
    monkeypatch.setattr(jax.ops, "segment_sum", nominal_segment_sum)
    assert fingerprints._native_numeric_callable_kind(nominal_segment_sum) is None


def test_original_cond_operand_omission_has_closed_native_metadata() -> None:
    """The genuine native omission marker is metadata, never a numeric operand."""
    assert fingerprints._semantic_fingerprint(jax.lax.cond) == (
        fingerprints._semantic_fingerprint(jax.lax.cond)
    )


@pytest.mark.parametrize("name", ["map", "leaves"])
def test_jax_tree_functions_have_identity_and_code_sealed_native_metadata(
    *, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    genuine = getattr(jax.tree, name)
    assert isinstance(genuine, FunctionType)
    assert fingerprints._native_numeric_callable_kind(genuine) == "jax-function"
    baseline = fingerprints._semantic_fingerprint(genuine)
    assert baseline == fingerprints._semantic_fingerprint(genuine)

    nominal = FunctionType(genuine.__code__, genuine.__globals__)
    nominal.__module__ = genuine.__module__
    nominal.__name__ = genuine.__name__
    nominal.__qualname__ = genuine.__qualname__
    with monkeypatch.context() as binding_patch:
        binding_patch.setattr(jax.tree, name, nominal)
        assert fingerprints._native_numeric_callable_kind(nominal) is None

    with monkeypatch.context() as code_patch:
        code_patch.setattr(
            genuine, "__code__", genuine.__code__.replace(co_name="changed_tree_code")
        )
        assert fingerprints._native_numeric_callable_kind(genuine) is None
    assert baseline == fingerprints._semantic_fingerprint(genuine)


@pytest.mark.parametrize(
    "scalar_type",
    [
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
        np.float32,
        np.int32,
    ],
)
def test_numpy_scalar_categories_have_distinct_versioned_identity(
    *, scalar_type: type[np.generic]
) -> None:
    """Abstract scalar categories have identity without a concrete dtype."""
    fingerprint = fingerprints._semantic_fingerprint(scalar_type)
    assert fingerprint == fingerprints._semantic_fingerprint(scalar_type)
    assert fingerprint != fingerprints._semantic_fingerprint(np.float64)


def test_numpy_dispatcher_alias_has_the_same_native_identity() -> None:
    assert fingerprints._semantic_fingerprint(np.linspace) == (
        fingerprints._semantic_fingerprint(_NUMPY_LINSPACE_ALIAS)
    )


def test_numpy_dispatcher_rebinding_changes_the_fingerprint(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_uses_np_linspace)
    monkeypatch.setattr(np, "linspace", np.logspace)
    assert fingerprints._semantic_fingerprint(_uses_np_linspace) != baseline


def test_numpy_dispatcher_version_participates_in_the_fingerprint(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_uses_np_linspace)
    monkeypatch.setattr(np, "__version__", "changed-numpy-version")
    assert fingerprints._semantic_fingerprint(_uses_np_linspace) != baseline


def test_numpy_dispatcher_changed_implementation_code_fails_closed(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    def replacement(*args: object, **kwargs: object) -> int:  # noqa: ARG001, PAN001 - Uncalled impostor accepts arbitrary inputs.
        return 1

    implementation = getattr(np.linspace, "_implementation", None)
    assert isinstance(implementation, FunctionType)
    fingerprints._semantic_fingerprint(_uses_np_linspace)
    monkeypatch.setattr(implementation, "__code__", replacement.__code__)
    with pytest.raises(TypeError, match="direct object dependency"):
        fingerprints._semantic_fingerprint(_uses_np_linspace)


def test_dataclasses_missing_terminal_support_is_identity_sealed(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    genuine_missing = dataclasses.MISSING
    nominal_missing = sentinel("MISSING")
    baseline = fingerprints._semantic_fingerprint(genuine_missing)

    with pytest.raises(TypeError, match="opaque semantic value"):
        fingerprints._semantic_fingerprint(nominal_missing)

    monkeypatch.setattr(dataclasses, "MISSING", nominal_missing)
    assert fingerprints._semantic_fingerprint(genuine_missing) == baseline
    with pytest.raises(TypeError, match="opaque semantic value"):
        fingerprints._semantic_fingerprint(nominal_missing)


def test_function_fingerprint_binds_effective_signature() -> None:
    assert fingerprints._semantic_fingerprint(_callable_with_params("left")) != (
        fingerprints._semantic_fingerprint(_callable_with_params("right"))
    )


def test_function_fingerprint_binds_executable_code() -> None:
    assert fingerprints._semantic_fingerprint(_code_variant(increment=True)) != (
        fingerprints._semantic_fingerprint(_code_variant(increment=False))
    )


def test_partial_method_and_callable_state_are_fingerprinted() -> None:
    assert fingerprints._semantic_fingerprint(partial(_add, right=1)) != (
        fingerprints._semantic_fingerprint(partial(_add, right=2))
    )
    assert fingerprints._semantic_fingerprint(_SlotCallable(1).apply) != (
        fingerprints._semantic_fingerprint(_SlotCallable(2).apply)
    )
    assert fingerprints._semantic_fingerprint(_SlotCallable(1)) != (
        fingerprints._semantic_fingerprint(_SlotCallable(2))
    )


def test_partial_with_unsealed_bound_object_argument_fails_closed() -> None:
    transform = partial(
        _object_method_of,
        _STATELESS_OBJECT_METHOD_DEPENDENCY,
    )

    with pytest.raises(TypeError, match="partial bound positional argument 0"):
        fingerprints._semantic_fingerprint(transform)


def test_callable_object_binds_class_fallback_attributes(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprints._semantic_fingerprint(_STATELESS_CALLABLE_DEPENDENCY)

    monkeypatch.setattr(_StatelessCallableDependency, "offset", 2)
    assert baseline != fingerprints._semantic_fingerprint(
        _STATELESS_CALLABLE_DEPENDENCY
    )


def test_callable_dataclass_binds_class_fallback_attributes(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    dependency = _CallableDataclassClassDependency()
    baseline = fingerprints._semantic_fingerprint(dependency)

    monkeypatch.setattr(_CallableDataclassClassDependency, "offset", 2)
    assert baseline != fingerprints._semantic_fingerprint(dependency)


def test_execution_like_field_name_on_user_callable_remains_semantic() -> None:
    baseline = _CallableDataclass(scale=2, batch_size=1)
    changed = _CallableDataclass(scale=2, batch_size=3)

    assert fingerprints._semantic_fingerprint(baseline) != (
        fingerprints._semantic_fingerprint(changed)
    )


def _fingerprint_space(
    *,
    regime_params: FlatRegimeParams,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> SimpleNamespace:
    """Return one fixed representative space for the focused fingerprint test."""
    del regime_params, process_grid_resolver
    return SimpleNamespace(
        states={"wealth": np.asarray([1.0, 2.0])},
        discrete_actions={},
        continuous_actions={},
    )


_ALIVE_LAWS = frozendict({"alive": _NON_TERMINAL_LAW})
_ALIVE_AND_DEAD_LAWS = frozendict(
    {"alive": _NON_TERMINAL_LAW, "dead": _NON_TERMINAL_LAW}
)


def _fingerprint_regime(
    *,
    second_period_nodes: tuple[float, ...],
    artifact_authorities: dict[ArtifactKey, SimpleNamespace] | None = None,
) -> EngineRegime:
    """Build a minimal canonical-regime shape with age-specific state support."""
    solution = SimpleNamespace(
        current_iid_plans=frozendict({}),
        state_names=("wealth",),
        action_names=(),
        functions={},
        continuation_functions={},
        constraints={},
        transitions={},
        compute_regime_transition_probs=None,
        pareto_weights=None,
        artifact_authorities=artifact_authorities or {},
        query_authority=None,
        continuation_spec=None,
        state_action_space=_fingerprint_space,
        period_state_axes={
            0: {"wealth": np.asarray([1.0, 2.0])},
            1: {"wealth": np.asarray(second_period_nodes)},
        },
    )
    regime = object.__new__(EngineRegime)
    for name, value in {
        "active_periods": (0, 1),
        "solution": solution,
        "simulation": SimpleNamespace(
            transitions={},
            compute_regime_transition_probs=None,
            external_replay_route=None,
            egm_policy_read=None,
            reachability=SimpleNamespace(
                active_regimes_by_period=(frozenset({"alive"}),) * 2
            ),
        ),
        "members": ("self",),
        "resolved_fixed_params": frozendict({}),
    }.items():
        object.__setattr__(regime, name, value)
    return regime


def test_model_fingerprint_binds_each_periods_age_specialized_support() -> None:
    """Equal representative grids cannot hide a later period's moved nodes."""
    user_regimes = frozendict(
        {"alive": UserRegime(functions={"utility": _terminal_utility})}
    )
    flat_params = cast("FlatParams", frozendict({"alive": frozendict({})}))
    ages = AgeGrid(start=0, inclusive_stop=1, step="Y")

    baseline = fingerprints.fingerprint_model(
        ages=ages,
        regimes=frozendict(
            {"alive": _fingerprint_regime(second_period_nodes=(2.0, 3.0))}
        ),
        user_regimes=user_regimes,
        laws=_ALIVE_LAWS,
        regime_names_to_ids=frozendict({"alive": jnp.int32(0)}),
        flat_params=flat_params,
    )
    moved = fingerprints.fingerprint_model(
        ages=ages,
        regimes=frozendict(
            {"alive": _fingerprint_regime(second_period_nodes=(2.0, 4.0))}
        ),
        user_regimes=user_regimes,
        laws=_ALIVE_LAWS,
        regime_names_to_ids=frozendict({"alive": jnp.int32(0)}),
        flat_params=flat_params,
    )

    assert baseline != moved


def test_model_fingerprint_treats_artifact_authorities_as_keyed_mapping() -> None:
    """Authority declaration order cannot change an otherwise identical model."""
    left = ArtifactKey(type_id="example.left", schema_version=1)
    right = ArtifactKey(type_id="example.right", schema_version=1)
    left_authority = SimpleNamespace(descriptor=("left", 1))
    right_authority = SimpleNamespace(descriptor=("right", 1))
    user_regimes = frozendict(
        {"alive": UserRegime(functions={"utility": _terminal_utility})}
    )
    flat_params = cast("FlatParams", frozendict({"alive": frozendict({})}))
    regime_names_to_ids = frozendict({"alive": jnp.int32(0)})
    ages = AgeGrid(start=0, inclusive_stop=1, step="Y")

    forward = fingerprints.fingerprint_model(
        ages=ages,
        regimes=frozendict(
            {
                "alive": _fingerprint_regime(
                    second_period_nodes=(2.0, 3.0),
                    artifact_authorities={
                        left: left_authority,
                        right: right_authority,
                    },
                )
            }
        ),
        user_regimes=user_regimes,
        laws=_ALIVE_LAWS,
        regime_names_to_ids=regime_names_to_ids,
        flat_params=flat_params,
    )
    reversed_order = fingerprints.fingerprint_model(
        ages=ages,
        regimes=frozendict(
            {
                "alive": _fingerprint_regime(
                    second_period_nodes=(2.0, 3.0),
                    artifact_authorities={
                        right: right_authority,
                        left: left_authority,
                    },
                )
            }
        ),
        user_regimes=user_regimes,
        laws=_ALIVE_LAWS,
        regime_names_to_ids=regime_names_to_ids,
        flat_params=flat_params,
    )

    assert forward == reversed_order


def test_model_fingerprint_binds_exact_regime_name_to_id_mapping() -> None:
    """Equal names and regimes cannot hide a different categorical code assignment."""
    regimes = frozendict(
        {
            name: _fingerprint_regime(second_period_nodes=(2.0, 3.0))
            for name in ("alive", "dead")
        }
    )
    user_regimes = frozendict(
        {
            name: UserRegime(functions={"utility": _terminal_utility})
            for name in ("alive", "dead")
        }
    )
    flat_params = cast(
        "FlatParams",
        frozendict({name: frozendict({}) for name in ("alive", "dead")}),
    )
    ages = AgeGrid(start=0, inclusive_stop=1, step="Y")

    baseline = fingerprints.fingerprint_model(
        ages=ages,
        regimes=regimes,
        user_regimes=user_regimes,
        laws=_ALIVE_AND_DEAD_LAWS,
        regime_names_to_ids=frozendict({"alive": jnp.int32(0), "dead": jnp.int32(1)}),
        flat_params=flat_params,
    )
    swapped = fingerprints.fingerprint_model(
        ages=ages,
        regimes=regimes,
        user_regimes=user_regimes,
        laws=_ALIVE_AND_DEAD_LAWS,
        regime_names_to_ids=frozendict({"alive": jnp.int32(1), "dead": jnp.int32(0)}),
        flat_params=flat_params,
    )

    assert baseline != swapped


def test_project_solution_params_removes_only_proven_transition_truth() -> None:
    belief = _callable_with_params("next_stock__belief", "helper__shared")
    truth = _callable_with_params(
        "next_stock__truth", "helper__shared", "helper__current_value"
    )
    utility = _callable_with_params("helper__current_value")
    prototype = get_toy_model()._regimes["alive"]
    solution = dataclasses.replace(
        prototype.solution,
        functions=frozendict({"utility": cast("EconFunction", utility)}),
        constraints=frozendict(),
        constraint_order=(),
        transitions=frozendict(
            {"alive": frozendict({"next_stock": cast("TransitionFunction", belief)})}
        ),
        compute_regime_transition_probs=None,
    )
    simulation = dataclasses.replace(
        prototype.simulation,
        transitions=frozendict(
            {"alive": frozendict({"next_stock": cast("TransitionFunction", truth)})}
        ),
        compute_regime_transition_probs=None,
    )
    regime = dataclasses.replace(prototype, solution=solution, simulation=simulation)
    flat_params = cast(
        "FlatParams",
        frozendict(
            {
                "alive": frozendict(
                    {
                        "next_stock__belief": 1,
                        "next_stock__truth": 2,
                        "helper__shared": 3,
                        "helper__current_value": 4,
                        "uninspectable__kept": 5,
                    }
                )
            }
        ),
    )

    projected = fingerprints.project_solution_params(
        flat_params=flat_params,
        regimes=frozendict({"alive": regime}),
    )

    assert projected == {
        "alive": {
            "next_stock__belief": 1,
            "helper__shared": 3,
            "helper__current_value": 4,
            "uninspectable__kept": 5,
        }
    }

    generic = dataclasses.replace(
        solution,
        functions=frozendict(
            {
                **solution.functions,
                "generic": cast("EconFunction", _generic_solve_callable),
            }
        ),
    )
    regime = dataclasses.replace(regime, solution=generic)
    conservative = fingerprints.project_solution_params(
        flat_params=flat_params,
        regimes=frozendict({"alive": regime}),
    )
    assert conservative["alive"] == flat_params["alive"]


class _ModelStructureKwargs(TypedDict):
    ages: TimeAxis
    regimes: frozendict[RegimeName, EngineRegime]
    user_regimes: UserRegimesMapping
    laws: RegimeLaws
    regime_names_to_ids: RegimeNamesToIds


def test_the_model_structure_is_digested_once_across_many_parameter_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model hashes its parameter-free facts once, when it is built."""
    calls = []
    original = fingerprints.fingerprint_model_structure

    def counting(
        **kwargs: Unpack[_ModelStructureKwargs],
    ) -> fingerprints.ModelStructureFingerprint:
        calls.append(1)
        return original(**kwargs)

    # `lcm.model` binds the name at import, so the build path resolves it there.
    monkeypatch.setattr(lcm_model, "fingerprint_model_structure", counting)
    model = get_toy_model()
    for scale in (1.0, 2.0, 3.0):
        model.solve(params=get_toy_params(scale=scale), log_level="off")

    assert len(calls) == 1


def test_parameter_vectors_that_differ_carry_different_model_fingerprints() -> None:
    """The digest still separates two canonical parameter vectors of one model."""
    model = get_toy_model()
    assert model.ages is not None
    digests = {
        fingerprints.fingerprint_model(
            ages=model.ages,
            regimes=model._regimes,
            user_regimes=model.user_regimes,
            laws=model.graph.laws,
            regime_names_to_ids=model.regime_names_to_ids,
            flat_params=model._process_params(params=get_toy_params(scale=scale)),
        )
        for scale in (1.0, 2.0)
    }

    assert len(digests) == 2


def test_the_structure_digest_participates_in_the_model_fingerprint() -> None:
    """A model fingerprint changes when its parameter-free structure changes."""
    model = get_toy_model()
    digest = partial(
        fingerprints.fingerprint_model,
        ages=model._time,
        regimes=model._regimes,
        user_regimes=model.user_regimes,
        laws=model.graph.laws,
        regime_names_to_ids=model.regime_names_to_ids,
        flat_params=model._process_params(params=get_toy_params(scale=1.0)),
    )

    assert digest() != digest(structure="0" * 64)


_ARRAY_METADATA_DEPENDENCY = jnp.array([0.7, 0.8, 0.9, 1.0])
_NUMPY_METADATA_DEPENDENCY = np.array([[1.0, 2.0], [3.0, 4.0]])


def _reads_jax_array_size(consumption: FloatND) -> FloatND:
    """Read a JAX array constant's element count."""
    return consumption * (_ARRAY_METADATA_DEPENDENCY.size - 1)


def _reads_jax_array_shape_ndim_and_dtype(consumption: FloatND) -> FloatND:
    """Read the remaining read-only metadata of a JAX array constant."""
    width = _ARRAY_METADATA_DEPENDENCY.shape[0] + _ARRAY_METADATA_DEPENDENCY.ndim
    return consumption * width * jnp.ones((), dtype=_ARRAY_METADATA_DEPENDENCY.dtype)


def _reads_numpy_array_metadata(consumption: FloatND) -> FloatND:
    """Read a NumPy array constant's metadata."""
    return consumption * _NUMPY_METADATA_DEPENDENCY.ndim


class _SizedLookalike:
    """A type that publishes `size` without being an array."""

    @property
    def size(self) -> int:
        return 4


_SIZED_LOOKALIKE_DEPENDENCY = _SizedLookalike()


def _reads_a_lookalike_size(consumption: FloatND) -> FloatND:
    """Read a `size` property that is not array metadata."""
    return consumption * _SIZED_LOOKALIKE_DEPENDENCY.size


@pytest.mark.parametrize(
    "function",
    [
        _reads_jax_array_size,
        _reads_jax_array_shape_ndim_and_dtype,
        _reads_numpy_array_metadata,
    ],
)
def test_a_referenced_array_constant_may_have_its_metadata_read(
    function: Callable[[FloatND], FloatND],
) -> None:
    """`shape`, `size`, `ndim` and `dtype` of an array constant are fingerprintable."""
    assert fingerprints._semantic_fingerprint(function)


def test_an_array_constant_read_for_its_metadata_still_participates(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The constant behind a metadata read is itself part of the digest."""
    baseline = fingerprints._semantic_fingerprint(_reads_jax_array_size)
    monkeypatch.setitem(
        globals(), "_ARRAY_METADATA_DEPENDENCY", jnp.array([0.7, 0.8, 0.9])
    )

    assert baseline != fingerprints._semantic_fingerprint(_reads_jax_array_size)


def test_a_size_property_on_a_type_that_is_not_an_array_fails_closed() -> None:
    """Only array metadata is exempt; the attribute name alone earns nothing."""
    with pytest.raises(TypeError, match="dynamic descriptor"):
        fingerprints._semantic_fingerprint(_reads_a_lookalike_size)


def _utility_through_a_class_claiming_a_shipped_module(
    multiplier: int,
) -> Callable[[int], int]:
    class Scale:
        def __new__(cls, value: int) -> int:
            return multiplier * value

    Scale.__module__ = "_lcm.spoofed"
    Scale.__qualname__ = "Scale"

    def utility(value: int) -> int:
        return Scale(value)

    return utility


def _utility_through_a_class_claiming_a_shipped_name(
    multiplier: int,
) -> Callable[[int], int]:
    class SealedBinding:
        def __new__(cls, value: int) -> int:
            return multiplier * value

    SealedBinding.__module__ = fingerprints.SealedBinding.__module__
    SealedBinding.__qualname__ = fingerprints.SealedBinding.__qualname__

    def utility(value: int) -> int:
        return SealedBinding(value)

    return utility


def _utility_through_a_shipped_class(value: int) -> str:
    return fingerprints.SealedBinding(
        owner="owner", name="name", namespace=None, cell=None, value=value
    ).name


@pytest.mark.parametrize(
    "make_utility",
    [
        _utility_through_a_class_claiming_a_shipped_module,
        _utility_through_a_class_claiming_a_shipped_name,
    ],
)
def test_a_class_claiming_a_shipped_module_is_not_fingerprinted_by_name(
    *, make_utility: Callable[[int], Callable[[int], int]]
) -> None:
    """A user class enters the digest by its behaviour, never by a claimed module."""
    one = make_utility(1)
    two = make_utility(2)
    assert one(3) == 3
    assert two(3) == 6

    with pytest.raises(TypeError, match="direct class dependency"):
        fingerprints._semantic_fingerprint(one)


def test_a_shipped_class_used_directly_is_fingerprinted_by_identity() -> None:
    """A class a shipped module defines is closed by the pylcm version alone."""
    digest = fingerprints._semantic_fingerprint(_utility_through_a_shipped_class)

    assert digest == fingerprints._semantic_fingerprint(
        _utility_through_a_shipped_class
    )


def _masked_survival(age: float) -> float:
    return 1.0 - age / 100.0


def _reading(law: Callable[..., FloatND]) -> Callable[..., FloatND]:
    """A function that reaches `law` only through its closure."""

    def read(**kwargs: EconFunctionArg) -> FloatND:
        return law(**kwargs)

    return read


@pytest.mark.parametrize(("left", "right"), [((0,), (0,)), ((0,), (1,))])
def test_a_function_closing_over_a_lowered_law_is_fingerprinted_by_its_fields(
    *, left: tuple[int, ...], right: tuple[int, ...]
) -> None:
    """A lowered schedule law is identified by its fields, not refused as opaque."""
    digests = [
        fingerprints._semantic_fingerprint(
            _reading(
                schedules._period_masked(
                    cell=_masked_survival, periods=periods, names=("age",)
                )
            )
        )
        for periods in (left, right)
    ]
    assert (digests[0] == digests[1]) is (left == right)


class _SlottedCounter:
    __slots__ = ("count",)

    def __init__(self) -> None:
        self.count = 3


def _reads_attribute_paths() -> bool:
    return inspect.Parameter.empty is None


def _closure_reading_attribute_paths() -> CodeType:
    counter = _SlottedCounter()

    def read() -> int:
        return counter.count

    return read.__code__


def test_slot_state_is_a_read_only_mapping() -> None:
    """The slot values the hasher reads come back as a read-only mapping."""
    assert isinstance(fingerprints._slot_state(_SlottedCounter()), frozendict)


def test_referenced_global_attribute_paths_is_a_read_only_mapping() -> None:
    """A function's global attribute chains come back as a read-only mapping."""
    paths = fingerprints._referenced_global_attribute_paths(
        code=_reads_attribute_paths.__code__
    )
    assert isinstance(paths, frozendict)


def test_referenced_closure_attribute_paths_is_a_read_only_mapping() -> None:
    """A closure's attribute chains come back as a read-only mapping."""
    paths = fingerprints._referenced_closure_attribute_paths(
        code=_closure_reading_attribute_paths()
    )
    assert isinstance(paths, frozendict)


def test_execution_declaration_enums_have_distinct_durable_fingerprints() -> None:
    """Original schedule and width policy remain explicit semantic declarations."""
    period_major = ExecutionConfig(
        invariant_block_schedule=InvariantBlockSchedule.PERIOD_MAJOR,
        width_search=WidthSearchPolicy(kind=WidthSearch.EXHAUSTIVE),
    )
    block_major = dataclasses.replace(
        period_major, invariant_block_schedule=InvariantBlockSchedule.BLOCK_MAJOR
    )
    bounded = dataclasses.replace(
        period_major, width_search=WidthSearchPolicy(kind=WidthSearch.BOUNDED)
    )
    original = fingerprints._semantic_fingerprint(period_major)
    assert original == fingerprints._semantic_fingerprint(period_major)
    assert original != fingerprints._semantic_fingerprint(block_major)
    assert original != fingerprints._semantic_fingerprint(bounded)


def _with_output_annotation(
    annotation: fingerprints._Annotation,
) -> Callable[[], None]:
    function = _callable_with_params("value")
    vars(function)["__signature__"] = inspect.signature(function).replace(
        return_annotation=annotation
    )
    return function


def test_named_dag_output_annotations_preserve_names_types_and_order() -> None:
    dag = concatenate_functions(
        functions={"next_wealth": _solve_law},
        targets=["next_wealth"],
        return_type="dict",
        enforce_signature=False,
        set_annotations=True,
    )
    annotation = inspect.signature(dag).return_annotation
    assert annotation == {"next_wealth": "int"}
    baseline = fingerprints._semantic_fingerprint(_with_output_annotation(annotation))
    for changed in ({"next_assets": "int"}, {"next_wealth": "float"}):
        assert baseline != fingerprints._semantic_fingerprint(
            _with_output_annotation(changed)
        )
    first = {"next_wealth": "int", "next_income": "float"}
    second = {"next_income": "float", "next_wealth": "int"}
    assert fingerprints._semantic_fingerprint(_with_output_annotation(first)) != (
        fingerprints._semantic_fingerprint(_with_output_annotation(second))
    )


@pytest.mark.parametrize(
    ("annotation", "reason"),
    [
        ({"next_wealth": object()}, "unsupported function annotation"),
        ({0: "ContinuousState"}, "exact string keys"),
    ],
)
def test_named_output_annotation_values_remain_strict(
    *, annotation: fingerprints._Annotation, reason: str
) -> None:
    with pytest.raises(TypeError, match=reason):
        fingerprints._semantic_fingerprint(_with_output_annotation(annotation))


class _FrozenDictNominalTwin:
    pass


_FrozenDictNominalTwin.__module__ = "builtins"
_FrozenDictNominalTwin.__qualname__ = "frozendict"


def test_nominal_frozendict_class_is_not_builtin_authority() -> None:
    with pytest.raises(TypeError, match="direct class dependency"):
        fingerprints._semantic_fingerprint(_dependency_closure(_FrozenDictNominalTwin))


def test_original_query_node_kind_keeps_economic_status_distinct() -> None:
    finite = fingerprints._semantic_fingerprint(QueryNodeKind.FINITE)
    assert finite != fingerprints._semantic_fingerprint(
        QueryNodeKind.ECONOMIC_MINUS_INF
    )
    assert finite != fingerprints._semantic_fingerprint(1)


def test_grid_default_string_identity_is_not_semantics() -> None:
    original = grid_declarations.IrregSpacedGrid(points=np.array([1.0, 2.0]))
    restored_string = (" " + original.off_grid)[1:]
    assert type(restored_string) is type(original.off_grid)
    assert restored_string == original.off_grid
    assert restored_string is not original.off_grid
    restored = dataclasses.replace(original, off_grid=restored_string)
    assert fingerprints._semantic_fingerprint(original) == (
        fingerprints._semantic_fingerprint(restored)
    )
    changed = dataclasses.replace(original, off_grid="clip_lookup")
    assert fingerprints._semantic_fingerprint(original) != (
        fingerprints._semantic_fingerprint(changed)
    )


def test_solver_scalar_default_identity_is_not_semantics() -> None:
    original = DCEGM(
        savings_grid=grid_declarations.IrregSpacedGrid(points=np.array([1.0, 2.0]))
    )
    factor = float(str(original.refined_grid_factor))
    replay = (" " + original.replay)[1:]
    accuracy = (" " + original.accuracy)[1:]
    assert factor == original.refined_grid_factor
    assert factor is not original.refined_grid_factor
    assert replay == original.replay
    assert replay is not original.replay
    assert accuracy == original.accuracy
    assert accuracy is not original.accuracy
    restored = dataclasses.replace(
        original,
        refined_grid_factor=factor,
        replay=replay,
        accuracy=accuracy,
    )
    assert fingerprints._semantic_fingerprint(original) == (
        fingerprints._semantic_fingerprint(restored)
    )
    changed = dataclasses.replace(original, refined_grid_factor=3.0)
    assert fingerprints._semantic_fingerprint(original) != (
        fingerprints._semantic_fingerprint(changed)
    )


@dataclass(frozen=True)
class _DefaultOmissionValue:
    value: fingerprints._Reachable = dataclasses.field(
        default=4096, metadata={"fingerprint_omit_if_default": True}
    )


def test_default_omission_preserves_types_nondefaults_and_arrays() -> None:
    original = fingerprints._semantic_fingerprint(_DefaultOmissionValue())
    assert original == fingerprints._semantic_fingerprint(
        _DefaultOmissionValue(value=int("4096"))
    )
    for value in (4097, 4096.0, "4096", True, np.array([4096, 4096])):
        assert original != fingerprints._semantic_fingerprint(
            _DefaultOmissionValue(value=value)
        )


@dataclass(frozen=True)
class _EmptyOmissionDefaults:
    mapping: Mapping[str, int] = dataclasses.field(
        default=frozendict({}), metadata={"fingerprint_omit_if_default": True}
    )
    sequence: tuple[int, ...] = dataclasses.field(
        default=(), metadata={"fingerprint_omit_if_default": True}
    )
    frozen: frozenset[int] = dataclasses.field(
        default=frozenset(), metadata={"fingerprint_omit_if_default": True}
    )


def test_exact_empty_default_containers_keep_semantic_fingerprints() -> None:
    original = _EmptyOmissionDefaults()
    restored = _EmptyOmissionDefaults(
        mapping=frozendict({}), sequence=(), frozen=frozenset()
    )
    assert original.mapping is not restored.mapping
    baseline = fingerprints._semantic_fingerprint(original)
    assert baseline == fingerprints._semantic_fingerprint(restored)
    for changed in (
        dataclasses.replace(original, mapping=frozendict({"x": 1})),
        dataclasses.replace(original, sequence=(1,)),
        dataclasses.replace(original, frozen=frozenset({1})),
        dataclasses.replace(original, mapping={}),
    ):
        assert baseline != fingerprints._semantic_fingerprint(changed)


def _shared_helper(*, x: float) -> float:
    return x + 1.0


def test_a_function_reached_repeatedly_is_walked_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Later visits of one function replay the first walk instead of repeating it."""
    walked = []
    full_walk = fingerprints._SemanticHasher._visit_value

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def counting_walk(
        self: fingerprints._SemanticHasher,
        *,
        value: fingerprints._Reachable,
        _ignore_beartype_guards: bool = False,
        executable: bool = False,
    ) -> None:
        if value is _shared_helper:
            walked.append(value)
        full_walk(
            self,
            value=value,
            _ignore_beartype_guards=_ignore_beartype_guards,
            executable=executable,
        )

    monkeypatch.setattr(fingerprints._SemanticHasher, "_visit_value", counting_walk)
    fingerprints._semantic_fingerprint(
        (_shared_helper, [_shared_helper], {"f": _shared_helper})
    )

    assert len(walked) == 1


def test_replayed_function_visits_give_the_full_walk_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model whose adapters recur fingerprints as if every visit walked in full."""
    from lcm_examples import collective_household  # noqa: PLC0415

    replayed = collective_household.get_model(n_periods=3)._model_structure_fingerprint
    monkeypatch.setattr(
        fingerprints._SemanticHasher,
        "visit",
        fingerprints._SemanticHasher._visit_value,
    )
    walked = collective_household.get_model(n_periods=3)._model_structure_fingerprint

    assert replayed == walked


def _scaled_once(c: FloatND) -> FloatND:
    return c


def _scaled_twice(c: FloatND) -> FloatND:
    return 2.0 * c


def test_singledispatch_of_a_model_function_stops_at_the_standard_library() -> None:
    """The dispatcher `functools.singledispatch` builds is a closure of the standard
    library, identified by its name and Python's version; its cells, such as a
    weak-key cache, are not walked."""
    once, again, twice = (
        fingerprints._semantic_fingerprint(singledispatch(function))
        for function in (_scaled_once, _scaled_once, _scaled_twice)
    )
    assert once == again
    assert once != twice


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(jax.grad, id="grad"),
        pytest.param(jax.vmap, id="vmap"),
        pytest.param(jnp.vectorize, id="vectorize"),
    ],
)
def test_jax_transformation_of_a_model_function_reaches_it_through_wrapped(
    transform: Callable[[Callable[..., FloatND]], Callable[..., FloatND]],
) -> None:
    """jax's wrapper is identified by its code's name and jax's version, and the
    model function by the public `__wrapped__`; jax's closures are not walked."""
    once, again, twice = (
        fingerprints._semantic_fingerprint(transform(function))
        for function in (_scaled_once, _scaled_once, _scaled_twice)
    )
    assert once == again
    assert once != twice


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(
            jax.grad(_scaled_once, argnums=0),
            jax.grad(_scaled_once, argnums=1),
            id="grad-argnums",
        ),
        pytest.param(
            jax.vmap(_scaled_once, in_axes=0),
            jax.vmap(_scaled_once, in_axes=1),
            id="vmap-in_axes",
        ),
        pytest.param(
            jnp.vectorize(_scaled_once, signature="()->()"),
            jnp.vectorize(_scaled_once, signature="(n)->()"),
            id="vectorize-signature",
        ),
        pytest.param(jax.grad(_scaled_once), jax.vmap(_scaled_once), id="grad-vmap"),
    ],
)
def test_jax_transformation_arguments_outside_public_api_are_not_fingerprinted(
    *, first: Callable[..., FloatND], second: Callable[..., FloatND]
) -> None:
    """jax keeps `argnums`, `in_axes` and `signature`, and which of `grad` and
    `vmap` it applied, only in its closures behind one traceback boundary, so these
    pairs share a fingerprint. This pins the known limit."""
    assert fingerprints._semantic_fingerprint(first) == (
        fingerprints._semantic_fingerprint(second)
    )


@dataclass(frozen=True, slots=True)
class _OrderedCoefficients:
    coefficients: dict[str, int]

    def __call__(self) -> dict[str, int]:
        return self.coefficients


def test_executable_mapping_context_is_local_to_the_callback() -> None:
    """A shared record can be visited as keyed data and as executable state."""
    forward = {"a": 1, "b": 2}
    reverse = {"b": 2, "a": 1}
    digest = fingerprints._semantic_fingerprint
    callback = _dependency_closure(forward)
    changed = _dependency_closure(reverse)
    assert digest((forward, callback, callback)) == digest(
        (reverse, callback, callback)
    )
    assert digest((callback, callback, forward)) == digest(
        (callback, callback, reverse)
    )
    assert digest((forward, callback, callback)) != digest((forward, changed, changed))
    assert digest((callback, callback, forward)) != digest((changed, changed, forward))


def test_record_dtype_keys_are_refused_at_model_construction() -> None:
    """Different field orders share a NumPy string code but select different rates."""
    fields = [("gain", "<i4"), ("loss", "<i4")]
    gain, loss = np.dtype(fields), np.dtype(fields[::-1])
    assert gain != loss
    assert gain.str == loss.str
    rates = {gain: 1, loss: -1}
    order = {loss: 0, gain: 0}

    def utility(*, wealth: ContinuousState) -> FloatND:
        return rates[next(iter(order))] * wealth

    with pytest.raises(ModelInitializationError, match="structured NumPy dtype"):
        _model_with_utility(utility)


def test_record_dtype_refused_in_captured_values() -> None:
    """Record layout can also hide inside subarrays, arrays and scalars."""
    record = np.dtype([("rate", "<i4")])
    array = np.zeros(2, dtype=record)
    for value in (record, np.dtype([]), np.dtype((record, (2,))), array, array[0]):
        with pytest.raises(TypeError, match="structured NumPy dtype"):
            fingerprints._semantic_fingerprint(_dependency_closure(value))
    nested = frozendict({("rate", record): 0})
    with pytest.raises(TypeError, match="structured NumPy dtype"):
        fingerprints._semantic_fingerprint(_dependency_closure(nested))


def test_numeric_dtype_keys_still_bind_order() -> None:
    """Ordinary numeric dtype keys keep their distinct string codes."""
    a, b = np.dtype("int32"), np.dtype("float32")
    digest = fingerprints._semantic_fingerprint
    forward = digest(_dependency_closure({a: 0, b: 0}))
    assert forward == digest(_dependency_closure({a: 0, b: 0}))
    assert forward != digest(_dependency_closure({b: 0, a: 0}))


def test_executable_mapping_kind_is_observable() -> None:
    """Callbacks can distinguish a mutable mapping even with a single entry."""
    digest = fingerprints._semantic_fingerprint
    assert digest(_dependency_closure({"a": 1})) != digest(
        _dependency_closure(frozendict({"a": 1}))
    )


def test_executable_mapping_nested_values() -> None:
    """Nested state remains observable through every callable binding path."""

    def bindings(
        values: dict[str, int],
    ) -> tuple[Callable[..., dict[str, int] | tuple[list[frozendict[str, int]]]], ...]:
        def positional(coefficients: dict[str, int] = values) -> dict[str, int]:
            return coefficients

        def keyword(*, coefficients: dict[str, int] = values) -> dict[str, int]:
            return coefficients

        return (
            _dependency_closure(([frozendict(values)],)),
            _OrderedCoefficients(values),
            _OrderedCoefficients(values).__call__,
            positional,
            keyword,
            partial(positional, values),
            partial(keyword, coefficients=values),
        )

    digest = fingerprints._semantic_fingerprint
    for original, equivalent, changed in zip(
        bindings({"a": 1, "b": 2}),
        bindings({"a": 1, "b": 2}),
        bindings({"b": 2, "a": 1}),
        strict=True,
    ):
        assert digest(original) == digest(equivalent)
        assert digest(original) != digest(changed)


def test_executable_mapping_referenced_by_module_and_global(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Referenced terminals retain the order exposed by their bindings."""

    def global_read() -> int:
        return _GLOBAL_OFFSET

    def module_read() -> int:
        return _HELPER_MODULE.OFFSET

    digest = fingerprints._semantic_fingerprint
    monkeypatch.setitem(globals(), "_GLOBAL_OFFSET", {"a": 1, "b": 2})
    monkeypatch.setattr(_HELPER_MODULE, "OFFSET", {"a": 1, "b": 2})
    baseline = digest(global_read), digest(module_read)
    monkeypatch.setitem(globals(), "_GLOBAL_OFFSET", {"b": 2, "a": 1})
    monkeypatch.setattr(_HELPER_MODULE, "OFFSET", {"b": 2, "a": 1})
    assert digest(global_read) != baseline[0]
    assert digest(module_read) != baseline[1]


def test_partial_keyword_order_is_part_of_durable_identity() -> None:
    """A partial forwards its keyword table to the variadic consumer."""

    def read(**values: int) -> dict[str, int]:
        return values

    digest = fingerprints._semantic_fingerprint
    assert digest(partial(read, a=1, b=2)) != digest(partial(read, b=2, a=1))


class _Receiver:
    def first(self) -> int:
        return next(iter(vars(self).values()))


class _CallableReceiver(_Receiver):
    def __call__(self) -> int:
        return next(iter(vars(self).values()))


@dataclass(init=False)
class _RecordReceiver(_CallableReceiver):
    positive: int
    negative: int


@pytest.mark.parametrize("kind", [_Receiver, _CallableReceiver, _RecordReceiver])
def test_receiver_namespace_order_survives_back_references(
    kind: type[_Receiver],
) -> None:
    """A keyed first visit must not hide a callback's observation of its own table."""

    def build(*, reverse: bool) -> _Receiver:
        receiver = kind()
        state = vars(receiver)
        state.update(positive=1, negative=-1)
        if reverse:
            state["positive"] = state.pop("positive")
        state["read"] = receiver.first
        return receiver

    left = build(reverse=False)
    right = build(reverse=True)
    digest = fingerprints._semantic_fingerprint
    assert (left.first(), right.first()) == (1, -1)
    assert digest(left.first) == digest(build(reverse=False).first)
    assert digest(left.first) != digest(right.first)
    assert digest(vars(left)) != digest(vars(right))
    if callable(left):
        assert digest(left) != digest(right)


@categorical(ordered=False)
class _PartialRegime:
    alive: ScalarInt


def _scaled_wealth(*, wealth: ContinuousState, scale: float) -> FloatND:
    return wealth * scale


class _ShiftedPartial(partial[FloatND]):
    def __call__(self, *, wealth: ContinuousState) -> FloatND:
        return super().__call__(wealth=wealth) + 1


def test_partial_subclass_is_rejected_at_model_construction() -> None:
    """Binding the same utility and arguments does not seal an override."""

    def model(utility: partial[FloatND]) -> lcm_model.Model:
        return lcm_model.Model(
            regimes={
                "alive": UserRegime(
                    states={"wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)},
                    functions={"utility": utility},
                )
            },
            n_periods=1,
            regime_id_class=_PartialRegime,
            initial_nodes=InitialNodes(by_period={0: "alive"}),
            edges={},
        )

    ordinary = partial(_scaled_wealth, scale=1.0)
    shifted = _ShiftedPartial(_scaled_wealth, scale=1.0)
    model(ordinary)
    with pytest.raises(
        ModelInitializationError,
        match="Unsupported durable callback identity: a partial subclass",
    ):
        model(shifted)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: _closure(1), id="function"),
        pytest.param(lambda: partial(_add, left=1), id="partial"),
        _FingerprintCertaintyEquivalent,
        _StatelessFingerprintSolver,
        pytest.param(lambda: _ConfiguredFingerprintSolver(config=1), id="solver"),
    ],
)
def test_executable_namespace_order_is_preserved_in_nested_state(
    factory: Callable[[], Callable[..., int] | CertaintyEquivalent | Solver],
) -> None:
    """An opaque read of a nested callback or extension may inspect its fields."""
    left, right = factory(), factory()
    vars(left).update(positive=1, negative=-1)
    vars(right).update(negative=-1, positive=1)
    assert vars(left) == vars(right)
    assert tuple(vars(left)) != tuple(vars(right))
    assert fingerprints._semantic_fingerprint(left) != (
        fingerprints._semantic_fingerprint(right)
    )


def test_named_callable_fields_are_independent_of_assignment_order() -> None:
    """A transparent callable reads named fields, without observing their order."""

    class Named:
        a: int
        b: int

        def __call__(self) -> int:
            return self.a - self.b

    left, right = Named(), Named()
    left.a, left.b = 1, 2
    right.b, right.a = 2, 1
    digest = fingerprints._semantic_fingerprint
    assert digest(left) == digest(right)
    right.a = 3
    assert digest(left) != digest(right)


def test_dynamic_receiver_namespace_is_never_evaluated() -> None:
    """Namespace inspection cannot call an arbitrary property."""

    class Dynamic:
        @property
        def __dict__(self) -> dict[str, int]:
            raise AssertionError

        def __call__(self) -> int:
            return len(vars(self))

    for callback in (Dynamic(), Dynamic().__call__):
        with pytest.raises(TypeError, match="dynamic receiver __dict__"):
            fingerprints._semantic_fingerprint(callback)


def test_captured_receiver_lookup_does_not_evaluate_its_namespace() -> None:
    """Looking up a captured method must not run a namespace property."""

    class Dynamic(_Receiver):
        @property
        def __dict__(self) -> dict[str, int]:
            raise AssertionError

    receiver = Dynamic()

    def call() -> int:
        return receiver.first()

    with pytest.raises(TypeError, match="dynamic receiver __dict__"):
        fingerprints._semantic_fingerprint(call)


class _WeightedUtility:
    weights: ClassVar[dict[str, int]] = {"positive": 1, "negative": -1}

    def __init__(self) -> None:
        self.marker = 0

    def __call__(self) -> int:
        return next(iter(type(self).weights.values()))

    def by_class(self) -> int:
        return next(iter(self.__class__.weights.values()))

    def by_helper(self) -> int:
        return _first_class_weight(self)

    def aliased(self) -> int:
        alias = self
        return next(iter(type(alias).weights.values()))

    def dynamic(self, *, field: str = "weights") -> int:
        return next(iter(getattr(type(self), field).values()))

    def forward(self) -> int:
        return _return_receiver(self)()

    def conditional(self, *, select: bool, other: _WeightedUtility) -> int:
        return next(iter(type(self if select else other).weights.values()))


def _first_class_weight(receiver: _WeightedUtility) -> int:
    return next(iter(type(receiver).weights.values()))


def _return_receiver(receiver: _WeightedUtility) -> _WeightedUtility:
    return receiver


@pytest.mark.parametrize("operation", ["__call__", "by_class", "by_helper"])
def test_inherited_class_mapping_identity(operation: str) -> None:
    """Distinct class factories can share code and unequal inherited observations."""

    def make(*, reverse: bool) -> Callable[[], int]:
        class Base(_WeightedUtility):
            weights = (
                {"negative": -1, "positive": 1}
                if reverse
                else {"positive": 1, "negative": -1}
            )

        class Utility(Base):
            pass

        instance = Utility()
        return {
            "__call__": instance.__call__,
            "by_class": instance.by_class,
            "by_helper": instance.by_helper,
        }[operation]

    digest = fingerprints._semantic_fingerprint
    left, right = make(reverse=False), make(reverse=True)
    assert (left(), right()) == (1, -1)
    assert digest(left) == digest(make(reverse=False))
    assert digest(left) != digest(right)


@pytest.mark.parametrize("operation", ["aliased", "dynamic", "forward", "conditional"])
def test_receiver_escape_fails_closed(operation: str) -> None:
    """An unproven consumer must not fall back to an instance-only seal."""
    with pytest.raises(TypeError, match="Unsupported durable receiver use"):
        fingerprints._semantic_fingerprint(getattr(_WeightedUtility(), operation))


def test_dynamic_class_receiver_is_refused_before_solve() -> None:
    """A dynamic lookup cannot produce a persistable model."""

    class Utility:
        weights = frozendict({"positive": 1, "negative": -1})
        field = "weights"

        def __call__(self, *, wealth: ContinuousState) -> FloatND:
            return next(iter(getattr(type(self), self.field).values())) * wealth

    with pytest.raises(
        ModelInitializationError, match="Unsupported durable receiver use"
    ):
        lcm_model.Model(
            regimes={
                "alive": UserRegime(
                    states={"wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)},
                    functions={"utility": Utility()},
                )
            },
            n_periods=1,
            regime_id_class=_PartialRegime,
            initial_nodes=InitialNodes(by_period={0: "alive"}),
            edges={},
        )


class _OpaqueAliases(_WeightedUtility):
    def fused(self) -> int:
        aliases = [self for _ in range(1)]
        return next(iter(type(aliases[0]).weights.values()))

    def nested(self) -> int:
        def inner() -> int:
            return self.marker

        return inner()


@pytest.mark.parametrize("operation", ["fused", "nested"])
def test_receiver_capture_is_refused(operation: str) -> None:
    """Fused store/load and closure capture both transfer the receiver."""
    with pytest.raises(TypeError, match="Unsupported durable receiver use"):
        fingerprints._semantic_fingerprint(getattr(_OpaqueAliases(), operation))


@pytest.mark.parametrize("name", ["type", "vars"])
def test_static_receiver_class_requires_the_real_builtin(
    *, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The spelling of a global cannot establish the consuming operation."""
    callback = _WeightedUtility().__call__ if name == "type" else _Receiver().first
    monkeypatch.setitem(globals(), name, _return_receiver)
    with pytest.raises(TypeError, match="Unsupported durable receiver use"):
        fingerprints._semantic_fingerprint(callback)


class _NamespaceAlias(_WeightedUtility):
    def __init__(self) -> None:
        super().__init__()
        self.alias = self

    def attribute(self) -> int:
        return next(iter(type(self.alias).weights.values()))

    def dictionary(self) -> int:
        return next(iter(type(self.__dict__["alias"]).weights.values()))

    def namespace(self) -> int:
        return next(iter(type(vars(self)["alias"]).weights.values()))

    def first(self) -> int:
        alias = next(iter(vars(self).values()))
        return next(iter(type(alias).weights.values()))


@pytest.mark.parametrize("operation", ["attribute", "dictionary", "namespace", "first"])
def test_namespace_cannot_return_a_receiver_alias(operation: str) -> None:
    """A cycle anchor is insufficient if a consumer can read through the cycle."""
    receiver = _NamespaceAlias()
    if operation == "first":
        del receiver.marker
    callback = {
        "attribute": receiver.attribute,
        "dictionary": receiver.dictionary,
        "namespace": receiver.namespace,
        "first": receiver.first,
    }[operation]
    assert callback() == 1
    with pytest.raises(TypeError, match=r"Unsupported durable receiver|Cannot durably"):
        fingerprints._semantic_fingerprint(callback)


def _shadow_iter(values: tuple[int, ...]) -> tuple[int, ...]:
    return values[::-1]


class _NamespaceViews(_WeightedUtility):
    def key(self) -> str:
        return next(iter(vars(self).keys()))

    def item(self) -> tuple[str, int]:
        return next(iter(vars(self).items()))

    def value(self) -> int:
        return next(iter(vars(self).values()))

    def nested(self) -> int:
        return next(iter(type(vars(self)["pair"][0]).weights.values()))


@pytest.mark.parametrize("operation", ["key", "item", "value"])
def test_first_namespace_read_preserves_later_cycles(operation: str) -> None:
    """A later back-reference is not returned by the first-entry observation."""
    receiver = _NamespaceViews()
    vars(receiver)["pair"] = (receiver,)
    callback = getattr(receiver, operation)
    digest = fingerprints._semantic_fingerprint
    observed = callback()
    assert observed == {"key": "marker", "item": ("marker", 0), "value": 0}[operation]
    baseline = digest(callback)
    receiver.marker = 1
    assert digest(callback) != baseline


def test_nested_receiver_escape_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A nested alias must not escape through a subscript or an unknown iterator."""
    receiver = _NamespaceViews()
    vars(receiver)["pair"] = (receiver,)
    with pytest.raises(TypeError, match="Unsupported durable receiver use"):
        fingerprints._semantic_fingerprint(receiver.nested)
    monkeypatch.setitem(globals(), "iter", _shadow_iter)
    with pytest.raises(TypeError, match="Unsupported durable receiver use"):
        fingerprints._semantic_fingerprint(receiver.value)


def _metadata_utility() -> int:
    return 0


def _global_metadata_keys() -> tuple[str, ...]:
    return tuple(vars(_metadata_utility))


def _named_metadata_field() -> int:
    # The fixture attaches scale directly to a Python function.
    return _metadata_utility.scale  # ty: ignore[missing-attribute]


def test_function_namespace_keys_bind_unfiltered_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw global and closure reads observe metadata placement, named reads do not."""

    def observer(*, first: bool) -> Callable[[], tuple[str, ...]]:
        def target() -> int:
            return 0

        fields = vars(target)
        fields["scale"] = 1
        fields["__signature__"] = inspect.signature(target)
        if first:
            fields["scale"] = fields.pop("scale")
        monkeypatch.setitem(globals(), "_metadata_utility", target)

        def read() -> tuple[str, ...]:
            return tuple(target.__dict__)

        return read

    def identities(*, first: bool) -> tuple[str, str, str]:
        callback = observer(first=first)
        digest = fingerprints._semantic_fingerprint
        assert callback() == _global_metadata_keys()
        return (
            digest(callback),
            digest(_global_metadata_keys),
            digest(_named_metadata_field),
        )

    left = identities(first=False)
    assert left == identities(first=False)
    right = identities(first=True)
    assert left[0] != right[0]
    assert left[1] != right[1]
    assert left[2] == right[2]


def test_callback_namespace_alias_does_not_expose_an_opaque_cache() -> None:
    """A stored reference may inspect cache payloads rather than just keys."""

    def read() -> int:
        alias = read
        return len(vars(alias)["__beartype_args_lens"])

    vars(read)["__beartype_args_lens"] = (1, 2)
    assert read() == 2
    with pytest.raises(TypeError, match="Unsupported durable callback"):
        fingerprints._semantic_fingerprint(read)


def test_callback_namespace_observation_requires_builtin_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shadowed len can inspect payloads instead of counting keys."""

    def read() -> int:
        return len(vars(read))

    def payload(fields: dict[str, tuple[int, ...]]) -> int:
        return fields["__beartype_args_lens"][0]

    vars(read)["__beartype_args_lens"] = (23,)
    monkeypatch.setitem(globals(), "len", payload)
    assert read() == 23
    with pytest.raises(TypeError, match="Unsupported durable callback"):
        fingerprints._semantic_fingerprint(read)


def _carried_score_key(callback: Callable[[], int]) -> str:
    return next(iter(vars(callback)))


class _ScoreCarrier:
    def __init__(self, score: Callable[[], int]) -> None:
        self.score = score

    def first(self) -> str:
        return next(iter(vars(self.score)))

    def __call__(self) -> str:
        return self.first()


def test_indirect_callback_namespace_consumers_fail_closed() -> None:
    """A normal invocation may not license arbitrary inspection of its argument."""

    def token() -> int:
        return 17

    vars(token).update(scale=1, __signature__=inspect.signature(token))
    carriers = frozendict({"token": (token,)})
    score = _ScoreCarrier(token)
    obtain = vars

    def sequence() -> tuple[str, ...]:
        return tuple(vars(carriers["token"][0]))

    def alias() -> tuple[str, ...]:
        score = carriers["token"][0]
        return tuple(score.__dict__)

    def indirect() -> tuple[str, ...]:
        return tuple(obtain(carriers["token"][0]))

    def forwarded() -> str:
        return _carried_score_key(carriers["token"][0])

    def nested() -> tuple[str, ...]:
        return tuple(next(iter(vars(item))) for item in carriers["token"])

    def dynamic(*, field: str = "__dict__") -> tuple[str, ...]:
        return tuple(getattr(carriers["token"][0], field))

    def comprehension() -> list[str]:
        return [next(iter(vars(item))) for item in carriers["token"]]

    for callback in (
        sequence,
        alias,
        indirect,
        forwarded,
        nested,
        dynamic,
        comprehension,
        score,
        score.first,
        partial(_carried_score_key, token),
        partial(vars, token),
    ):
        with pytest.raises(TypeError, match="Unsupported durable callback"):
            fingerprints._semantic_fingerprint(callback)


def test_indirect_metadata_payload_is_refused() -> None:
    """Direct reads of normalized metadata must not bypass namespace checks."""

    def token() -> int:
        return 17

    vars(token)["__beartype_args_lens"] = (7,)
    carrier = (token,)

    def read() -> int:
        return carrier[0].__beartype_args_lens[0]  # ty: ignore[missing-attribute]

    assert read() == 7
    with pytest.raises(TypeError, match="Unsupported durable callback"):
        fingerprints._semantic_fingerprint(read)


def test_bound_and_unbound_function_visits_are_distinct() -> None:
    """The same code needs a separate proof when used as a plain function."""
    instance = _Receiver()
    vars(instance)["x"] = 1
    digest = fingerprints._semantic_fingerprint
    assert digest(instance.first)
    carried = _Receiver.first
    for graph in ((instance.first, carried), (carried, instance.first)):
        with pytest.raises(TypeError, match="Unsupported durable callback"):
            digest(graph)


@categorical(ordered=False)
class _Work:
    no: ScalarInt
    part_time: ScalarInt
    full_time: ScalarInt


_N_WORK = len(dataclasses.fields(_Work))


def _counts_fields(*, wealth: ContinuousState) -> FloatND:
    return wealth * len(dataclasses.fields(_Work))


def _counts_annotations(*, wealth: ContinuousState) -> FloatND:
    return wealth * len(_Work.__annotations__)


def _calls_a_counting_helper(*, wealth: ContinuousState) -> FloatND:
    return 2.0 * _counts_fields(wealth=wealth)


def _uses_the_constant(*, wealth: ContinuousState) -> FloatND:
    return wealth * _N_WORK


class _Payoffs:
    work = _Work

    def counts_fields(self, *, wealth: ContinuousState) -> FloatND:
        return wealth * len(dataclasses.fields(self.work))

    def calls_a_counting_method(self, *, wealth: ContinuousState) -> FloatND:
        return 2.0 * self.counts_fields(wealth=wealth)


@pytest.mark.parametrize(
    ("utility", "named"),
    [
        (_counts_fields, "_counts_fields"),
        (_counts_annotations, "_counts_annotations"),
        (_calls_a_counting_helper, "_counts_fields"),
        (_Payoffs().counts_fields, "_Payoffs.counts_fields"),
        (_Payoffs().calls_a_counting_method, "_Payoffs.counts_fields"),
    ],
)
def test_refused_class_use_names_the_function_and_the_way_out(
    *, utility: Callable[..., FloatND], named: str
) -> None:
    """The message says where the class is used and what to write instead."""
    with pytest.raises(ModelInitializationError) as raised:
        _model_with_utility(utility)
    message = str(raised.value)
    assert "In regime 'alive', `functions` entry 'utility': " in message
    assert message.count("This happened in the function ") == 1
    assert message.endswith(f"in the function {__name__}.{named}.")
    assert "`N_WORK = len(fields(_Work))`" in message
    _model_with_utility(_uses_the_constant)


def test_refused_declaration_names_every_regime_that_holds_it() -> None:
    """A function shared by two regimes is reported for both, the others are not."""
    living = UserRegime(
        states={"wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)},
        functions={"utility": _counts_fields},
    )
    with pytest.raises(ModelInitializationError) as raised:
        lcm_model.Model(
            regimes={
                "low": living,
                "middle": living.replace(functions={"utility": _uses_the_constant}),
                "high": living,
            },
            n_periods=1,
            regime_id_class=_LowMiddleHigh,
            initial_nodes=InitialNodes(by_period={0: ("low", "middle", "high")}),
            edges={},
        )
    assert (
        "In regime 'high', `functions` entry 'utility'; "
        "regime 'low', `functions` entry 'utility': "
    ) in str(raised.value)


def test_refused_function_is_found_behind_another_refused_function() -> None:
    """Both regimes hold both functions, in opposite phases; both are named."""

    def living(
        *, solve: Callable[..., FloatND], simulate: Callable[..., FloatND]
    ) -> UserRegime:
        return UserRegime(
            states={"wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)},
            functions={"utility": Phased(solve=solve, simulate=simulate)},
        )

    with pytest.raises(ModelInitializationError) as raised:
        lcm_model.Model(
            regimes={
                "low": living(solve=_counts_fields, simulate=_counts_annotations),
                "middle": living(solve=_uses_the_constant, simulate=_uses_the_constant),
                "high": living(solve=_counts_annotations, simulate=_counts_fields),
            },
            n_periods=1,
            regime_id_class=_LowMiddleHigh,
            initial_nodes=InitialNodes(by_period={0: ("low", "middle", "high")}),
            edges={},
        )
    assert (
        "In regime 'high', `functions` entry 'utility'; "
        "regime 'low', `functions` entry 'utility': "
    ) in str(raised.value)


@categorical(ordered=False)
class _LowMiddleHigh:
    low: ScalarInt
    middle: ScalarInt
    high: ScalarInt
