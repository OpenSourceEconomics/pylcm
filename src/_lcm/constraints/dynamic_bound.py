"""Named, scalar borrowing floors and their model-owned dependency contract."""

import inspect
from dataclasses import dataclass, replace
from typing import Literal, no_type_check, overload

import jax
import jax.numpy as jnp
from dags import concatenate_functions, get_annotations
from numpy.typing import DTypeLike

from _lcm.constraints.ir import Const
from _lcm.constraints.processed import (
    ProcessedConstraint,
    normalize_constraints,
    resolved_constraint_declarations,
)
from _lcm.dtypes import as_canonical_float, canonical_float_dtype
from _lcm.post_decision_bound import (
    BoundDependencyEntry,
    PostDecisionBoundSpec,
    _PostDecisionLowerBound,
)
from _lcm.regime_building.age_specialization import resolve_node
from _lcm.regime_law import RegimeLaw
from _lcm.time import TimeAxis, coordinate_kind, specialization_coordinate_at
from _lcm.typing import AgeValue
from _lcm.variables import from_regime
from lcm.condition import Ref
from lcm.exceptions import ModelInitializationError
from lcm.transition import AgeSpecializedFunction
from lcm.typing import (
    FloatND,
    FunctionName,
    ParameterName,
    ReferenceName,
    RegimeName,
    UserFunction,
)
lazy from lcm.regime import Regime as UserRegime


@dataclass(frozen=True, kw_only=True, eq=False)
class ScalarFloor:
    """Preserve a floor's signature while checking its real scalar result.

    This is where the engine receives a callable floor: an integer result, such
    as `return 0`, is converted to the canonical float dtype, while a Boolean,
    complex or non-scalar result is refused.
    """

    function: UserFunction
    """Original producer, composed through the ordinary DAG."""
    constraint_name: str
    """Declaration named in result diagnostics."""

    @property
    def __lcm_sources__(self) -> tuple[UserFunction, ...]:
        """The producer the user wrote, for the role check."""
        return (self.function,)

    def __post_init__(self) -> None:
        object.__setattr__(self, "__signature__", inspect.signature(self.function))
        object.__setattr__(self, "__annotations__", get_annotations(self.function))
        object.__setattr__(self, "__name__", self.constraint_name + "_lower")

    @no_type_check
    def __call__(self, *args: FloatND, **kwargs: FloatND) -> FloatND:
        value = as_canonical_float(
            value=self.function(*args, **kwargs),
            source=f"Borrowing bound '{self.constraint_name}'",
        )
        if value.ndim != 0:
            raise ModelInitializationError(
                f"Borrowing bound '{self.constraint_name}' must return a scalar; "
                f"got shape {value.shape}."
            )
        return value


@dataclass(frozen=True, kw_only=True)
class _ScalarFloorFactory:
    """Check each concrete producer selected by existing age normalization."""

    function: AgeSpecializedFunction
    constraint_name: str

    def __call__(self, age: AgeValue) -> UserFunction:
        return ScalarFloor(
            function=self.function.build(age), constraint_name=self.constraint_name
        )


def get_floor_node(*, function: UserFunction, constraint_name: str) -> UserFunction:
    """Keep temporal markers visible and check every concrete scalar producer."""
    if isinstance(function, ScalarFloor):
        return function
    if isinstance(function, AgeSpecializedFunction):
        return replace(
            function,
            build=_ScalarFloorFactory(
                function=function, constraint_name=constraint_name
            ),
        )
    return ScalarFloor(function=function, constraint_name=constraint_name)


@overload
def get_floor_source(*, function: UserFunction) -> UserFunction: ...


@overload
def get_floor_source(*, function: None) -> None: ...


def get_floor_source(*, function: UserFunction | None) -> UserFunction | None:
    """Return the declared producer behind a scalar-result check."""
    if isinstance(function, ScalarFloor):
        return function.function
    if isinstance(function, AgeSpecializedFunction) and isinstance(
        function.build, _ScalarFloorFactory
    ):
        return function.build.function
    return function


def _bound_surface(
    *,
    user_regime: UserRegime,
    regime_name: RegimeName,
    name: str,
    constraint: ProcessedConstraint,
) -> tuple[tuple[str, str, str, str], Const | Ref] | None:
    """Identify a single contextual floor and retain its complete liquid margin."""
    declaration = constraint.declaration
    margin = getattr(user_regime, "liquid", None)
    if isinstance(declaration, _PostDecisionLowerBound):
        roles = (
            declaration.liquid_state,
            declaration.action,
            declaration.resources_target,
            declaration.post_decision,
        )
        if margin is not None and roles != (
            margin.state,
            margin.action,
            margin.resources_name,
            margin.post_decision_state,
        ):
            raise ModelInitializationError(
                f"Borrowing bound '{name}' in regime '{regime_name}' uses a "
                f"different liquid margin."
            )
    elif margin is not None:
        roles = (
            margin.state,
            margin.action,
            margin.resources_name,
            margin.post_decision_state,
        )
    else:
        return None
    surfaces = constraint.boundary_surfaces
    if surfaces is None or len(surfaces) != 1:
        return None
    surface = surfaces[0]
    post = roles[3]
    if (
        surface.op != ">="
        or not isinstance(surface.left, Ref)
        or surface.left.name != post
    ):
        return None
    if not isinstance(surface.right, (Const, Ref)):
        return None
    return roles, surface.right


def _literal_bound_isfinite(*, value: jax.Array) -> jax.Array:
    """Original finite predicate, separated from its admitted scalar upload."""
    return jnp.isfinite(value)


def validate_declared_bounds(
    *,
    user_regime: UserRegime,
    regime_name: RegimeName,
    law: RegimeLaw,
    ages: TimeAxis,
    periods: tuple[int, ...],
) -> tuple[PostDecisionBoundSpec, ...]:
    """Validate both floor spellings at every active temporal/phase resolution."""
    normalized = normalize_constraints(
        constraints=resolved_constraint_declarations(
            constraints=user_regime.decomposed_constraints
        )
    )
    # A stochastic process has discrete topology but is read at its float node
    # values, like a continuous state; only genuinely discrete variables are codes.
    dtypes: dict[str, DTypeLike] = {
        name: canonical_float_dtype()
        if info.topology == "continuous" or info.is_process
        else jnp.int32
        for name, info in from_regime(user_regime=user_regime).info.items()
    }
    dtypes["period"] = jnp.int32
    if coordinate_kind(ages) == "age":
        dtypes["age"] = ages.values.dtype
    known_dtypes = frozendict(dtypes)
    specs = []
    for name in user_regime.constraint_order:
        constraint = normalized[name]
        recognized = _bound_surface(
            user_regime=user_regime,
            regime_name=regime_name,
            name=name,
            constraint=constraint,
        )
        if recognized is None:
            continue
        roles, right = recognized
        post = roles[3]
        if isinstance(right, Const):
            finite = jnp.isfinite(
                jnp.asarray(right.value, dtype=canonical_float_dtype())
            )
            if not bool(finite):
                raise ModelInitializationError(
                    f"Borrowing bound '{name}' in regime '{regime_name}' must "
                    f"be finite in the canonical float dtype."
                )
            specs.append(
                PostDecisionBoundSpec(
                    post_decision=post,
                    liquid_state=roles[0],
                    action=roles[1],
                    resources_target=roles[2],
                    kind="literal",
                    literal_value=float(right.value),
                    lower_target=None,
                    lower_inputs=(),
                    dependency_identity=(((), right.value),),
                    declaration_names=(name,),
                )
            )
            continue
        target = right.name
        forbidden = {roles[0], *user_regime.actions}
        outer = getattr(user_regime, "outer_continuous", None)
        if outer is not None:
            forbidden.update((outer.action, outer.post_decision_state))
        current_identity, lower_inputs = _resolved_rhs_contract(
            user_regime=user_regime,
            regime_name=regime_name,
            law=law,
            ages=ages,
            periods=periods,
            name=name,
            target=target,
            forbidden=frozenset(forbidden),
            known_dtypes=known_dtypes,
        )
        specs.append(
            PostDecisionBoundSpec(
                post_decision=post,
                liquid_state=roles[0],
                action=roles[1],
                resources_target=roles[2],
                kind="dag",
                literal_value=None,
                lower_target=target,
                lower_inputs=tuple(sorted(lower_inputs)),
                dependency_identity=current_identity,
                declaration_names=(name,),
            )
        )
    return tuple(specs)


def _resolved_rhs_contract(
    *,
    user_regime: UserRegime,
    regime_name: RegimeName,
    law: RegimeLaw,
    ages: TimeAxis,
    periods: tuple[int, ...],
    name: str,
    target: FunctionName,
    forbidden: frozenset[str],
    known_dtypes: frozendict[str, DTypeLike],
) -> tuple[
    tuple[tuple[tuple[str, ...], tuple[BoundDependencyEntry, ...]], ...], frozenset[str]
]:
    """Resolve every active RHS and compare canonical phase identities."""
    current_identity = []
    lower_inputs = set()
    for period in periods or (0,):
        age = specialization_coordinate_at(ages=ages, step=period)
        phase_paths = []
        solve_pool = user_regime.get_all_functions(phase="solve", law=law)
        simulate_pool = user_regime.get_all_functions(phase="simulate", law=law)
        for declared_pool in (solve_pool, simulate_pool):
            paths, identity, pool = _walk_rhs(
                declared_pool=declared_pool,
                solve_pool=solve_pool,
                age=age,
                target=target,
                fixed_inputs=frozenset(
                    {
                        *user_regime.states,
                        *user_regime.actions,
                        *user_regime.derived_categoricals,
                        "age",
                        "period",
                    }
                ),
                forbidden=frozenset(forbidden),
                constraint_name=name,
                regime_name=regime_name,
            )
            phase_paths.append(identity)
            for path in paths:
                leaf = path[-1]
                if leaf in forbidden:
                    raise ModelInitializationError(
                        f"Borrowing bound '{name}' in regime '{regime_name}' "
                        f"reads forbidden leaf "
                        f"'{leaf}' through {' -> '.join(path)}."
                    )
                lower_inputs.add(leaf)
            _validate_scalar_trace(
                pool=pool, target=target, name=name, known_dtypes=known_dtypes
            )
        if phase_paths[0] != phase_paths[1]:
            raise ModelInitializationError(
                f"Borrowing bound '{name}' in regime '{regime_name}' has "
                f"phase-varying RHS "
                f"dependencies at '{target}': "
                f"{sorted({p[0][-1] for p in phase_paths[0] if p[0]})}."
            )
        current_identity.append(((str(period),), tuple(phase_paths[0])))
    return tuple(current_identity), frozenset(lower_inputs)


def _walk_rhs(
    *,
    declared_pool: frozendict[FunctionName, UserFunction],
    solve_pool: frozendict[FunctionName, UserFunction],
    age: AgeValue,
    target: FunctionName,
    fixed_inputs: frozenset[str],
    forbidden: frozenset[str],
    constraint_name: str,
    regime_name: RegimeName,
) -> tuple[
    tuple[tuple[ReferenceName, ...], ...],
    tuple[BoundDependencyEntry, ...],
    frozendict[FunctionName, UserFunction],
]:
    """Retain leaf paths, producer identities and the functions the floor reads.

    A function is built for `age` only when the walk reaches it, so a function the
    floor does not read is never built. A regime can be solved at ages no agent
    reaches, where a simulation-only factory need not be valid. If the floor reads
    one, the floor varies by phase, which is refused before the factory is called.
    """
    paths = []
    identity: list[BoundDependencyEntry] = []
    reached: list[tuple[FunctionName, UserFunction]] = []

    def visit(*, name: ReferenceName, path: tuple[ReferenceName, ...]) -> None:
        if name in path:
            raise ModelInitializationError(
                f"Borrowing floor has a dependency cycle: {' -> '.join((*path, name))}."
            )
        node = declared_pool.get(name)
        new_path = (*path, name)
        if name in forbidden:
            raise ModelInitializationError(
                f"Borrowing bound '{constraint_name}' in regime "
                f"'{regime_name}' reads forbidden dependency "
                f"'{name}' through {' -> '.join(new_path)}."
            )
        if node is None:
            paths.append(new_path)
            owner: tuple[
                Literal["parameter"], RegimeName, FunctionName, ParameterName
            ] = ("parameter", regime_name, path[-1] if path else target, name)
            identity.append((new_path[1:], name if name in fixed_inputs else owner))
            return
        if isinstance(node, AgeSpecializedFunction) and node != solve_pool.get(name):
            raise ModelInitializationError(
                f"Borrowing bound '{constraint_name}' in regime '{regime_name}' has "
                f"phase-varying RHS dependencies at '{target}': ['{name}']."
            )
        function = resolve_node(node=node, age=age)
        reached.append((name, function))
        source = get_floor_source(function=node)
        identity.append(
            (
                new_path[1:],
                (source, source.signature(age))
                if isinstance(source, AgeSpecializedFunction)
                else source,
            )
        )
        for argument in sorted(inspect.signature(function).parameters):
            visit(name=argument, path=new_path)

    visit(name=target, path=())
    return tuple(paths), tuple(identity), frozendict(reached)


def _validate_scalar_trace(
    *,
    pool: frozendict[str, UserFunction],
    target: FunctionName,
    name: str,
    known_dtypes: frozendict[str, DTypeLike],
) -> None:
    """Check output shape/dtype using abstract leaves rather than numerical probes."""
    function = concatenate_functions(
        functions=pool, targets=target, enforce_signature=False, set_annotations=True
    )
    parameters = inspect.signature(function).parameters
    if any(key not in known_dtypes for key in parameters):
        # Parameter shapes are known only at the actual runtime trace.
        return
    inputs = {key: jax.ShapeDtypeStruct((), known_dtypes[key]) for key in parameters}
    output = jax.eval_shape(function, **inputs)
    if (
        not hasattr(output, "ndim")
        or output.ndim != 0
        or not jnp.issubdtype(output.dtype, jnp.floating)
    ):
        raise ModelInitializationError(
            f"Borrowing bound '{name}' must return a real floating scalar."
        )
