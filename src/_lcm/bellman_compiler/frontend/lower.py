"""Lower a pylcm regime to the Bellman IR.

The front end reads the regime the user wrote (functions, constraints, laws of motion,
processes) and the resolved parameters, traces every function (the bodies level) and
builds the factor graph. Nothing here depends on function or variable names: the
structure comes from the regime's DAG and the facts derived from the bodies.

The lowered IR is deliberately unrewritten: every term and mask has the full scope
(all states and actions), and utility is one term. The rewrite rules then narrow the
scopes and split the terms (see `rules/`).
"""

import dataclasses
import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Protocol, cast, runtime_checkable

import dags
import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import DTypeLike

from _lcm.bellman_compiler.ir import params
from _lcm.bellman_compiler.ir.algebra import MAX_PLUS, Semiring, log_sum_exp_param
from _lcm.bellman_compiler.ir.facts import Facts, analyze
from _lcm.bellman_compiler.ir.graph import (
    MEMBER,
    Aggregator,
    AggregatorArgument,
    BellmanIR,
    EdgeExtension,
    Factor,
    FactorFunction,
    FactorKind,
    FactorSource,
    JointCoordinate,
    Lottery,
    LoweringHooks,
    Period,
    Var,
    VarName,
    VarValues,
    carries_member_axis,
)
from _lcm.bellman_compiler.ir.params import FlatParamsView, ParamAddress
from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.current_iid import AdmittedGroupParams, CurrentIIDPlan
from _lcm.grids import Grid
from _lcm.grids import coordinates as grid_coordinates
from _lcm.params.mapping_leaf import MappingLeaf
from _lcm.regime_building.collective import build_pareto_weights, member_name
from _lcm.regime_building.V import _clip_grid_value
from _lcm.solution.contract import one_member_utility_name
from _lcm.solution.grid_search import GridSearch
from _lcm.typing import ArgumentTree, HostArray, ParamsLeaf, QualifiedName
from lcm import LinearExpectation, Phased, Regime
from lcm.grids import (
    DiscreteGrid,
    IrregSpacedGrid,
    LinSpacedGrid,
    LogSpacedGrid,
    PiecewiseLinSpacedGrid,
    PiecewiseLogSpacedGrid,
)
from lcm.koopmans_aggregation import CESAggregator, LinearAggregator
from lcm.processes import (
    LogNormalIIDProcess,
    NormalIIDProcess,
    NormalMixtureIIDProcess,
    RouwenhorstAR1Process,
    TauchenAR1Process,
    TauchenNormalMixtureAR1Process,
    UniformIIDProcess,
)
from lcm.regime import ActionEntry, FunctionEntry, StateEntry, StateTransitionEntry
from lcm.taste_shocks import ExtremeValueTasteShocks
from lcm.transition import AgeSpecializedGrid, JointTransition
from lcm.typing import (
    FloatND,
    FunctionName,
    IntND,
    ParameterName,
    RegimeName,
    ValueND,
)

# The draw over the rows of the current shocks' joint support.
CURRENT_DRAW = "shocks~"

# A regime function as pylcm finalized it, called with keyword arguments.
type Function = Callable[..., ArgumentTree]

# What a user regime declares for a state, action, law or function.
type Declaration = StateEntry | StateTransitionEntry | ActionEntry | FunctionEntry


@runtime_checkable
class _Coordinates(Protocol):
    """A grid or process locating a value between its nodes, as GridSearch reads."""

    def get_coordinate(self, value: FloatND) -> FloatND:
        """Return the generalized coordinate of `value` on the nodes."""
        ...


class NotRepresentable(Exception):  # noqa: N818 - a reason, raised and reported
    """The regime contains a construct the IR cannot represent."""


# ------------------------------------------------------------------------ the context


@dataclass(frozen=True, kw_only=True)
class TargetContext:
    """A target regime as the source reads it, in the next period."""

    state_names: tuple[VarName, ...]
    grids: Mapping[VarName, HostArray]
    """The state grids' points in the next period."""

    grid_objects: Mapping[VarName, Grid]
    """The state grids in the next period, as pylcm interpolates on them."""

    members: tuple[str, ...] = ("self",)
    """The target's members: its value has a trailing axis over them."""


@dataclass(frozen=True, kw_only=True)
class ModelContext:
    """What the front end reads of one regime and period group, and of its targets."""

    regime: RegimeName
    user: Regime

    functions: Mapping[FunctionName, Function]
    """pylcm's finalized functions, resolved to the group's first period."""

    constraints: Mapping[FunctionName, Function]

    transitions: Mapping[RegimeName, Mapping[FunctionName, Function]]
    """Per target: the laws of motion, or a weight function per lottery."""

    regime_transition_probs: Function | None
    """pylcm's regime transition probabilities; None for a terminal regime."""

    current_plan: CurrentIIDPlan | None
    """The current shocks' plan in the group's first period."""

    state_names: tuple[VarName, ...]
    action_names: tuple[VarName, ...]

    grids: Mapping[VarName, HostArray]
    """The regime's state and action grids in the group's first period."""

    fixed: Mapping[QualifiedName, ParamsLeaf]
    """The regime's and its edges' fixed parameters."""

    terminal: bool
    targets: Mapping[RegimeName, TargetContext]

    flat: FlatParamsView
    """Every regime's flat parameters (shapes and keys matter, not values)."""

    ages: ValueND
    """The age of every period."""

    aggregator: Callable[..., FloatND] | None
    """The model's Koopmans aggregator, as the user wrote it."""

    certainty_equivalent: CertaintyEquivalent | None

    @property
    def runtime_keys(self) -> Mapping[QualifiedName, ParamsLeaf]:
        """Return the regime's runtime parameters."""
        return self.flat.get(self.regime, {})


# --------------------------------------------------------------------------- whitelist

# Regime fields the IR understands. Every other field must hold its default.
_DEFAULT_FIELDS = {
    "joint_transitions": "joint transitions",
    "taste_shocks": "EV1 taste shocks",
    "koopmans_aggregator": "a custom Koopmans aggregator",
    "certainty_equivalent": "a certainty equivalent",
    "shocks": "current-period shocks (ShockGroup)",
    "composition_action": "a composition action (exit, entry)",
}

# Regime fields the IR reads. A field pylcm adds or renames is refused, not ignored.
_LOWERED_FIELDS = {
    "states",
    "state_transitions",
    "actions",
    "functions",
    "constraints",
    "output_only_functions",
    "derived_categoricals",
    "solver",
    "description",
    "members",
    "pareto_objective",
}

# Grids and processes lowered natively; anything else is refused.
_NATIVE_GRIDS = (
    DiscreteGrid,
    LinSpacedGrid,
    LogSpacedGrid,
    IrregSpacedGrid,
    PiecewiseLinSpacedGrid,
    PiecewiseLogSpacedGrid,
    RouwenhorstAR1Process,
    TauchenAR1Process,
    TauchenNormalMixtureAR1Process,
    UniformIIDProcess,
    NormalIIDProcess,
    LogNormalIIDProcess,
    NormalMixtureIIDProcess,
)


def aggregation(
    ctx: ModelContext,
) -> tuple[Callable[..., FloatND] | None, CertaintyEquivalent | None]:
    """Return the aggregator and certainty equivalent of a non-expected-utility regime.

    (None, None): W = utility + discount_factor * E[V'], which the IR folds into the
    max-plus sum. Otherwise the aggregator the regime runs in the solve (its own, else
    the model's) and its certainty equivalent, None when that is the linear
    expectation. A field the regime leaves unset takes the model's.
    """
    user = ctx.user
    agg = (
        user.get_koopmans_aggregator(phase="solve")
        or ctx.aggregator
        or LinearAggregator()
    )
    ce = user.certainty_equivalent or ctx.certainty_equivalent
    ce = None if ce is None or isinstance(ce, LinearExpectation) else ce
    if type(agg) is LinearAggregator and ce is None:
        return None, None
    if isinstance(agg, Mapping) or isinstance(ce, Mapping):
        msg = f"{ctx.regime}: per-member aggregators (one value per member)"
        raise NotRepresentable(msg)
    # a user aggregator returns its value as an array
    return cast("Callable[..., FloatND]", agg), ce


def _leaves(declaration: Declaration) -> Iterator[Declaration]:
    """Yield a declaration and what it wraps: per-target dicts and phase variants."""
    yield declaration
    if isinstance(declaration, Mapping):
        for v in declaration.values():
            yield from _leaves(v)
    if isinstance(declaration, Phased):
        yield from _leaves(declaration.solve)
        yield from _leaves(declaration.simulate)


def _unphased(declaration: Declaration) -> Declaration:
    return declaration.solve if isinstance(declaration, Phased) else declaration


def unsupported(user: Regime) -> str | None:  # noqa: C901, PLR0911, PLR0912 - one refusal per construct
    """Return why the IR cannot represent a user regime, or None.

    A whitelist, not a blacklist: a construct the IR does not know is refused.
    """
    if type(user) is not Regime:
        return f"is a {type(user).__name__}, not a plain Regime"
    if not isinstance(user.solver, GridSearch):
        return f"uses solver {type(user.solver).__name__}"
    for f in dataclasses.fields(user):
        if f.name in _LOWERED_FIELDS or f.name in _DEFAULT_FIELDS:
            continue
        default = (
            f.default_factory()
            if f.default_factory is not dataclasses.MISSING
            else f.default
        )
        if getattr(user, f.name) != default:
            return f"declares {f.name!r}, a Regime field the IR does not know"
    for name, what in _DEFAULT_FIELDS.items():
        value = getattr(user, name)
        if name == "koopmans_aggregator" and type(value) in (
            LinearAggregator,
            CESAggregator,
        ):
            continue
        if name == "certainty_equivalent" and isinstance(value, CertaintyEquivalent):
            continue
        if name == "taste_shocks" and isinstance(value, ExtremeValueTasteShocks):
            continue  # lowered: log-sum-exp over the discrete actions
        if name == "shocks":
            continue  # current-period shocks: a fed draw summed outside the actions
        if name == "composition_action":
            # solved by the composition kernel, which refuses what it does not
            # lower (`composition.unsupported_composition`); this regime's IR is
            # its ordinary problem, without the composition action
            continue
        if value is not None and not (hasattr(value, "__len__") and len(value) == 0):
            shown = (
                f"{what} ({type(value).__name__})"
                if name in ("koopmans_aggregator", "certainty_equivalent")
                else what
            )
            return f"declares {shown}; the IR has no factor for it yet"
    for name, declared in {**user.states, **user.actions}.items():
        if isinstance(declared, Phased) and callable(declared.solve):
            continue  # a carried state: a derived function in the solve, no grid axis
        grid = _unphased(declared)  # the solve uses the solve-phase grid
        if isinstance(grid, AgeSpecializedGrid):
            continue  # built per period group; the built grid must be a native type
        if not isinstance(grid, _NATIVE_GRIDS):
            return f"{name!r} is a {type(grid).__name__}"
        if getattr(grid, "off_grid", "extrapolate") == "raise" and not hasattr(
            grid, "compute_transition_probs"
        ):
            return (
                f"{name!r} declares off_grid='raise' (needs GridSearch's landing "
                "counts)"
            )
    # laws and functions are read from pylcm's finalized regime (pieces composed,
    # per-target laws resolved); refuse only the forms whose semantics the IR lacks
    for kind, declarations in (
        ("law of motion of", user.state_transitions),
        ("function", user.functions),
    ):
        for name, declaration in declarations.items():
            for leaf in _leaves(declaration):
                if isinstance(leaf, JointTransition):
                    return f"{kind} {name!r} is a {type(leaf).__name__}"
    return None


# ----------------------------------------------------------------------------- binding


class _Bound:
    """A finalized function with its parameters bound; variables and DAG nodes free.

    Runtime parameters are read from the flat parameters current when the function is
    traced (`params.runtime`), so they are inputs of the compiled program; fixed
    parameters are constants, as GridSearch binds them.
    """

    def __init__(
        self,
        *,
        fn: Function,
        name: FunctionName,
        consts: Mapping[ParameterName, ParamsLeaf],
        runtime: Mapping[ParameterName, ParamAddress],
        free: tuple[ParameterName, ...],
    ) -> None:
        self.fn = fn
        self.consts = consts
        self.runtime = runtime
        self.__name__ = name
        self.__signature__ = inspect.Signature(
            [inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY) for a in free]
        )
        self.edge_rows: EdgeRows | None = None

    def __call__(self, **kwargs: ArgumentTree) -> ArgumentTree:
        runtime = {a: params.get(regime=r, key=k) for a, (r, k) in self.runtime.items()}
        return self.fn(**self.consts, **runtime, **kwargs)


@dataclass(frozen=True, kw_only=True)
class EdgeRows:
    """pylcm's extension of a process beyond its outer nodes, bound like its weight."""

    neighbour: _Bound
    distance: _Bound
    in_solve: bool


class _Pick:
    """One target's entry of the regime transition probabilities."""

    def __init__(self, *, probabilities: _Bound, target: RegimeName) -> None:
        self.probabilities = probabilities
        self.target = target
        self.__name__ = f"P[{target}]"
        self.__signature__ = probabilities.__signature__

    def __call__(self, **kwargs: ArgumentTree) -> ArgumentTree:
        probabilities = cast(
            "Mapping[RegimeName, ArgumentTree]", self.probabilities(**kwargs)
        )
        return probabilities[self.target]


def _bind(
    *,
    fn: Function,
    name: FunctionName,
    ctx: ModelContext,
    dag_names: set[FunctionName],
) -> _Bound:
    """Bind a finalized function's parameters; keep variables, DAG nodes, period free.

    pylcm's finalized functions name their parameters by their qualified flat keys
    (`work_disutility__work_disutility_grid`); a function built from a specialized
    factory names them as the user wrote them.
    """
    regime = ctx.regime
    own = ctx.runtime_keys
    signature = list(inspect.signature(fn).parameters)
    variables = set(ctx.state_names) | set(ctx.action_names)
    consts: dict[ParameterName, ParamsLeaf] = {}
    runtime: dict[ParameterName, ParamAddress] = {}
    for a in signature:
        if a in variables or a in dag_names or a in ("period", "age"):
            continue
        keys = (a, f"{name}__{a}", f"{regime}__{name}__{a}")
        # the regime's own runtime params, then its own fixed params, and only then
        # another regime's runtime params: a key that is fixed here can be a runtime
        # param of another regime with a different value (ACA's plan premium)
        found = next(((regime, k) for k in keys if k in own), None)
        fixed_key = next((k for k in keys if k in ctx.fixed), None)
        if found is None and fixed_key is None:
            found = next(
                (
                    (r, k)
                    for k in keys
                    for r, flat in ctx.flat.items()
                    if r != "edges" and k in flat
                ),
                None,
            )
        if found is not None:
            runtime[a] = found
        elif fixed_key is not None:
            value = ctx.fixed[fixed_key]
            # structured fixed params (MappingLeaf, e.g. tax brackets) pass through
            consts[a] = value if isinstance(value, MappingLeaf) else jnp.asarray(value)
        else:
            msg = f"{regime}: no parameter value for argument {a!r} of {name!r}"
            raise NotRepresentable(msg)
    free = tuple(a for a in signature if a not in consts and a not in runtime)
    return _Bound(fn=fn, name=name, consts=consts, runtime=runtime, free=free)


def regime_probabilities(ctx: ModelContext) -> dict[RegimeName, _Pick]:
    """Return per target its regime transition probability, parameters bound.

    Call inside `params.runtime`: the targets are read off one evaluation.
    """
    fn = ctx.regime_transition_probs
    if fn is None:
        return {}
    signature = list(inspect.signature(fn).parameters)
    edges = ctx.flat.get("edges", {}).get(ctx.regime, {})
    consts = {a: ctx.fixed[a] for a in signature if a in ctx.fixed}
    runtime = {
        a: (f"edges/{ctx.regime}", a)
        for a in signature
        if a not in ctx.fixed and a in edges
    }
    free = tuple(a for a in signature if a not in consts and a not in runtime)
    bound = _Bound(fn=fn, name="P", consts=consts, runtime=runtime, free=free)
    probe = cast(
        "Mapping[RegimeName, FloatND]",
        bound(
            **{
                a: jnp.asarray(ctx.grids[a][0])
                if a in ctx.grids
                else jnp.asarray(0, jnp.int32)
                for a in free
            }
        ),
    )
    return {t: _Pick(probabilities=bound, target=t) for t in probe}


def regime_functions(
    *,
    ctx: ModelContext,
    targets: tuple[RegimeName, ...],
    fed: frozenset[VarName],
) -> dict[FunctionName, _Bound | _Pick]:
    """Return a regime's finalized functions, parameters bound, keyed as in the DAG.

    - DAG functions under their names, constraints as `constraint:<name>`;
    - deterministic laws as `next_<state>@<target>`;
    - weights as `weight_<target>__next_<state>` (pylcm's own weight functions);
    - regime transition probabilities as `P[<target>]`.
    """
    raw = {n: f for n, f in ctx.functions.items() if not n.startswith("weight_")}
    dag_names = set(raw) | set(fed)
    raw.update({f"constraint:{k}": v for k, v in ctx.constraints.items()})
    for target in targets:
        for law, f in ctx.transitions.get(target, {}).items():
            weight = f"weight_{target}__{law}"
            if weight in ctx.functions:
                raw[weight] = ctx.functions[weight]
            else:
                raw[f"{law}@{target}"] = f
    out: dict[FunctionName, _Bound | _Pick] = {}
    for k, f in raw.items():
        bound = _bind(fn=f, name=k, ctx=ctx, dag_names=dag_names)
        rows = getattr(f, "edge_rows", None)
        if rows is not None:
            bound.edge_rows = EdgeRows(
                neighbour=_bind(
                    fn=rows.neighbour, name=k, ctx=ctx, dag_names=dag_names
                ),
                distance=_bind(fn=rows.distance, name=k, ctx=ctx, dag_names=dag_names),
                in_solve=bool(rows.in_solve),
            )
        out[k] = bound
    for target, p in regime_probabilities(ctx).items():
        if target in targets:
            out[f"P[{target}]"] = p
    return out


def _is_discrete(grid: HostArray) -> bool:
    return bool(np.issubdtype(np.asarray(grid).dtype, np.integer))


# ---------------------------------------------------------------- factor functions


@dataclass(frozen=True)
class _MemberUtilities:
    """Every member's utility at a point, read at the point's member index."""

    utilities: tuple[FactorFunction, ...]
    """Each member's composed utility, in member order."""

    def __call__(self, *, values: VarValues, period: Period) -> ArgumentTree:
        stacked = jnp.stack(
            [
                jnp.asarray(u(values=values, period=period), dtype=float)
                for u in self.utilities
            ]
        )
        return stacked[values[MEMBER]]


class _Composed:
    """A DAG function and everything it depends on, as a function of the variables.

    Called with the variables' values and the period: every other argument is the
    period, the age, a current shock's realised value, a lottery's node, or a node of a
    variable outside the factor's exact scope (any node serves).
    """

    def __init__(
        self,
        *,
        lowering: _Lowering,
        target: FunctionName,
        extra: Mapping[FunctionName, Function] | None = None,
        block: RegimeName | None = None,
    ) -> None:
        funcs = lowering.funcs
        fns: dict[FunctionName, Function] = {
            k: v
            for k, v in funcs.items()
            if not k.startswith(("constraint:", "P[", "weight_")) and "@" not in k
        }
        fns.update(extra or {})
        if target in funcs and target not in fns:
            fns[target] = funcs[target]
        self.concatenated = dags.concatenate_functions(functions=fns, targets=target)
        self.args = tuple(inspect.signature(self.concatenated).parameters)
        self.lowering = lowering
        self.block = block

    def __call__(self, *, values: VarValues, period: Period) -> ArgumentTree:
        low = self.lowering
        feeds = low.feeds.get(self.block, {}) if self.block is not None else {}
        kw = {}
        for a in self.args:
            if a == "period":
                kw[a] = period
            elif a == "age":
                kw[a] = low.ctx.ages[period]
            elif a in low.fed and low.realise is not None:
                kw[a] = low.realise(values=values, period=period)[0][
                    a
                ]  # the shock at this row
            elif a in feeds:
                kw[a] = feeds[a].value(
                    values=values, period=period
                )  # the block draw's node
            else:
                # an argument outside the factor's exact scope does not change its
                # value; any node serves, as a JAX array (pylcm type-checks arguments)
                kw[a] = (
                    values[a]
                    if a in values
                    else jnp.asarray(low.vars[a].values[0] if a in low.vars else 0)
                )
        return self.concatenated(**kw)


@dataclass(frozen=True, eq=False)
class _Realiser:
    """pylcm's realisation of the current shocks at one row of their joint support.

    Returns (physical value of every shock, weight of the row): `plan.realise_nodes`
    with the group parameters from the flat parameters, the plan's node banks and rows.
    In a decision (simulation) the agent's realised shocks, the one row of a known
    outcome.
    """

    plan: CurrentIIDPlan
    ctx: ModelContext
    vars: Mapping[VarName, Var]

    def __call__(
        self, *, values: VarValues, period: Period
    ) -> tuple[dict[VarName, FloatND | IntND], FloatND]:
        plan = self.plan
        agent = params.realised_shocks()
        if agent is not None:
            return {k: agent[k] for k in plan.physical_names}, jnp.asarray(1.0)
        arguments = {
            s: values.get(s, self.vars[s].values[0] if s in self.vars else 0)
            for s in plan.state_inputs
        }
        arguments.update(period=period, age=self.ctx.ages[period])
        group_params = {
            g: {k: params.get(regime=g, key=k) for k in self.ctx.flat.get(g, {})}
            for g, _, _ in plan.bindings
        }
        physical, factors, _ = plan.realise_nodes(
            arguments=arguments,
            group_params=cast("AdmittedGroupParams", group_params),
            node_operands=plan.node_operands,
            indices=plan.indices,
        )
        row = values.get(CURRENT_DRAW, 0)
        return (
            {k: jnp.asarray(v)[row] for k, v in physical.items()},
            jnp.prod(jnp.asarray(factors), axis=0),
        )


@dataclass(frozen=True, eq=False)
class _OuterWeight:
    """The current shocks' row weight."""

    realise: _Realiser

    def __call__(self, *, values: VarValues, period: Period) -> FloatND:
        return self.realise(values=values, period=period)[1]


@dataclass(frozen=True, eq=False)
class _SupportNode:
    """A lottery's node value: its support at the draw's index."""

    support: _Composed
    draw: VarName

    def __call__(self, *, values: VarValues, period: Period) -> ArgumentTree:
        index = values[self.draw]
        return jax.tree.map(
            lambda leaf: jnp.asarray(leaf)[index],
            self.support(values=values, period=period),
        )


@dataclass(frozen=True, eq=False)
class _StateNode:
    """A target state's draw: the node value itself (on a discrete grid the code)."""

    draw: VarName

    def __call__(self, *, values: VarValues, period: Period) -> ArgumentTree:
        del period
        return values[self.draw]


@dataclass(frozen=True, eq=False)
class _Parameter:
    """A runtime parameter, constant over every variable."""

    address: ParamAddress

    def __call__(self, *, values: VarValues, period: Period) -> ArgumentTree:
        del values, period
        return params.get(regime=self.address[0], key=self.address[1])


@dataclass(frozen=True, eq=False)
class _Coordinate:
    """The generalized coordinate of a law's value on the target grid, as GridSearch.

    Continuous grids use the grid's own `get_coordinate` (pylcm's coordinate
    functions); a discrete grid's coordinate is the position of the code.
    `runtime_points`: the address of the target grid's points when they come from the
    parameters (`IrregSpacedGrid(n_points=...)`); the coordinate then reads them when
    the program runs, as pylcm does, instead of baking them in.
    """

    law: _Composed
    grid: Grid
    nodes: HostArray
    runtime_points: ParamAddress | None

    def __call__(self, *, values: VarValues, period: Period) -> FloatND:
        x = jnp.asarray(self.law(values=values, period=period))
        if _is_discrete(self.nodes):
            hit = jnp.asarray(self.nodes) == x
            return jnp.argmax(hit).astype(jnp.result_type(float))
        clip = getattr(self.grid, "off_grid", "extrapolate") in (
            "clip_lookup",
            "clip_state",
        )
        if self.runtime_points is not None:
            points = jnp.asarray(
                params.get(regime=self.runtime_points[0], key=self.runtime_points[1])
            )
            if clip:
                x = _clip_grid_value(value=x, points=points)
            return grid_coordinates.get_irreg_coordinate(value=x, points=points)
        if not isinstance(self.grid, _Coordinates):
            msg = f"a {type(self.grid).__name__} has no coordinates"
            raise TypeError(msg)
        if clip:  # as GridSearch: clip the value to the grid before the coordinate
            x = _clip_grid_value(value=x, points=jnp.asarray(self.grid.to_jax()))
        return self.grid.get_coordinate(x)


@dataclass(frozen=True, kw_only=True)
class _Feed:
    """A lottery draw and the node value it feeds to the functions reading it."""

    draw: VarName
    value: _SupportNode | _StateNode
    scope: tuple[VarName, ...]
    """The variables the node value reads besides the draw."""


# ---------------------------------------------------------------------------- lowering


def lower(
    *,
    ctx: ModelContext,
    periods: tuple[int, ...],
    targets: tuple[RegimeName, ...],
    opaque: tuple[FunctionName, ...] = (),
    semiring: Semiring = MAX_PLUS,
    split_reads: bool = True,
) -> BellmanIR:
    """Return one regime and period group lowered to the (unrewritten) Bellman IR.

    `split_reads` (the rule of that name): off-grid continuation reads become one
    deterministic draw per interpolated axis, read one axis at a time; otherwise all
    interpolated axes of a target are read jointly, in one call, as GridSearch does.
    """
    reason = unsupported(ctx.user)
    if reason:
        msg = f"{ctx.regime}: {reason}"
        raise NotRepresentable(msg)
    with params.runtime(ctx.flat):
        return _Lowering(
            ctx=ctx,
            periods=periods,
            targets=targets,
            opaque=opaque,
            semiring=semiring,
            split_reads=split_reads,
        ).run()


class _Lowering:
    """The lowering of one regime and period group: functions, bodies, variables."""

    def __init__(
        self,
        *,
        ctx: ModelContext,
        periods: tuple[int, ...],
        targets: tuple[RegimeName, ...],
        opaque: tuple[FunctionName, ...],
        semiring: Semiring,
        split_reads: bool,
    ) -> None:
        self.ctx = ctx
        self.periods = periods
        self.targets = targets
        self.opaque = opaque
        self.semiring = semiring
        self.split_reads = split_reads
        plan = ctx.current_plan
        self.fed = frozenset(plan.physical_names) if plan is not None else frozenset()
        # lotteries of each target's block: their realized node is read by name
        # (`next_health`, a post-decision shock `next_xi`, a joint transition `match`)
        self.lotteries = {
            tg: [
                law
                for law in ctx.transitions.get(tg, {})
                if f"weight_{tg}__{law}" in ctx.functions
            ]
            for tg in targets
        }
        self.fed_inner = frozenset(x for xs in self.lotteries.values() for x in xs)
        self.funcs = regime_functions(
            ctx=ctx, targets=targets, fed=self.fed | self.fed_inner
        )
        self.variables = set(ctx.state_names) | set(ctx.action_names)
        self.feeds: dict[RegimeName, dict[VarName, _Feed]] = {tg: {} for tg in targets}
        self.vars: dict[VarName, Var] = {}
        self.bodies = self._trace_bodies()
        self.shock_scope = (
            {CURRENT_DRAW} | (set(plan.state_inputs) & self.variables)
            if plan is not None
            else set()
        )
        self.realise: _Realiser | None = None
        self.n_weights = 0
        self.full: tuple[VarName, ...] = ()

    def _dtype(self, name: ParameterName) -> DTypeLike:
        if name == "period":
            return jnp.int32
        g = self.ctx.grids.get(name)
        if g is not None and _is_discrete(g):
            return jnp.int32
        return jnp.result_type(float)

    def _trace_bodies(self) -> dict[FunctionName, Facts]:
        """Trace the functions in DAG order, so each input gets its producer's dtype."""
        ctx, funcs = self.ctx, self.funcs
        dag_inputs = (
            self.variables
            | set(funcs)
            | {n.split(":")[-1] for n in funcs}
            | set(self.fed)
            | set(self.fed_inner)
        )
        bodies: dict[FunctionName, Facts] = {}
        out_dtypes: dict[FunctionName, DTypeLike] = {}
        for tg, laws in self.lotteries.items():
            # a discrete target state's draw feeds its code
            for law in laws:
                g = ctx.targets[tg].grids.get(law.removeprefix("next_"))
                if law.startswith("next_") and g is not None and _is_discrete(g):
                    out_dtypes[law] = jnp.int32
        pending = dict(funcs)
        while pending:
            ready = [
                n
                for n, f in pending.items()
                if all(
                    a not in pending or a == n for a in inspect.signature(f).parameters
                )
            ] or list(pending)  # a cycle cannot happen in a valid DAG; trace the rest
            for name in ready:
                f = pending.pop(name)
                signature = inspect.signature(f).parameters
                bodies[name] = analyze(
                    name=name,
                    fn=f,
                    inputs=dag_inputs & set(signature),
                    dtypes={a: out_dtypes.get(a, self._dtype(a)) for a in signature},
                    opaque=name in self.opaque,
                )
                outs = bodies[name].closed.out_avals
                if outs:
                    out_dtypes[name] = outs[0].dtype
        return bodies

    def scope(
        self, *, name: FunctionName, block: RegimeName | None = None
    ) -> tuple[VarName, ...]:
        """Return the variables a function reads: from its body's facts, via the DAG."""
        return self._scope(name=name, block=block, declared=False)

    def declared(
        self, *, name: FunctionName, block: RegimeName | None = None
    ) -> tuple[VarName, ...]:
        """Return the variables a function declares, an upper bound of its scope.

        From the bound function's free arguments, so parameters are excluded.
        """
        return self._scope(name=name, block=block, declared=True)

    def _scope(
        self, *, name: FunctionName, block: RegimeName | None, declared: bool
    ) -> tuple[VarName, ...]:
        body = self.bodies[name]
        feeds = self.feeds.get(block, {}) if block is not None else {}
        out: set[VarName] = set()
        for d in body.signature if declared else body.scope:
            if d in self.fed:
                # a shock's value: its row and the states its law reads
                out |= self.shock_scope
            elif d in feeds:
                out |= {feeds[d].draw} | set(feeds[d].scope)
            elif d in self.fed_inner:
                continue  # read inside a block only
            elif d in self.bodies and d != name:
                out |= set(self._scope(name=d, block=block, declared=declared))
            else:
                out |= {d} & self.variables
        return tuple(out)

    def compose(
        self,
        *,
        target: FunctionName,
        extra: Mapping[FunctionName, Function] | None = None,
        block: RegimeName | None = None,
    ) -> _Composed:
        """Return a DAG function composed with what it depends on (see `_Composed`)."""
        return _Composed(lowering=self, target=target, extra=extra, block=block)

    def run(self) -> BellmanIR:  # noqa: C901 - one IR section per regime feature
        """Return the regime and period group's IR."""
        ctx = self.ctx
        self.vars.update(
            {
                s: Var(s, "state", ctx.grids[s], _is_discrete(ctx.grids[s]))
                for s in ctx.state_names
            }
        )
        self.vars.update(
            {
                a: Var(a, "action", ctx.grids[a], _is_discrete(ctx.grids[a]))
                for a in ctx.action_names
            }
        )
        full = ctx.state_names + ctx.action_names
        plan = ctx.current_plan
        if plan is not None:
            self.vars[CURRENT_DRAW] = Var(
                CURRENT_DRAW,
                "draw",
                np.arange(int(np.shape(plan.indices)[0])),
                discrete=True,
                law="current-period shocks " + ", ".join(sorted(plan.physical_names)),
            )
            full = (*full, CURRENT_DRAW)
            self.realise = _Realiser(plan=plan, ctx=ctx, vars=self.vars)
        self.full = full
        ir = BellmanIR(
            regime=ctx.regime,
            periods=self.periods,
            vars=self.vars,
            factors=[],
            states=ctx.state_names,
            actions=ctx.action_names,
            blocks={},
            semiring=self.semiring,
            bodies=self.bodies,
        )
        # utility: one term over the full product (the additive split is a rule). A
        # regime names its member's utility `utility` (member "self") or
        # `utility_<member>`
        util = one_member_utility_name(members=tuple(ctx.user.members))
        ir.hooks = LoweringHooks(
            compose=self.compose,
            scope=self.scope,
            declared=self.declared,
            funcs=self.funcs,
            variables=frozenset(self.variables),
            utility=util,
        )
        if ctx.user.taste_shocks is not None:
            # EV1 taste shocks on the discrete actions: max over the continuous
            # actions, then pylcm's smoothed max with the runtime scale over the
            # discrete ones
            lse = log_sum_exp_param(regime=ctx.regime, key="taste_shocks__scale")
            discrete = [a for a in ctx.action_names if _is_discrete(ctx.grids[a])]
            ir.action_semiring = dict.fromkeys(discrete, lse)
            ir.eliminate_first = tuple(a for a in ctx.action_names if a not in discrete)
        self._utility(ir=ir, name=util)
        constraints = [n for n in self.funcs if n.startswith("constraint:")]
        for i, name in enumerate(constraints):
            self._add(
                ir=ir,
                fid=f"c{i}",
                kind="mask",
                name=name,
                source=name.split(":")[1],
                fn=self.compose(target=name, extra={name: self.funcs[name]}),
            )
        if plan is not None and self.realise is not None:
            # the current shocks' weights: pylcm's factors, multiplied across groups
            ws = tuple(sorted(set(plan.state_inputs) & self.variables))
            ir.factors.append(
                Factor(
                    id="o0",
                    kind="outer_weight",
                    source="current-period shocks",
                    scope=ws,
                    out_var=CURRENT_DRAW,
                    fn=_OuterWeight(realise=self.realise),
                )
            )
            ir.exact_scopes["o0"] = ws
            ir.declared_scopes["o0"] = ws
            ir.outer = (CURRENT_DRAW,)
        agg, ce = (None, None) if ctx.terminal else aggregation(ctx)
        self._check_aggregation(agg=agg, ce=ce)
        if ctx.terminal or not self.targets:
            if not ctx.terminal:
                ir.notes.append(
                    "no target regime in the next period: V = max over the flow"
                )
            return ir
        if agg is not None:
            self._aggregator(ir=ir, agg=agg, ce=ce)
        else:
            self._discount(ir)
        for target in self.targets:
            self._target_block(ir=ir, target=target)
        for name, fa in self.bodies.items():
            if fa.unsupported:
                ir.notes.append(
                    f"{name}: no transfer rule for {sorted(fa.unsupported)}; "
                    "dependence only"
                )
        return ir

    def _utility(self, *, ir: BellmanIR, name: FunctionName) -> None:
        """Add the utility term: the one member's, or every member's over their axis."""
        members = tuple(self.ctx.user.members)
        if not carries_member_axis(members):
            self._add(ir=ir, fid="u0", kind="term", name=name)
            return
        self._members(ir=ir, members=members)
        self._member_utilities(ir=ir)

    def _members(self, *, ir: BellmanIR, members: tuple[str, ...]) -> None:
        """Give a regime with several members its member axis and Pareto weights."""
        ctx = self.ctx
        regime = ctx.regime
        if ctx.user.taste_shocks is not None:
            msg = f"{regime}: taste shocks in a regime with several members"
            raise NotRepresentable(msg)
        weights = build_pareto_weights(
            objective=ctx.user.pareto_objective,
            members=members,
            state_names=frozenset(ctx.state_names),
        )
        if weights.arg_names:
            msg = (
                f"{regime}: Pareto weights that read {list(weights.arg_names)} (only "
                "constant weights are lowered)"
            )
            raise NotRepresentable(msg)
        declared = weights.declared()
        if not all(float(declared[m]) >= 0 for m in members) or not (
            sum(float(declared[m]) for m in members) > 0
        ):
            msg = f"{regime}: Pareto weights {dict(declared)} are not a weighting"
            raise NotRepresentable(msg)
        computed = weights.compute()
        ir.members = members
        ir.pareto = tuple(float(computed[m]) for m in members)
        self.vars[MEMBER] = Var(
            MEMBER,
            "member",
            np.arange(len(members)),
            discrete=True,
            law="members " + ", ".join(members),
        )

    def _member_utilities(self, *, ir: BellmanIR) -> None:
        """Add the members' utilities as one term over the member axis."""
        names = tuple(member_name(base="utility", member=m) for m in ir.members)
        scope: set[VarName] = {MEMBER}
        declared: set[VarName] = {MEMBER}
        for name in names:
            scope |= set(self.scope(name=name))
            declared |= set(self.declared(name=name))
        ir.factors.append(
            Factor(
                id="u0",
                kind="term",
                source=" | ".join(names),
                scope=(*self.full, MEMBER),
                fn=_MemberUtilities(
                    utilities=tuple(self.compose(target=n) for n in names)
                ),
                facts=tuple(f for n in names for f in self.bodies[n].describe()),
                bodies=names,
            )
        )
        ir.exact_scopes["u0"] = ir.order(scope)
        ir.declared_scopes["u0"] = ir.order(declared)

    def _add(
        self,
        *,
        ir: BellmanIR,
        fid: str,
        kind: FactorKind,
        name: FunctionName,
        source: FactorSource | None = None,
        fn: FactorFunction | None = None,
        block: RegimeName | None = None,
        out_var: VarName | None = None,
        extend: EdgeExtension | None = None,
        facts: bool = True,
    ) -> None:
        """Add a factor over the full scope, built from one function's body."""
        ir.factors.append(
            Factor(
                id=fid,
                kind=kind,
                source=source if source is not None else name,
                scope=self.full,
                out_var=out_var,
                fn=fn if fn is not None else self.compose(target=name),
                block=block,
                facts=tuple(self.bodies[name].describe()) if facts else (),
                bodies=(name,),
                extend=extend,
            )
        )
        ir.exact_scopes[fid] = self.scope(name=name, block=block)
        ir.declared_scopes[fid] = self.declared(name=name, block=block)

    def _check_aggregation(
        self,
        *,
        agg: Callable[..., FloatND] | None,
        ce: CertaintyEquivalent | None,
    ) -> None:
        if agg is None:
            return
        regime = self.ctx.regime
        if carries_member_axis(self.ctx.user.members):
            msg = (
                f"{regime}: a nonlinear aggregator or certainty equivalent in a "
                "regime with several members"
            )
            raise NotRepresentable(msg)
        if self.ctx.current_plan is not None or self.ctx.user.taste_shocks is not None:
            msg = (
                f"{regime}: a nonlinear aggregator or certainty equivalent with "
                "current shocks or taste shocks is not lowered yet"
            )
            raise NotRepresentable(msg)
        if not self.targets:
            msg = f"{regime}: a nonlinear aggregator in a period without targets"
            raise NotRepresentable(msg)
        if ce is not None and self.split_reads:
            msg = (
                f"{regime}: a nonlinear certainty equivalent reads V' at every node "
                "jointly (split_reads refused)"
            )
            raise NotRepresentable(msg)

    def _aggregator(
        self,
        *,
        ir: BellmanIR,
        agg: Callable[..., FloatND],
        ce: CertaintyEquivalent | None,
    ) -> None:
        """Add W(utility, CE, args).

        Every argument besides utility and CE is a regime function (a factor over
        its scope) or a parameter, qualified under the aggregator's name as pylcm
        processes it (`koopmans_aggregator__<arg>`).
        """
        regime = self.ctx.regime
        args: dict[ParameterName, AggregatorArgument] = {}
        names = sorted(set(inspect.signature(agg).parameters) - {"utility", "CE"})
        for i, name in enumerate(names):
            if name in self.funcs:
                self._add(ir=ir, fid=f"k{i}", kind="agg_arg", name=name)
                args[name] = ("factor", f"k{i}")
                continue
            key = next(
                (
                    k
                    for k in (name, f"koopmans_aggregator__{name}")
                    if k in self.ctx.runtime_keys
                ),
                None,
            )
            if key is None:
                msg = (
                    f"{regime}: aggregator argument {name!r} is neither a function "
                    "nor a parameter"
                )
                raise NotRepresentable(msg)
            args[name] = ("param", (regime, key))
        ir.aggregator = Aggregator(fn=agg, args=args)
        if ce is not None:
            ir.lottery = Lottery(
                ce=ce,
                params={a: (regime, k) for a, k in ce.flat_param_names.items()},
            )
        ir.notes.append(
            f"W = {type(agg).__name__}(utility, CE"
            + "".join(f", {a}" for a in args)
            + ")"
            + (
                f", CE = {type(ce).__name__} of the joint lottery"
                if ce is not None
                else ", CE = sum_r P_r E_r[V']"
            )
        )

    def _discount(self, ir: BellmanIR) -> None:
        """Add the discount factor: a function, else the aggregator's parameter."""
        disc = "discount_factor"
        if disc in self.funcs:
            self._add(ir=ir, fid="b0", kind="discount", name=disc)
            return
        keys = [
            k
            for k in self.ctx.runtime_keys
            if k.endswith("__discount_factor")
            and k.split("__")[0] in ("koopmans_aggregator", "H")
        ]
        if len(keys) != 1:
            msg = (
                f"{self.ctx.regime}: only W = utility + discount_factor * E[V'] is "
                "supported (no discount_factor function or aggregator parameter found)"
            )
            raise NotRepresentable(msg)
        ir.factors.append(
            Factor(
                id="b0",
                kind="discount",
                source=keys[0],
                scope=self.full,
                fn=_Parameter((self.ctx.regime, keys[0])),
            )
        )
        ir.exact_scopes["b0"] = ()
        ir.declared_scopes["b0"] = ()

    def _lottery_draws(self, *, ir: BellmanIR, target: RegimeName) -> list[VarName]:
        """Add every lottery's draw toward a target; return the non-state draws."""
        tctx = self.ctx.targets[target]
        for law in self.lotteries[target]:
            ts = law.removeprefix("next_") if law.startswith("next_") else None
            is_state = ts in tctx.state_names
            wname = f"weight_{target}__{law}"
            n_nodes = int(self.bodies[wname].closed.out_avals[0].shape[-1])
            d = f"{ts if is_state else law}'@{target}"
            support = f"support_{law}@{target}"
            if support in self.funcs:
                avals = self.bodies[support].closed.out_avals
                if len(avals) != 1 or len(avals[0].shape) != 1:
                    msg = (
                        f"{self.ctx.regime}: lottery {law!r} toward {target} feeds a "
                        "structured node; not lowered yet"
                    )
                    raise NotRepresentable(msg)
                value = _SupportNode(
                    support=self.compose(
                        target=support, extra={support: self.funcs[support]}
                    ),
                    draw=d,
                )
                sscope = tuple(self.scope(name=support, block=target))
            elif is_state:
                # the draw's grid is the target grid, so the program feeds it the node
                # value itself (on a discrete grid the code, which is also the index)
                value, sscope = _StateNode(d), ()
            else:
                msg = (
                    f"{self.ctx.regime}: lottery {law!r} toward {target} has no "
                    "support function"
                )
                raise NotRepresentable(msg)
            self.feeds[target][law] = _Feed(draw=d, value=value, scope=sscope)
            grid = tctx.grids[ts] if ts is not None and is_state else None
            self.vars[d] = Var(
                d,
                "draw",
                grid if grid is not None else np.arange(n_nodes),
                _is_discrete(grid) if grid is not None else True,
                target=target,
                law=law,
            )
        draws = []
        for law in self.lotteries[target]:
            d = self.feeds[target][law].draw
            if d.split("'@")[0] in tctx.state_names:
                continue  # a target state's draw: built with the target's states
            wname = f"weight_{target}__{law}"
            self._add(
                ir=ir,
                fid=f"w{self._next_weight()}",
                kind="weight",
                name=wname,
                source=f"{wname} -> {d}",
                fn=self.compose(
                    target=wname, extra={wname: self.funcs[wname]}, block=target
                ),
                block=target,
                out_var=d,
            )
            draws.append(d)
        return draws

    def _next_weight(self) -> int:
        self.n_weights += 1
        return self.n_weights - 1

    def _target_block(  # noqa: PLR0915 - a target's reads, laws and weights
        self, *, ir: BellmanIR, target: RegimeName
    ) -> None:
        """Add a target's draws, its regime weight and its continuation read."""
        ctx = self.ctx
        tctx = ctx.targets[target]
        draws = self._lottery_draws(ir=ir, target=target)
        read_axes: list[VarName] = []
        subst_notes: list[str] = []
        coords: list[JointCoordinate] = []
        coords_declared: list[set[VarName]] = []
        for ts in tctx.state_names:
            tgrid = tctx.grids[ts]
            wname = f"weight_{target}__next_{ts}"
            name = f"next_{ts}@{target}"
            d = f"{ts}'@{target}"
            if wname in self.funcs:
                # a draw: pylcm's own weight function (processes and stochastic laws)
                self.vars[d] = Var(
                    d,
                    "draw",
                    tgrid,
                    _is_discrete(tgrid),
                    target=target,
                    law=wname.split("__", 1)[1],
                )
                weight = self.funcs[wname]
                rows = weight.edge_rows if isinstance(weight, _Bound) else None
                extend = None
                if rows is not None:
                    # pylcm extends the continuation beyond the process's outer
                    # nodes with the neighbour row and the distance (`EdgeRows`)
                    nb, dist = f"edge_neighbour__{wname}", f"edge_distance__{wname}"
                    extend = (
                        self.compose(
                            target=nb, extra={nb: rows.neighbour}, block=target
                        ),
                        self.compose(
                            target=dist, extra={dist: rows.distance}, block=target
                        ),
                        rows.in_solve,
                    )
                self._add(
                    ir=ir,
                    fid=f"w{self._next_weight()}",
                    kind="weight",
                    name=wname,
                    source=f"{wname} -> {d}",
                    fn=self.compose(target=wname, extra={wname: weight}, block=target),
                    block=target,
                    out_var=d,
                    extend=extend,
                )
                draws.append(d)
                read_axes.append(d)
                continue
            if name not in self.funcs:
                msg = f"{target}.{ts}: no law of motion in {ctx.regime}"
                raise NotRepresentable(msg)
            origin = self.bodies[name].origin
            if (
                origin is not None
                and origin in self.vars
                and np.array_equal(np.asarray(ctx.grids[origin]), np.asarray(tgrid))
            ):
                # identity law onto the same grid: a substitution, no read weights
                read_axes.append(origin)
                if origin != ts:
                    subst_notes.append(f"{ts}'={origin}")
                continue
            # off-grid law: read V' at the law's value with pylcm's own interpolation
            # (`map_coordinates`, linear with extrapolation on continuous grids, the
            # node itself on discrete ones)
            grid_obj = tctx.grid_objects[ts]
            kind = "node" if _is_discrete(tgrid) else "linear interpolation"
            coord = _Coordinate(
                self.compose(target=name, extra={name: self.funcs[name]}, block=target),
                grid_obj,
                np.asarray(tgrid),
                _runtime_points(ctx=ctx, target=target, state=ts, grid=grid_obj),
            )
            if self.split_reads:
                self.vars[d] = Var(
                    d,
                    "draw",
                    tgrid,
                    _is_discrete(tgrid),
                    target=target,
                    law=f"next_{ts} ({kind})",
                )
                fid = f"w{self._next_weight()}"
                ir.factors.append(
                    Factor(
                        id=fid,
                        kind="weight",
                        source=f"next_{ts} -> {d} ({kind})",
                        scope=self.full,
                        out_var=d,
                        fn=coord,
                        block=target,
                        interp=True,
                        bodies=(name,),
                        pinned=_is_discrete(tgrid),
                        facts=tuple(self.bodies[name].describe()),
                    )
                )
                ir.exact_scopes[fid] = self.scope(name=name, block=target)
                ir.declared_scopes[fid] = self.declared(name=name, block=target)
                draws.append(d)
                read_axes.append(d)
            else:
                coords.append(
                    (
                        len(read_axes),
                        coord,
                        ir.order(self.scope(name=name, block=target)),
                        _is_discrete(tgrid),
                        f"next_{ts}",
                    )
                )
                coords_declared.append(set(self.declared(name=name, block=target)))
                read_axes.append(f"{ts}'=@next_{ts}")
        ir.blocks[target] = tuple(draws)
        index = len(ir.blocks) - 1
        p = f"P[{target}]"
        self._add(
            ir=ir,
            fid=f"p{index}",
            kind="regime_weight",
            name=p,
            fn=self.compose(target=p, extra={p: self.funcs[p]}),
            block=target,
            facts=False,
        )
        # the regime weight's scope is the block's, not the draws'
        ir.exact_scopes[f"p{index}"] = self.scope(name=p)
        ir.declared_scopes[f"p{index}"] = self.declared(name=p)
        self._read(
            ir=ir,
            target=target,
            vid=f"v{index}",
            read_axes=tuple(read_axes),
            coords=tuple(coords),
            coords_declared=coords_declared,
            subst_notes=subst_notes,
        )

    def _read(
        self,
        *,
        ir: BellmanIR,
        target: RegimeName,
        vid: str,
        read_axes: tuple[VarName, ...],
        coords: tuple[JointCoordinate, ...],
        coords_declared: list[set[VarName]],
        subst_notes: list[str],
    ) -> None:
        """Add a target's continuation read."""
        tctx = self.ctx.targets[target]
        if ir.collective:
            # each member reads its own slot of the target's value: the targets of a
            # regime with several members have its members (pylcm checks it)
            if tctx.members != ir.members:
                msg = (
                    f"{ir.regime}: target {target} has the members {tctx.members}, "
                    f"not {ir.members}"
                )
                raise NotRepresentable(msg)
            read_axes = (*read_axes, MEMBER)
        plain = tuple(
            a
            for a in read_axes
            if not a.startswith(tuple(f"{s}'=@" for s in tctx.state_names))
        )
        notes = [
            *subst_notes,
            *(
                f"{a.split('=@')[0]} at {a.split('=@')[1]}"
                for a in read_axes
                if "=@" in a
            ),
        ]
        if coords:
            law_scope = set[VarName]().union(*(set(c[2]) for c in coords))
            rscope = ir.order(set(plain) | set(self.full))
            ir.exact_scopes[vid] = ir.order(set(plain) | law_scope)
            ir.declared_scopes[vid] = ir.order(set(plain).union(*coords_declared))
        else:
            rscope = read_axes
        ir.factors.append(
            Factor(
                id=vid,
                kind="read",
                source=f"V'[{target}]" + (f"  ({', '.join(notes)})" if notes else ""),
                scope=rscope,
                block=target,
                read_axes=read_axes,
                coords=coords,
                facts=("ordinary reader",)
                + (("joint interpolated read",) if coords else ()),
            )
        )


def _runtime_points(
    *, ctx: ModelContext, target: RegimeName, state: VarName, grid: Grid
) -> ParamAddress | None:
    """Return the address of a target grid's points supplied at run time, or None."""
    if not isinstance(grid, IrregSpacedGrid) or grid.points is not None:
        return None
    key = f"{state}__points"
    if key in ctx.flat.get(target, {}):
        return (target, key)
    msg = (
        f"{target}.{state}: grid points come from the parameters, but no {key!r} found"
    )
    raise NotRepresentable(msg)
