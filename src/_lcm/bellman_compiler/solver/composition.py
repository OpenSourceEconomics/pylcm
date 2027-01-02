"""Composition actions under `FactoredGridSearch`: pylcm's rules over factored tables.

A regime's composition action compares, at every source node, the members' value of
staying with the value of their outside options. pylcm evaluates each outside option
as the destination's own problem at the projected state (`composition_queries.py`,
`_CompositionReducer`); so does this module, in factored form:

- a destination's problem at a projection is the destination's ordinary problem,
  lowered by the front end on a *substituted* context: each destination state is a
  function (its projection) of the source's states, which become the sub-problem's
  variables, renamed `source__<state>`. The planner and the code generator run
  unchanged; the sub-problem's value lies on the source's grid.
- a rule that reads the stay problem before its choice (`PCOnActions` reads every
  member's value at every stay action; every rule reads each current-shock row) keeps
  those axes in its plan's output (`BellmanIR.keep`) and reduces them itself.
- `Consent` reads the formed couple's Participating answer (its own rule applied as a
  rule for staying, without leaving) and the counterparty's problem, both at their
  projections.
- `PCOnWeight` with a Pareto-weight state reads the stay problem at every node of that
  state: an axis of the regime's own table, and of a formed couple's problem, which
  keeps the state as a variable beside the source's. pylcm's own walk
  (`RenegotiationQueries.select`) picks the node from there.
- a shock group that an action observes and a destination draws is one draw for every
  problem behind that decision: a problem that draws the group keeps its rows, the
  rule is applied once per joint row, and the group's expectation comes last. A
  group the root draws too is read at the root's own row instead.

The value the solve publishes is the current-shock expectation of the rule's answer.
Simulation keeps pylcm's own composition queries, which read only those values.
"""

import dataclasses
import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self, cast

import jax
import jax.numpy as jnp
import numpy as np
from dags import get_free_arguments
from dags.tree import qname_from_tree_path

from _lcm.bellman_compiler.backend import codegen
from _lcm.bellman_compiler.frontend.binding import Bound, bind
from _lcm.bellman_compiler.frontend.context import (
    CURRENT_DRAW,
    Function,
    ModelContext,
    NotRepresentable,
)
from _lcm.bellman_compiler.frontend.functions import Realiser
from _lcm.bellman_compiler.ir.graph import (
    MEMBER,
    BellmanIR,
    Period,
    VarName,
)
from _lcm.bellman_compiler.ir.params import (
    FlatParamsView,
    ParamAddress,
    Parametrized,
    Params,
    addresses_of,
    call,
    joined,
)
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import evaluate, member_weights
from _lcm.bellman_compiler.solver.admission import (
    PlanOptions,
    compile_group,
)
from _lcm.composition_actions import composition_action_functions
from _lcm.current_iid import CurrentIIDPlan
from _lcm.params.edges import POINTS
from _lcm.regime_building.age_normalization import PeriodizedEconFunction
from _lcm.renegotiation import RenegotiationQueries
from _lcm.solution.contract import SolverBuildContext
from _lcm.time import TimeAxis, stage_position
from _lcm.typing import ArgumentTree, ParamsLeaf, QualifiedName, ReadOnlyHostArray
from _lcm.utils.containers import in_message_order, unique_in_order
from lcm.composition_actions import (
    CompositionAction,
    CompositionRule,
    Consent,
    Counterparty,
    Destination,
    MutualConsent,
    PCOnActions,
    PCOnWeight,
)
from lcm.grids import IrregSpacedGrid
from lcm.phased import Phased
from lcm.regime import Regime
from lcm.shocks import ShockGroupName, ShockName
from lcm.typing import (
    BoolND,
    FloatND,
    IntND,
    RegimeName,
    ScalarInt,
    StateName,
    UserFunction,
    ValueND,
)
lazy from _lcm.model_graph import _composition_action_is_statically_unavailable

# the prefix of the source's states inside a destination's sub-problem
SOURCE = "source__"


@dataclass(frozen=True, kw_only=True)
class SolveGrids:
    """The grids known only while a root regime's composition is answered: those the
    solve hands the root regime's program, and those the parameters hold.
    """

    regime: RegimeName
    grids: frozendict[VarName, ValueND]
    params: Params
    """Every regime's parameters, with the points of a destination's action grid."""


def unsupported_composition(  # noqa: C901, PLR0911, PLR0912 - one refusal per construct
    *,
    regime: RegimeName,
    user_regimes: frozendict[RegimeName, Regime],
    ages: TimeAxis,
) -> str | None:
    """Return why a regime's composition action is not lowered, or None."""
    declaration = user_regimes[regime].composition_action
    if declaration is None:
        return None
    rule = declaration.rule
    if isinstance(rule, MutualConsent):
        return "a composition action under MutualConsent (a divorce transfer)"
    if declaration.nodes is not None:
        return "a composition action with `nodes` (sampled outside options)"
    destinations = tuple(
        declaration.destinations[m] for m in user_regimes[regime].members
    )
    projections = [d.projection for d in destinations]
    if isinstance(rule, Consent):
        projections.append(rule.counterparty.projection)
    if any(isinstance(p, Phased) for p in projections):
        return "a composition action with a Phased projection"
    reached = [d.regime for d in destinations]
    if isinstance(rule, Consent):
        reached.append(rule.counterparty.regime)
        couple = user_regimes[destinations[0].regime]
        if couple.composition_action is not None:
            # the formed couple's rule for staying reads its own destinations
            inner = unsupported_composition(
                regime=destinations[0].regime,
                user_regimes=user_regimes,
                ages=ages,
            )
            if inner is not None:
                return f"its formation reads a couple with {inner}"
            if isinstance(couple.composition_action.rule, Consent):
                return "formation into a regime that itself forms by Consent"
            reached += [
                couple.composition_action.destinations[m].regime for m in couple.members
            ]
    reasons = set()
    for destination in reached:
        if stage_position(ages=ages, regime=destination) != stage_position(
            ages=ages, regime=regime
        ):
            # a destination of another stage is read at its occurrence, as its solved
            # value; the sub-problems here evaluate a same-step problem only
            reasons.add(
                f"a composition action into {destination}, a regime of another stage"
            )
            continue
        states = user_regimes[destination].states
        for name in in_message_order(frozenset(states)):
            mode = getattr(states[name], "off_grid", "extrapolate")
            if mode in ("clip_state", "raise"):
                reasons.add(
                    f"a composition action projecting onto {destination}.{name}, "
                    f"whose grid declares off_grid={mode!r}"
                )
    # Every reason is named, so the refusal does not depend on declaration order.
    return "; ".join(in_message_order(frozenset(reasons))) if reasons else None


def _landing_projection(
    *, declaration: Destination | Counterparty
) -> frozendict[StateName, UserFunction]:
    """Return the landing states' projection the declaration freezes.

    `unsupported_composition` refuses a `Phased` projection before compiling.
    """
    projection = declaration.projection
    if not isinstance(projection, frozendict):
        msg = f"{declaration.regime}: a projection that is not a frozen mapping"
        raise NotRepresentable(msg)
    return projection


# ------------------------------------------------------------------ substitution


@dataclass(frozen=True, eq=False)
class _Source:
    """A source state, read under its prefixed name."""

    name: VarName

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "__signature__",
            inspect.Signature(
                [inspect.Parameter(self.name, inspect.Parameter.KEYWORD_ONLY)]
            ),
        )

    def __call__(self, **kwargs: ValueND) -> ValueND:
        return kwargs[self.name]


@dataclass(frozen=True, eq=False)
class _Through:
    """A function of one regime's states, evaluated at states that are functions.

    `through` maps each state the function reads to a function of the source's
    (prefixed) states; every other argument (period, age) passes through.
    """

    fn: Function
    through: frozendict[StateName, Function]

    def __post_init__(self) -> None:
        names: list[str] = []
        for a in get_free_arguments(self.fn, return_immutables=True):
            if a in self.through:
                names.extend(
                    get_free_arguments(self.through[a], return_immutables=True)
                )
            else:
                names.append(a)
        object.__setattr__(
            self,
            "__signature__",
            inspect.Signature(
                [
                    inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY)
                    for a in unique_in_order(tuple(names))
                ]
            ),
        )

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        """What the inner functions read, in the order of the arguments, then `fn`."""
        return joined(
            *(
                addresses_of(self.through[a])
                for a in get_free_arguments(self.fn, return_immutables=True)
                if a in self.through
            ),
            addresses_of(self.fn),
        )

    def __call__(self, params: Params, /, **kwargs: ArgumentTree) -> ArgumentTree:
        values = {}
        for a in get_free_arguments(self.fn, return_immutables=True):
            if a in self.through:
                inner = self.through[a]
                values[a] = call(
                    fn=inner,
                    params=params,
                    arguments=frozendict(
                        {
                            b: kwargs[b]
                            for b in get_free_arguments(inner, return_immutables=True)
                        }
                    ),
                )
            else:
                values[a] = kwargs[a]
        return call(fn=self.fn, params=params, arguments=frozendict(values))


def _bound(*, fn: Function, path: str, ctx: ModelContext) -> Bound:
    """Bind a composition callable's parameters from its own regime's parameters.

    It may read the regime's states, the period and the age; anything else must be a
    parameter (`composition_action__<path>__<argument>`).
    """
    return bind(fn=fn, name=path, ctx=ctx, dag_names=frozenset())


def _substituted(
    *,
    ctx: ModelContext,
    projection: frozendict[StateName, Function],
    source_grids: frozendict[VarName, ReadOnlyHostArray],
    source_names: tuple[VarName, ...],
    kept: tuple[StateName, ...] = (),
) -> ModelContext:
    """Return a destination's context with its states functions of the source's.

    The states in `kept` stay variables of the problem, after the source's.
    """
    missing = set(ctx.state_names) - set(projection)
    if missing:
        msg = f"{ctx.regime}: the projection does not map {sorted(missing)}"
        raise NotRepresentable(msg)
    plan = ctx.current_plan
    if plan is not None and plan.state_inputs:
        msg = (
            f"{ctx.regime}: an outside option whose current shocks' laws read its "
            "states"
        )
        raise NotRepresentable(msg)
    return dataclasses.replace(
        ctx,
        user=dataclasses.replace(ctx.user, composition_action=None),
        functions=frozendict(
            {
                **ctx.functions,
                **{s: fn for s, fn in projection.items() if s not in kept},
            }
        ),
        state_names=(*source_names, *kept),
        grids=frozendict({**ctx.grids, **source_grids}),
    )


# --------------------------------------------------------------- observed shocks


@dataclass(frozen=True, eq=False, kw_only=True)
class ShockRows:
    """The rows of one shock group that a destination draws."""

    group: ShockGroupName
    realise: Realiser
    """The group's realisation, from a plan of this group alone."""

    @property
    def n_rows(self) -> int:
        return int(self.realise.plan.indices.shape[0])

    def weights(self, *, period: Period, params: Params) -> FloatND:
        """Return the weight of every row.

        `_substituted` refuses a law that reads the destination's states, so the
        weights are the same at every point.
        """
        return self.realise(values=frozendict(), period=period, params=params)[1]


def _shock_rows(ctx: ModelContext) -> tuple[ShockRows, ...]:
    """Return the shock groups a regime draws, in the order of its joint rows."""
    plan = ctx.current_plan
    if plan is None:
        return ()
    return tuple(
        ShockRows(
            group=binding[0],
            realise=Realiser(
                plan=CurrentIIDPlan(
                    bindings=(binding,),
                    indices=jnp.arange(binding[2].weights.size, dtype=jnp.int32)[
                        :, None
                    ],
                ),
                ctx=ctx,
                vars=frozendict(),
            ),
        )
        for binding in plan.bindings
    )


def _shocks_read(
    *, build: SolverBuildContext, period: int, include_rule: bool = True
) -> tuple[ShockName, ...]:
    """Return the shocks a regime draws that its problem or its rule reads.

    A decision on the composition sees them without naming them in `observes`, as in
    `GridSearch`: its destinations are then evaluated at the same draw. A shock that
    the regime draws and nothing reads stays hidden.
    """
    plan = build.current_iid_plans.get(period)
    if plan is None:
        return ()
    declared = composition_action_functions(
        declaration=build.user_regimes[build.regime_name].composition_action
        if include_rule
        else None,
        phase="solve",
    )
    functions = {
        name: function.resolve(period)
        if isinstance(function, PeriodizedEconFunction)
        else function
        for name, function in build.functions.items()
    }
    pending = [build.Q_and_F_functions[period], *(declared[path] for path in declared)]
    read: set[str] = set()
    while pending:
        arguments = inspect.signature(pending.pop()).parameters
        new = tuple(name for name in arguments if name not in read)
        read.update(new)
        pending += [functions[name] for name in new if name in functions]
    return in_message_order(plan.physical_names & read)


def _composition_is_inactive(*, build: SolverBuildContext, period: int) -> bool:
    """Return whether the regime's rule is proved unavailable at this time."""
    action = build.user_regimes[build.regime_name].composition_action
    return action is not None and _composition_action_is_statically_unavailable(
        predicate=action.available, period=period, ages=build.ages
    )


def _decision_information(
    *, build: SolverBuildContext, period: int
) -> tuple[ShockName, ...]:
    """Return the information a regime's solve decision actually requires."""
    action = build.user_regimes[build.regime_name].composition_action
    inactive = _composition_is_inactive(build=build, period=period)
    observed = () if action is None or inactive else action.observes
    return unique_in_order(
        observed + _shocks_read(build=build, period=period, include_rule=not inactive)
    )


@dataclass(frozen=True, eq=False, kw_only=True)
class ByRow[T: (FloatND, BoolND, tuple[FloatND, BoolND])]:
    """Tables whose leading axes are the rows of observed shock groups."""

    tables: T
    groups: tuple[ShockRows, ...]

    def at(self, row: frozendict[ShockGroupName, IntND]) -> T:
        """Return the tables at one row of every group."""
        index = tuple(row[g.group] for g in self.groups)
        return jax.tree.map(lambda x: x[index], self.tables)

    def on_draw(
        self, *, draw: frozendict[ShockGroupName, IntND], n_states: int
    ) -> Self:
        """Return the tables with the groups of `draw` read at its joint rows.

        `draw` gives the row of each group at every joint row of the source's own
        current shocks. That one axis follows the states, as in the source's problem.
        """
        shared = tuple(i for i, g in enumerate(self.groups) if g.group in draw)
        if not shared:
            return self
        rest = tuple(g for g in self.groups if g.group not in draw)
        index = tuple(draw[self.groups[i].group] for i in shared)

        def read(x: ValueND) -> ValueND:
            rows = jnp.moveaxis(x, shared, tuple(range(len(shared))))[index]
            return jnp.moveaxis(rows, 0, len(rest) + n_states)

        return dataclasses.replace(
            self, tables=jax.tree.map(read, self.tables), groups=rest
        )


# ------------------------------------------------------------------ sub-problems


@dataclass(frozen=True, eq=False, kw_only=True)
class _Sub:
    """A regime's ordinary problem as a factored program, on some grid."""

    regime: RegimeName
    program: codegen.Program
    targets: tuple[RegimeName, ...]
    v_rank: frozendict[RegimeName, int]
    inputs: frozendict[VarName, ReadOnlyHostArray]
    """The grids the program reads, by variable name."""
    supplied: frozenset[VarName]
    """The regime's actions whose grid points come from the parameters."""

    @property
    def ir(self) -> BellmanIR:
        return self.program.ir

    def current_inputs(
        self, *, solve_grids: SolveGrids | None
    ) -> frozendict[VarName, ValueND]:
        """The grids the program reads: the root's own as the solve hands them.

        The root regime's grids, and the source states every destination reads
        through a projection, come from `solve_grids`, and so do a destination's
        action points supplied through the parameters; the rest are fixed at build.
        Without `solve_grids` every grid is the one fixed at build.
        """
        out = {k: jnp.asarray(v) for k, v in self.inputs.items()}
        if solve_grids is None:
            return frozendict(out)
        root, grids = solve_grids.regime, solve_grids.grids
        for k in out:
            if self.regime == root and k in grids:
                out[k] = jnp.asarray(grids[k])
            elif k.startswith(SOURCE) and k.removeprefix(SOURCE) in grids:
                out[k] = jnp.asarray(grids[k.removeprefix(SOURCE)])
            elif k in self.supplied:
                points = solve_grids.params.get(
                    regime=self.regime, key=qname_from_tree_path((k, POINTS))
                )
                out[k] = jnp.asarray(cast("ValueND", points))
        return frozendict(out)

    def grids(self, *, solve_grids: SolveGrids | None) -> frozendict[VarName, ValueND]:
        return self.program._grids(self.current_inputs(solve_grids=solve_grids))  # noqa: SLF001

    def run(
        self,
        *,
        period: Period,
        v_next: frozendict[RegimeName, FloatND],
        flat_params: FlatParamsView,
        solve_grids: SolveGrids | None,
    ) -> tb.Table:
        return self.program.table(
            period=period,
            next_regime_to_V_arr=frozendict(
                {
                    t: codegen.without_members_axis(
                        v=v_next[t], rank=self.v_rank[t], target=t
                    )
                    for t in self.targets
                }
            ),
            flat_params=flat_params,
            grids=self.current_inputs(solve_grids=solve_grids),
        )

    def evaluate(
        self,
        *,
        fn: Parametrized,
        name: str,
        period: Period,
        solve_grids: SolveGrids | None,
        params: Params,
        scope: tuple[VarName, ...] | None = None,
    ) -> ValueND:
        """Return a function of the sub-problem's variables over `scope`.

        Without `scope`: over the problem's states, and its current draw if kept.
        The function may read the regime's DAG functions (a projected state among
        them), the current shocks, period, age, and its parameters from `params`.
        """
        hooks = self.ir.hooks
        if hooks is None:
            msg = "a lowered IR carries its lowering hooks"
            raise ValueError(msg)
        composed = hooks.compose(
            vars=self.ir.vars, target=name, extra=frozendict({name: fn})
        )
        return evaluate(
            fn=composed,
            scope=(*self.ir.states, *(a for a in self.ir.outer if a in self.ir.keep))
            if scope is None
            else scope,
            grids=self.grids(solve_grids=solve_grids),
            period=period,
            params=params,
        )


def compile_sub(
    *,
    ctx: ModelContext,
    periods: tuple[int, ...],
    targets: tuple[RegimeName, ...],
    keep: tuple[VarName, ...],
    budget: int,
) -> _Sub:
    """Lower, plan and admit one regime's ordinary problem, keeping `keep`."""
    group = compile_group(
        ctx=ctx,
        regime=ctx.regime,
        periods=periods,
        targets=targets,
        opts=PlanOptions(memory_budget=budget, keep=keep),
    )
    ir = group.plan.ir
    return _Sub(
        regime=ctx.regime,
        program=codegen.emit(group.plan),
        targets=targets,
        v_rank=frozendict(
            {
                t: len(spec.shape)
                for t, spec in codegen.v_specs(ctx=ctx, targets=targets).items()
            }
        ),
        inputs=frozendict({v: ctx.grids[v] for v in (*ir.states, *ir.actions)}),
        supplied=frozenset(
            action
            for action in ir.actions
            if isinstance(grid := ctx.user.actions.get(action), IrregSpacedGrid)
            and grid.pass_points_at_runtime
        ),
    )


# --------------------------------------------------------------------- answers


@dataclass(frozen=True, eq=False, kw_only=True)
class WeightWalk:
    """The Pareto weight's axis in a stay problem, and the node the members start at."""

    axis: int
    """The weight state's position among the problem's states."""

    queries: RenegotiationQueries
    """pylcm's walk from the node the members start at to the one they stay at."""

    start: Parametrized | None = None
    """A formed couple's first node, a function of the source's states; None where the
    weight is a state of the source and the members start at each of its nodes."""

    def first_node(self, projected: FloatND | IntND) -> IntND:
        """Return the projected first node, -1 where it is no node of the grid."""
        on_grid = jnp.isin(projected, jnp.arange(self.queries.n_nodes))
        return jnp.where(on_grid, projected, -1).astype(jnp.int32)

    def start_read[T: (FloatND, BoolND)](self, *, x: T, start: IntND, lead: int) -> T:
        """Return `x` at the first node. `lead` axes of `x` precede its states."""
        axis = lead + self.axis
        at = start.reshape((1,) * lead + start.shape + (1,) * (x.ndim - axis))
        return jnp.take_along_axis(x, at, axis=axis, mode="clip").squeeze(axis)

    def __call__(
        self,
        *,
        stay: tuple[FloatND, BoolND],
        outside: FloatND,
        undefined: BoolND,
        active: BoolND,
        start: IntND | None,
    ) -> tuple[FloatND, BoolND]:
        """Return the members' values at the node they stay at, and if they stay."""
        names, state = self.queries.operands, self.queries.state

        # keyword-only-exempt: library-callback=jax.numpy.vectorize
        def at(
            values: FloatND,
            feasible: BoolND,
            outside: FloatND,
            undefined: BoolND,
            active: BoolND,
            start: IntND,
        ) -> tuple[FloatND, BoolND]:
            index, kept = self.queries.select(
                arguments=frozendict(
                    {
                        **{
                            name: (values[i], None, feasible[i])
                            for i, name in enumerate(names)
                        },
                        state: start,
                    }
                ),
                outside=outside,
                undefined=undefined,
                active=active,
            )
            return values[index], kept

        walk = jnp.vectorize(at, signature="(n,m),(n),(m),(m),(),()->(m),()")
        values = jnp.moveaxis(stay[0], self.axis, -2)
        feasible = jnp.moveaxis(stay[1], self.axis, -1)
        if start is not None:
            return walk(values, feasible, outside, undefined, active, start)

        # one first node at a time: each walk reads the values at every node, so the
        # memory of all at once would grow with the square of their number
        def from_node(
            reads: tuple[FloatND, BoolND, BoolND, IntND],
        ) -> tuple[FloatND, BoolND]:
            return walk(values, feasible, *reads)

        value, kept = jax.lax.map(
            from_node,
            (
                jnp.moveaxis(outside, self.axis, 0),
                jnp.moveaxis(undefined, self.axis, 0),
                jnp.moveaxis(active, self.axis, 0),
                jnp.arange(len(names), dtype=jnp.int32),
            ),
        )
        return jnp.moveaxis(value, 0, self.axis), jnp.moveaxis(kept, 0, self.axis)


@dataclass(frozen=True, eq=False, kw_only=True)
class Answer:
    """A regime's problem at the source's nodes: Raw, Participating or Full.

    Evaluates to each member's value over the rows of the observed shock groups it
    depends on, the source's states and, for the root, the rows of its own current
    shocks; and to whether it is defined (a feasible action or a move).
    """

    sub: _Sub
    """The regime's ordinary problem: the stay problem of its rule."""

    members: tuple[str, ...]
    rule: CompositionRule | None = None
    """None for a Raw answer."""

    full: bool = True
    """Whether a member may leave (Full); Participating applies the rule to staying."""

    destinations: frozendict[str, tuple[Answer, int]] = frozendict()
    """Per member: its destination's Raw answer, and the member's slot there."""

    adjustments: frozendict[str, tuple[Bound, str]] = frozendict()
    """Per member: its utility adjustment, and the name it is evaluated under."""

    available: tuple[Bound, str] | None = None

    walk: WeightWalk | None = None
    """PCOnWeight with a state: how the Pareto weight moves before a member leaves."""

    formed: tuple[Answer, int, int] | None = None
    """Consent: the formed couple's Participating answer, own and other slot."""

    counterparty: tuple[Answer, int] | None = None
    """Consent: the counterparty's Raw answer and its slot."""

    own: tuple[ShockRows, ...] = ()
    """A destination that draws an observed group: every group it draws, in order."""

    hidden: frozenset[ShockGroupName] = frozenset()
    """The groups among `own` that the decision does not observe."""

    draw: frozendict[ShockGroupName, IntND] = frozendict()
    """The root's own current shocks: each group's row at every joint row."""

    def __call__(
        self,
        *,
        period: Period,
        v_next: frozendict[RegimeName, FloatND],
        flat_params: FlatParamsView,
        solve_grids: SolveGrids | None,
    ) -> ByRow[tuple[FloatND, BoolND]]:
        """Return the values over (*rows, *states, [draw], member) and their support."""
        table = self.sub.run(
            period=period,
            v_next=v_next,
            flat_params=flat_params,
            solve_grids=solve_grids,
        )
        ir = self.sub.ir
        params = Params(flat=flat_params)
        actions = tuple(a for a in ir.actions if a in ir.keep)
        kept = tuple(a for a in ir.outer if a in ir.keep)
        stay = self._stay(
            tables=_arranged(table=table, axes=(*ir.states, *kept, *actions)),
            period=period,
            params=params,
        )
        if self.rule is None:
            return stay

        # a formed couple's problem has the weight's axis beside the source's states
        beside = self.walk is not None and self.walk.start is not None
        n_states = len(ir.states) - beside
        start = (
            self.walk.first_node(
                self.sub.evaluate(
                    fn=self.walk.start,
                    name="_first_node",
                    period=period,
                    solve_grids=solve_grids,
                    params=params,
                    scope=ir.states[:n_states],
                )
            )
            if self.walk is not None and self.walk.start is not None
            else None
        )

        def aux(fn: tuple[Bound, str]) -> ByRow[FloatND | BoolND]:
            value = self._aux(
                fn=fn, period=period, solve_grids=solve_grids, params=params
            )
            if self.walk is None or start is None:
                return value
            return dataclasses.replace(
                value,
                tables=self.walk.start_read(
                    x=value.tables, start=start, lead=len(value.groups)
                ),
            )

        def answered(answer: Answer) -> ByRow[tuple[FloatND, BoolND]]:
            return answer(
                period=period,
                v_next=v_next,
                flat_params=flat_params,
                solve_grids=solve_grids,
            ).on_draw(draw=self.draw, n_states=n_states)

        available = None if self.available is None else aux(self.available)
        adjustments = {member: aux(fn) for member, fn in self.adjustments.items()}
        outside = {
            member: answered(answer)
            for member, (answer, _) in self.destinations.items()
        }
        consent = (
            None
            if self.formed is None or self.counterparty is None
            else (answered(self.formed[0]), answered(self.counterparty[0]))
        )
        # the root's own rows are an axis of its states' product, not a row of `groups`;
        # a formed couple's weight axis follows the source's states
        n_lead = n_states + (0 if self.own else len(kept))
        weights, weight_axes = member_weights(
            pareto=ir.pareto,
            grids=self.sub.grids(solve_grids=solve_grids),
            period=period,
            params=params,
        )

        def decided(
            row: frozendict[ShockGroupName, IntND],
        ) -> tuple[FloatND, BoolND]:
            values, feasible = stay.at(row)
            active = (
                jnp.ones(feasible.shape[:n_lead], dtype=bool)
                if available is None
                else available.at(row).astype(bool)
            )
            if isinstance(self.rule, Consent):
                if consent is None:
                    msg = "a consent rule needs the formed couple and the counterparty"
                    raise TypeError(msg)
                return self._consent(
                    stay=(values, feasible),
                    active=active,
                    couple=consent[0].at(row),
                    single=consent[1].at(row)[0],
                )
            return self._pareto(
                stay=(values, feasible),
                active=active,
                actions=actions,
                outside=frozendict({m: t.at(row) for m, t in outside.items()}),
                adjustments=frozendict({m: t.at(row) for m, t in adjustments.items()}),
                weights=(weights, tuple(ir.states.index(a) for a in weight_axes)),
                start=start,
            )

        return _by_row(
            fn=decided,
            groups=_union(
                stay.groups,
                () if available is None else available.groups,
                *(t.groups for t in adjustments.values()),
                *(t.groups for t in outside.values()),
                *(() if consent is None else (t.groups for t in consent)),
            ),
        )

    def _stay(
        self, *, tables: tuple[FloatND, BoolND], period: Period, params: Params
    ) -> ByRow[tuple[FloatND, BoolND]]:
        """Return the regime's own problem by the rows of the observed groups it draws.

        The groups it draws besides are integrated out: the decision on the composition
        does not see them.
        """
        if not self.own:
            return ByRow(tables=tables, groups=())
        values, defined = (self._rows_first(x) for x in tables)
        groups = list(self.own)
        for group in self.own:
            if group.group in self.hidden:
                axis = groups.index(group)
                by_row = jnp.moveaxis(defined, axis, 0)
                weights = group.weights(period=period, params=params).reshape(
                    (-1,) + (1,) * (by_row.ndim - 1)
                )
                values = expectation(
                    values=jnp.moveaxis(values, axis, 0),
                    defined=by_row,
                    weights=weights,
                    axis=0,
                )
                # a row of zero weight never occurs
                defined = jnp.all(by_row | (weights == 0), axis=0)
                groups.remove(group)
        return ByRow(tables=(values, defined), groups=tuple(groups))

    def _rows_first[T: (FloatND, BoolND)](self, x: T) -> T:
        """Move the joint rows of the regime's own draw to a leading axis per group."""
        rows = jnp.moveaxis(x, len(self.sub.ir.states), 0)
        return rows.reshape((*(g.n_rows for g in self.own), *rows.shape[1:]))

    def _pareto(
        self,
        *,
        stay: tuple[FloatND, BoolND],
        active: BoolND,
        actions: tuple[VarName, ...],
        outside: frozendict[str, tuple[FloatND, BoolND]],
        adjustments: frozendict[str, FloatND],
        weights: tuple[tuple[float | FloatND, ...], tuple[int, ...]],
        start: IntND | None,
    ) -> tuple[FloatND, BoolND]:
        """The members stay together only where each prefers it, else each leaves.

        `weights`: each member's Pareto weight, and the states it is a table over, by
        position. `start`: a formed couple's first node of the Pareto weight.
        """
        values, feasible = stay
        lead = tuple(f"lead{i}" for i in range(active.ndim))
        payoffs, supported, undefined = [], [], []
        for member in self.members:
            raw, defined = outside[member]
            slot = self.destinations[member][1]
            # one member's destination may share the source's draw and the other's not
            raw = jnp.broadcast_to(
                _broadcast_lead(x=raw[..., slot], n=len(lead)), active.shape
            )
            defined = jnp.broadcast_to(
                _broadcast_lead(x=defined, n=len(lead)), active.shape
            )
            if member in adjustments:
                raw = raw + jnp.where(active, adjustments[member], 0.0)
            payoffs.append(raw)
            supported.append(defined)
            undefined.append(~defined)
        payoff = jnp.stack(payoffs, axis=-1)
        undefined_ = jnp.stack(undefined, axis=-1)
        eligible = active & jnp.all(jnp.stack(supported, axis=-1), axis=-1)
        # a comparison with a NaN would read as a refusal to stay: the value is NaN
        # instead, which reaches pylcm's check of the values
        unknown = active & jnp.any(jnp.isnan(payoff), axis=-1)
        rule = cast("PCOnActions | PCOnWeight", self.rule)
        tie = rule.tie
        if isinstance(rule, PCOnActions):
            n = len(actions)
            expand = (slice(None),) * len(lead) + (None,) * n
            above = (
                values >= payoff[*expand] if tie == "stay" else values > payoff[*expand]
            )
            keep = ~active[*expand] | jnp.all(above | undefined_[*expand], axis=-1)
            table, _ = tb.collective_max(
                t=tb.Table(
                    values,
                    (*lead, *actions, MEMBER),
                    jnp.broadcast_to((feasible & keep)[..., None], values.shape),
                ),
                axes_out=(*lead, MEMBER),
                member=MEMBER,
                weights=weights[0],
                weight_axes=tuple(lead[i] for i in weights[1]),
            )
            inside = tb.masked(table)
            kept = table.feas[..., 0] if table.feas is not None else feasible
            move = (eligible & ~kept) if self.full else jnp.zeros_like(kept)
            value = jnp.where(move[..., None], payoff, inside)
            return (
                jnp.where(unknown[..., None], jnp.nan, value),
                kept | move | unknown,
            )
        # compared at the optimum: PCOnWeight
        if self.walk is not None:
            inside, kept = self.walk(
                stay=stay,
                outside=payoff,
                undefined=undefined_,
                active=active,
                start=start,
            )
        else:
            inside = values
            willing = (
                (inside >= payoff if tie == "stay" else inside > payoff) | undefined_
            ) & feasible[..., None]
            kept = jnp.where(active, jnp.all(willing, axis=-1), feasible)
        move = (eligible & ~kept) if self.full else jnp.zeros_like(kept)
        # nor does a member prefer anything without a defined value of staying
        undecided = jnp.any(jnp.isnan(values), axis=-1)
        if self.walk is not None:
            undecided = jnp.any(
                undecided, axis=self.walk.axis, keepdims=self.walk.start is None
            )
        if start is not None:
            undecided = undecided | (_broadcast_lead(x=start, n=undecided.ndim) < 0)
        undecided = jnp.broadcast_to(undecided, kept.shape) | unknown
        value = jnp.where(
            move[..., None], payoff, jnp.where(kept[..., None], inside, -jnp.inf)
        )
        return (
            jnp.where(undecided[..., None], jnp.nan, value),
            kept | move | undecided,
        )

    def _aux(
        self,
        *,
        fn: tuple[Bound, str],
        period: Period,
        solve_grids: SolveGrids | None,
        params: Params,
    ) -> ByRow[FloatND | BoolND]:
        """Return a function of the declaration over the observed rows and the nodes."""
        value = self.sub.evaluate(
            fn=fn[0],
            name=fn[1],
            period=period,
            solve_grids=solve_grids,
            params=params,
        )
        if not self.own:
            return ByRow(tables=value, groups=())
        # the function reads no hidden group: pylcm makes the formation observe what
        # the couple's rule reads, so any of the group's rows serves
        first = tuple(0 if g.group in self.hidden else slice(None) for g in self.own)
        return ByRow(
            tables=self._rows_first(value)[first],
            groups=tuple(g for g in self.own if g.group not in self.hidden),
        )

    def _consent(
        self,
        *,
        stay: tuple[FloatND, BoolND],
        active: BoolND,
        couple: tuple[FloatND, BoolND],
        single: FloatND,
    ) -> tuple[FloatND, BoolND]:
        """Formation by consent: both prefer the couple, strictly; else stay."""
        if self.formed is None or self.counterparty is None:
            msg = "a consent rule needs the formed couple and the counterparty"
            raise TypeError(msg)
        _, own, other = self.formed
        slot = self.counterparty[1]
        joint, couple_defined = couple
        n = active.ndim
        couple_own = _broadcast_lead(x=joint[..., own], n=n)
        couple_other = _broadcast_lead(x=joint[..., other], n=n)
        couple_defined = _broadcast_lead(x=couple_defined, n=n)
        other_single = _broadcast_lead(x=single[..., slot], n=n)
        values, feasible = stay
        own_value = values[..., 0]
        eligible = (
            active
            & couple_defined
            & (couple_own > own_value)
            & (couple_other > other_single)
        )
        # a comparison with a NaN would read as a refusal to form the couple
        undecided = active & (
            jnp.isnan(couple_own) | jnp.isnan(couple_other) | jnp.isnan(other_single)
        )
        value = jnp.where(eligible[..., None], couple_own[..., None], values)
        return (
            jnp.where(undecided[..., None], jnp.nan, value),
            feasible | eligible | undecided,
        )


def _union(*groups: tuple[ShockRows, ...]) -> tuple[ShockRows, ...]:
    """Return every group once, in the order of its first mention."""
    mentioned = tuple(g for each in groups for g in each)
    names = unique_in_order(tuple(g.group for g in mentioned))
    return tuple(next(g for g in mentioned if g.group == name) for name in names)


def _by_row(
    *,
    fn: Callable[[frozendict[ShockGroupName, IntND]], tuple[FloatND, BoolND]],
    groups: tuple[ShockRows, ...],
) -> ByRow[tuple[FloatND, BoolND]]:
    """Return `fn` at every joint row of `groups`, one row at a time.

    A rule on actions compares the members' values at every stay action, so the rows
    are looped over: the comparison's memory does not grow with their number.
    """
    if not groups:
        return ByRow(tables=fn(frozendict()), groups=())
    sizes = tuple(g.n_rows for g in groups)

    def at(flat: ScalarInt) -> tuple[FloatND, BoolND]:
        index = jnp.unravel_index(flat, sizes)
        return fn(frozendict({g.group: i for g, i in zip(groups, index, strict=True)}))

    tables = jax.lax.map(at, jnp.arange(math.prod(sizes), dtype=jnp.int32))
    return ByRow(
        tables=jax.tree.map(lambda x: x.reshape((*sizes, *x.shape[1:])), tables),
        groups=groups,
    )


def _broadcast_lead[T: (FloatND, BoolND, IntND)](*, x: T, n: int) -> T:
    """Return a table over the source's states with axes appended up to `n`."""
    return x.reshape(x.shape + (1,) * (n - x.ndim)) if x.ndim < n else x


def _arranged(*, table: tb.Table, axes: tuple[VarName, ...]) -> tuple[FloatND, BoolND]:
    """Return (values over (*axes, member), defined over axes) from a plan's output.

    A regime of one member gains a member axis of size one. Values are -inf where
    no action is feasible.
    """
    names = (*axes, MEMBER)
    have = table.axes if MEMBER in table.axes else (*table.axes, MEMBER)
    value = tb.masked(table)
    feas = (
        jnp.ones(value.shape, dtype=bool)
        if table.feas is None
        else jnp.broadcast_to(table.feas, value.shape)
    )
    if MEMBER not in table.axes:
        value, feas = value[..., None], feas[..., None]
    perm = [have.index(a) for a in names]
    return jnp.transpose(value, perm), jnp.transpose(feas, perm)[..., 0]


def expectation(
    *, values: FloatND, defined: BoolND, weights: FloatND, axis: int
) -> FloatND:
    """Return the current-shock expectation of an answer, as the outer sum takes it.

    `weights` broadcasts to `defined`; `axis` holds the rows.
    """
    v = jnp.where(defined[..., None], values, -jnp.inf)
    w = weights[..., None]
    terms = jnp.where(w == 0, 0.0, w * v)
    return jnp.sum(terms, axis=axis)


def observed_expectation(
    *, answer: ByRow[tuple[FloatND, BoolND]], period: Period, params: Params
) -> tuple[FloatND, BoolND]:
    """Integrate an answer over the observed groups' rows, after the decision."""
    values, defined = answer.tables
    for group in answer.groups:
        weights = group.weights(period=period, params=params)
        values = expectation(
            values=values,
            defined=defined,
            weights=weights.reshape((-1,) + (1,) * (defined.ndim - 1)),
            axis=0,
        )
        # an undefined row of positive weight has made the value -inf
        defined = jnp.ones(defined.shape[1:], dtype=bool)
    return values, defined


# ---------------------------------------------------------------------- builder


@dataclass(frozen=True, kw_only=True)
class Built:
    """A root's composition answer, its stay group's plan, and the values it reads."""

    answer: Answer
    root: _Sub
    targets: tuple[RegimeName, ...]
    destinations: tuple[ModelContext, ...]
    """The context of every destination's problem, whose shock laws it relies on."""


def build(  # noqa: C901, PLR0915 - one sub-problem per role of the rule
    *,
    root_ctx: ModelContext,
    contexts: frozendict[RegimeName, SolverBuildContext],
    fixed: frozendict[RegimeName, frozendict[QualifiedName, ParamsLeaf]],
    periods: tuple[int, ...],
    targets: tuple[RegimeName, ...],
    budget: int,
) -> Built:
    """Return the composition answer of `root_ctx`'s regime for one period group.

    `contexts`: every regime's pylcm `SolverBuildContext`. `fixed`: every regime's
    fixed parameters and its edges', which its problem reads as constants.
    """
    from _lcm.bellman_compiler.solver.model_context import (  # noqa: PLC0415
        solver_model_context,
        target_grid_values,
        targets_of_period,
    )

    period = periods[0]
    reads = set(targets)
    destination_contexts: list[ModelContext] = []

    def context(regime: RegimeName) -> ModelContext:
        build_ = contexts[regime]
        return solver_model_context(
            build=build_,
            flat=root_ctx.flat,
            fixed=fixed.get(regime, frozendict()),
            target_grids=target_grid_values(build=build_, period=period),
            period=period,
        )

    def targets_of(regime: RegimeName) -> tuple[RegimeName, ...]:
        out = targets_of_period(build=contexts[regime], period=period)
        for p in periods[1:]:
            if targets_of_period(build=contexts[regime], period=p) != out:
                msg = f"{regime}: its targets differ across the period group"
                raise NotRepresentable(msg)
        reads.update(out)
        return out

    source_grids = frozendict(
        {SOURCE + s: root_ctx.grids[s] for s in root_ctx.state_names}
    )
    through_root: frozendict[StateName, Function] = frozendict(
        {s: _Source(SOURCE + s) for s in root_ctx.state_names}
    )

    def projected(
        *,
        regime: RegimeName,
        projection: frozendict[StateName, Function],
        owner_ctx: ModelContext,
        prefix: str,
        through: frozendict[StateName, Function],
        kept: tuple[StateName, ...] = (),
    ) -> tuple[ModelContext, frozendict[StateName, Function]]:
        functions: frozendict[StateName, Function] = frozendict(
            {
                state: _Through(
                    fn=_bound(
                        fn=fn, path=f"{prefix}__projection__{state}", ctx=owner_ctx
                    ),
                    through=through,
                )
                for state, fn in projection.items()
            }
        )
        ctx = _substituted(
            ctx=context(regime),
            projection=functions,
            source_grids=source_grids,
            source_names=tuple(SOURCE + s for s in root_ctx.state_names),
            kept=kept,
        )
        destination_contexts.append(ctx)
        return ctx, functions

    def seen_by(regime: RegimeName) -> tuple[ShockName, ...]:
        """Return the shocks a regime's decision on the composition sees."""
        return _decision_information(build=contexts[regime], period=period)

    def raw(
        *,
        regime: RegimeName,
        projection: frozendict[StateName, Function],
        owner_ctx: ModelContext,
        prefix: str,
        through: frozendict[StateName, Function],
        observes: tuple[ShockName, ...],
    ) -> Answer:
        ctx, _ = projected(
            regime=regime,
            projection=projection,
            owner_ctx=owner_ctx,
            prefix=prefix,
            through=through,
        )
        own, hidden = drawn(ctx=ctx, observes=observes)
        sub = compile_sub(
            ctx=ctx,
            periods=periods,
            targets=targets_of(regime),
            keep=(CURRENT_DRAW,) if own else (),
            budget=budget,
        )
        return Answer(
            sub=sub,
            members=sub.ir.members,
            own=own,
            hidden=hidden,
        )

    def drawn(
        *, ctx: ModelContext, observes: tuple[ShockName, ...]
    ) -> tuple[tuple[ShockRows, ...], frozenset[ShockGroupName]]:
        """Return a destination's groups, if one is observed, and those that are not."""
        groups = _shock_rows(ctx)
        for g in groups:
            names = g.realise.plan.physical_names
            seen = names & set(observes)
            if seen and seen != names:
                # the rows are the group's joint rows: reading one shows every shock
                msg = (
                    f"a composition action into {ctx.regime} that sees only "
                    f"{sorted(seen)} of the shock group {g.group!r}"
                )
                raise NotRepresentable(msg)
        hidden = frozenset(
            g.group
            for g in groups
            if g.realise.plan.physical_names.isdisjoint(observes)
        )
        return ((), frozenset()) if len(hidden) == len(groups) else (groups, hidden)

    def aux(
        *, fn: Function | None, path: str, ctx: ModelContext
    ) -> tuple[Bound, str] | None:
        if fn is None:
            return None
        plan = ctx.current_plan
        dag = frozenset(ctx.functions) | (
            frozenset(plan.physical_names) if plan is not None else frozenset()
        )
        return bind(fn=fn, name=path, ctx=ctx, dag_names=dag), path

    def with_rule(
        *,
        ctx: ModelContext,
        sub_ctx: ModelContext,
        through: frozendict[StateName, Function],
        full: bool,
        keep_draw: bool,
        own: tuple[ShockRows, ...] = (),
        hidden: frozenset[ShockGroupName] = frozenset(),
        draw: frozendict[ShockGroupName, IntND] = frozendict(),
    ) -> Answer:
        """A regime's problem with its divorce rule, on the source's grid."""
        declaration = cast("CompositionAction", ctx.user.composition_action)
        rule = declaration.rule
        keep = tuple(sub_ctx.action_names) if isinstance(rule, PCOnActions) else ()
        if keep_draw:
            keep = (*keep, CURRENT_DRAW)
        sub = compile_sub(
            ctx=sub_ctx,
            periods=periods,
            targets=targets_of(ctx.regime),
            keep=keep,
            budget=budget,
        )
        seen = seen_by(ctx.regime)
        destinations = {}
        adjustments = {}
        for member in ctx.user.members:
            d = declaration.destinations[member]
            prefix = f"composition_action__destinations__{member}"
            answer = raw(
                regime=d.regime,
                projection=_landing_projection(declaration=d),
                owner_ctx=ctx,
                prefix=prefix,
                through=through,
                observes=seen,
            )
            slot = 0 if d.role is None else answer.members.index(d.role)
            destinations[member] = (answer, slot)
            adjustment = aux(
                fn=d.utility_adjustment,
                path=f"{prefix}__utility_adjustment",
                ctx=ctx,
            )
            if adjustment is not None:
                adjustments[member] = adjustment
        return Answer(
            sub=sub,
            members=sub.ir.members,
            rule=rule,
            walk=_weight_walk(
                rule=rule,
                states=sub.ir.states,
                grids=sub_ctx.grids,
                members=sub.ir.members,
                start=None if full else through,
            ),
            full=full,
            destinations=frozendict(destinations),
            adjustments=frozendict(adjustments),
            available=aux(
                fn=declaration.available,
                path="composition_action__available",
                ctx=ctx,
            ),
            own=own,
            hidden=hidden,
            draw=draw,
        )

    declaration = cast("CompositionAction", root_ctx.user.composition_action)
    plan = root_ctx.current_plan
    root_draw: frozendict[ShockGroupName, IntND] = (
        frozendict()
        if plan is None
        else frozendict(
            {
                group: plan.indices[:, column]
                for column, (group, _, _) in enumerate(plan.bindings)
            }
        )
    )
    draws = plan is not None
    rule = declaration.rule
    if not isinstance(rule, Consent):
        answer = with_rule(
            ctx=root_ctx,
            sub_ctx=root_ctx,
            through=through_root,
            full=True,
            keep_draw=draws,
            draw=root_draw,
        )
    else:
        d = declaration.destinations.get("self")
        if len(declaration.destinations) != 1 or d is None or d.role is None:
            msg = f"{root_ctx.regime}: a formation by a regime of several members"
            raise NotRepresentable(msg)
        couple_ctx = context(d.regime)
        seen = seen_by(root_ctx.regime)
        hidden_information = (
            set()
            if _composition_is_inactive(build=contexts[root_ctx.regime], period=period)
            else set(seen_by(d.regime)) - set(seen)
        )
        if hidden_information:
            msg = (
                f"The formation by consent of {root_ctx.regime} cannot form a "
                "target policy requiring unobserved decision information "
                f"{sorted(hidden_information)!r}"
            )
            raise NotRepresentable(msg)
        if couple_ctx.user.composition_action is None:
            formed = raw(
                regime=d.regime,
                projection=_landing_projection(declaration=d),
                owner_ctx=root_ctx,
                prefix="composition_action__destinations__self",
                through=through_root,
                observes=seen,
            )
        else:
            sub_ctx, couple_states = projected(
                regime=d.regime,
                projection=_landing_projection(declaration=d),
                owner_ctx=root_ctx,
                prefix="composition_action__destinations__self",
                through=through_root,
                kept=_weight_states(couple_ctx.user.composition_action.rule),
            )
            own, hidden = drawn(ctx=sub_ctx, observes=seen)
            formed = with_rule(
                ctx=couple_ctx,
                sub_ctx=sub_ctx,
                through=couple_states,
                full=False,
                keep_draw=bool(own),
                own=own,
                hidden=hidden,
            )
        counterparty = rule.counterparty
        other = raw(
            regime=counterparty.regime,
            projection=_landing_projection(declaration=counterparty),
            owner_ctx=root_ctx,
            prefix="composition_action__counterparty",
            through=through_root,
            observes=seen,
        )
        # pylcm refuses a counterparty of several members (`Consent` needs singletons)
        keep = (CURRENT_DRAW,) if draws else ()
        stay = compile_sub(
            ctx=root_ctx, periods=periods, targets=targets, keep=keep, budget=budget
        )
        answer = Answer(
            sub=stay,
            members=stay.ir.members,
            rule=rule,
            formed=(
                formed,
                formed.members.index(d.role),
                formed.members.index(counterparty.role),
            ),
            counterparty=(other, 0),
            draw=root_draw,
            available=aux(
                fn=declaration.available,
                path="composition_action__available",
                ctx=root_ctx,
            ),
        )
    return Built(
        answer=answer,
        root=answer.sub,
        targets=tuple(
            name
            for name in contexts[root_ctx.regime].regime_names_by_id
            if name in reads
        ),
        destinations=tuple(destination_contexts),
    )


def _weight_states(rule: CompositionRule) -> tuple[StateName, ...]:
    """Return the state that holds the Pareto weight a rule moves, if any."""
    return (
        (rule.state,) if isinstance(rule, PCOnWeight) and rule.state is not None else ()
    )


def _weight_walk(
    *,
    rule: CompositionRule,
    states: tuple[VarName, ...],
    grids: frozendict[VarName, ReadOnlyHostArray],
    members: tuple[str, ...],
    start: frozendict[StateName, Function] | None,
) -> WeightWalk | None:
    """Return the walk of a rule's Pareto weight; None for a rule that moves none.

    `start`: a formed couple's states as functions of the source's.
    """
    if not isinstance(rule, PCOnWeight) or rule.state is None:
        return None
    if rule.increasing_favours is None:
        msg = "a Pareto-weight state needs the member its increasing nodes favour"
        raise ValueError(msg)
    n = int(np.shape(grids[rule.state])[0])
    return WeightWalk(
        axis=states.index(rule.state),
        queries=RenegotiationQueries(
            state=rule.state,
            n_nodes=n,
            favoured=members.index(rule.increasing_favours),
            operands=tuple(f"_stay_at_node_{i}" for i in range(n)),
            tie=rule.tie,
        ),
        start=None if start is None else cast("Parametrized", start[rule.state]),
    )


def root_weights(
    *, root: _Sub, period: Period, solve_grids: SolveGrids | None, params: Params
) -> FloatND:
    """Return the root's current-shock row weights over (*states, draw)."""
    ir = root.ir
    (factor,) = (f for f in ir.factors if f.kind == "outer_weight")
    if factor.fn is None:
        msg = f"factor {factor.id} has no function"
        raise ValueError(msg)
    grids = root.grids(solve_grids=solve_grids)
    # the factor returns every row's weight at once: the draw axis trails its scope
    w = evaluate(
        fn=factor.fn, scope=factor.scope, grids=grids, period=period, params=params
    )
    target = (*ir.states, CURRENT_DRAW)
    return jnp.broadcast_to(
        tb.expand(x=w, axes=(*factor.scope, CURRENT_DRAW), target=target),
        tuple(np.shape(grids[a])[0] for a in target),
    )


__all__ = [
    "CURRENT_DRAW",
    "SOURCE",
    "Answer",
    "compile_sub",
    "expectation",
    "observed_expectation",
    "unsupported_composition",
]
