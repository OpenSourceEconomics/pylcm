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

The value the solve publishes is the current-shock expectation of the rule's answer.
Simulation keeps pylcm's own composition queries, which read only those values.
"""

import dataclasses
import inspect
from dataclasses import dataclass
from typing import cast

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
from _lcm.bellman_compiler.ir.graph import (
    MEMBER,
    BellmanIR,
    Period,
    VarName,
)
from _lcm.bellman_compiler.ir.params import (
    FlatParamsView,
    ParamAddress,
    Params,
    addresses_of,
    call,
    joined,
)
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import evaluate
from _lcm.bellman_compiler.solver.admission import (
    PlanOptions,
    compile_group,
)
from _lcm.params.edges import POINTS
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
from lcm.typing import (
    BoolND,
    FloatND,
    RegimeName,
    StateName,
    UserFunction,
    ValueND,
)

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
    if isinstance(rule, PCOnWeight) and rule.state is not None:
        return "a composition action under PCOnWeight with a Pareto-weight state"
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


def reached_regimes(
    *, regime: RegimeName, user_regimes: frozendict[RegimeName, Regime]
) -> tuple[RegimeName, ...]:
    """Return every regime whose problem the composition kernel of `regime` solves."""
    declaration = cast("CompositionAction", user_regimes[regime].composition_action)
    out = [declaration.destinations[m].regime for m in user_regimes[regime].members]
    if isinstance(declaration.rule, Consent):
        out.append(declaration.rule.counterparty.regime)
        inner = user_regimes[out[0]].composition_action
        if inner is not None:
            out += [inner.destinations[m].regime for m in user_regimes[out[0]].members]
    return unique_in_order(tuple(out))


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
) -> ModelContext:
    """Return a destination's context with its states functions of the source's."""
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
        functions=frozendict({**ctx.functions, **projection}),
        state_names=source_names,
        grids=frozendict({**ctx.grids, **source_grids}),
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
        fn: Bound,
        name: str,
        period: Period,
        solve_grids: SolveGrids | None,
        params: Params,
    ) -> tuple[FloatND | BoolND, tuple[VarName, ...]]:
        """Return a function of the sub-problem's variables over its states (+ draw).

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
        scope = (*self.ir.states, *self.ir.outer)
        return evaluate(
            fn=composed,
            scope=scope,
            grids=self.grids(solve_grids=solve_grids),
            period=period,
            params=params,
        ), scope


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
class Answer:
    """A regime's problem at the source's nodes: Raw, Participating or Full.

    Evaluates to each member's value over the source's states (then the current-shock
    rows, for the root), and whether it is defined (a feasible action or a move).
    """

    sub: _Sub
    """The regime's ordinary problem: the stay problem of its rule."""

    members: tuple[str, ...]
    pareto: tuple[float, ...]
    rule: CompositionRule | None = None
    """None for a Raw answer."""

    full: bool = True
    """Whether a member may leave (Full); Participating applies the rule to staying."""

    destinations: frozendict[str, tuple[Answer, int]] = frozendict()
    """Per member: its destination's Raw answer, and the member's slot there."""

    adjustments: frozendict[str, tuple[Bound, str]] = frozendict()
    """Per member: its utility adjustment, and the name it is evaluated under."""

    available: tuple[Bound, str] | None = None

    formed: tuple[Answer, int, int] | None = None
    """Consent: the formed couple's Participating answer, own and other slot."""

    counterparty: tuple[Answer, int] | None = None
    """Consent: the counterparty's Raw answer and its slot."""

    def __call__(
        self,
        *,
        period: Period,
        v_next: frozendict[RegimeName, FloatND],
        flat_params: FlatParamsView,
        solve_grids: SolveGrids | None,
    ) -> tuple[FloatND, BoolND]:
        """Return (values over (*states, [draw], member), defined over the rest)."""
        stay = self.sub.run(
            period=period,
            v_next=v_next,
            flat_params=flat_params,
            solve_grids=solve_grids,
        )
        ir = self.sub.ir
        actions = tuple(a for a in ir.actions if a in ir.keep)
        lead = (*ir.states, *(a for a in ir.outer if a in ir.keep))
        values, feasible = _arranged(table=stay, axes=(*lead, *actions))
        if self.rule is None:
            return values, feasible
        evaluate = {
            "period": period,
            "v_next": v_next,
            "flat_params": flat_params,
            "solve_grids": solve_grids,
        }
        params = Params(flat=flat_params)
        active = (
            jnp.ones(feasible.shape[: len(lead)], dtype=bool)
            if self.available is None
            else self._aux(
                fn=self.available,
                lead=lead,
                period=period,
                solve_grids=solve_grids,
                params=params,
            ).astype(bool)
        )
        adjustments = {
            k: self._aux(
                fn=fn, lead=lead, period=period, solve_grids=solve_grids, params=params
            )
            for k, fn in self.adjustments.items()
        }
        if isinstance(self.rule, Consent):
            return self._consent(
                stay=(values, feasible), active=active, lead=lead, **evaluate
            )
        payoffs, supported, undefined = [], [], []
        for member in self.members:
            answer, slot = self.destinations[member]
            raw, defined = answer(**evaluate)
            raw = _broadcast_lead(x=raw[..., slot], n=len(lead))
            defined = _broadcast_lead(x=defined, n=len(lead))
            if member in adjustments:
                raw = raw + jnp.where(active, adjustments[member], 0.0)
            payoffs.append(raw)
            supported.append(defined)
            undefined.append(~defined)
        payoff = jnp.stack(payoffs, axis=-1)
        undefined_ = jnp.stack(undefined, axis=-1)
        eligible = active & jnp.all(jnp.stack(supported, axis=-1), axis=-1)
        tie = self.rule.tie
        if isinstance(self.rule, PCOnActions):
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
                weights=self.pareto,
            )
            inside = tb.masked(table)
            kept = table.feas[..., 0] if table.feas is not None else feasible
            move = (eligible & ~kept) if self.full else jnp.zeros_like(kept)
            return (
                jnp.where(move[..., None], payoff, inside),
                kept | move,
            )
        # compared at the optimum: PCOnWeight without a state
        inside, defined = values, feasible
        willing = (
            (inside >= payoff if tie == "stay" else inside > payoff) | undefined_
        ) & defined[..., None]
        kept = jnp.where(active, jnp.all(willing, axis=-1), defined)
        move = (eligible & ~kept) if self.full else jnp.zeros_like(kept)
        return (
            jnp.where(
                move[..., None],
                payoff,
                jnp.where(kept[..., None], inside, -jnp.inf),
            ),
            kept | move,
        )

    def _aux(
        self,
        *,
        fn: tuple[Bound, str],
        lead: tuple[VarName, ...],
        period: Period,
        solve_grids: SolveGrids | None,
        params: Params,
    ) -> FloatND | BoolND:
        value, scope = self.sub.evaluate(
            fn=fn[0],
            name=fn[1],
            period=period,
            solve_grids=solve_grids,
            params=params,
        )
        grids = self.sub.grids(solve_grids=solve_grids)
        return jnp.broadcast_to(
            tb.expand(x=value, axes=scope, target=lead),
            tuple(np.shape(grids[a])[0] for a in lead),
        )

    def _consent(
        self,
        *,
        stay: tuple[FloatND, BoolND],
        active: BoolND,
        lead: tuple[VarName, ...],
        period: Period,
        v_next: frozendict[RegimeName, FloatND],
        flat_params: FlatParamsView,
        solve_grids: SolveGrids | None,
    ) -> tuple[FloatND, BoolND]:
        """Formation by consent: both prefer the couple, strictly; else stay."""
        evaluate = {
            "period": period,
            "v_next": v_next,
            "flat_params": flat_params,
            "solve_grids": solve_grids,
        }
        if self.formed is None or self.counterparty is None:
            msg = "a consent rule needs the formed couple and the counterparty"
            raise TypeError(msg)
        formed, own, other = self.formed
        counterparty, slot = self.counterparty
        couple, couple_defined = formed(**evaluate)
        single, _ = counterparty(**evaluate)
        n = len(lead)
        couple_own = _broadcast_lead(x=couple[..., own], n=n)
        couple_other = _broadcast_lead(x=couple[..., other], n=n)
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
        return (
            jnp.where(eligible[..., None], couple_own[..., None], values),
            feasible | eligible,
        )


def _broadcast_lead[T: (FloatND, BoolND)](*, x: T, n: int) -> T:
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
    *, values: FloatND, defined: BoolND, weights: FloatND, n_states: int
) -> FloatND:
    """Return the current-shock expectation of an answer, as the outer sum takes it."""
    v = jnp.where(defined[..., None], values, -jnp.inf)
    w = weights[..., None]
    terms = jnp.where(w == 0, 0.0, w * v)
    return jnp.sum(terms, axis=n_states)


# ---------------------------------------------------------------------- builder


@dataclass(frozen=True, kw_only=True)
class Built:
    """A root's composition answer, its stay group's plan, and the values it reads."""

    answer: Answer
    root: _Sub
    targets: tuple[RegimeName, ...]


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
        return (
            _substituted(
                ctx=context(regime),
                projection=functions,
                source_grids=source_grids,
                source_names=tuple(SOURCE + s for s in root_ctx.state_names),
            ),
            functions,
        )

    def raw(
        *,
        regime: RegimeName,
        projection: frozendict[StateName, Function],
        owner_ctx: ModelContext,
        prefix: str,
        through: frozendict[StateName, Function],
    ) -> Answer:
        ctx, _ = projected(
            regime=regime,
            projection=projection,
            owner_ctx=owner_ctx,
            prefix=prefix,
            through=through,
        )
        sub = compile_sub(
            ctx=ctx, periods=periods, targets=targets_of(regime), keep=(), budget=budget
        )
        return Answer(sub=sub, members=sub.ir.members, pareto=sub.ir.pareto)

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
        draws: bool,
    ) -> Answer:
        """A regime's problem with its divorce rule, on the source's grid."""
        declaration = cast("CompositionAction", ctx.user.composition_action)
        rule = declaration.rule
        keep = tuple(sub_ctx.action_names) if isinstance(rule, PCOnActions) else ()
        if draws:
            keep = (*keep, CURRENT_DRAW)
        sub = compile_sub(
            ctx=sub_ctx,
            periods=periods,
            targets=targets_of(ctx.regime),
            keep=keep,
            budget=budget,
        )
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
            pareto=sub.ir.pareto,
            rule=rule,
            full=full,
            destinations=frozendict(destinations),
            adjustments=frozendict(adjustments),
            available=aux(
                fn=declaration.available,
                path="composition_action__available",
                ctx=ctx,
            ),
        )

    declaration = cast("CompositionAction", root_ctx.user.composition_action)
    draws = root_ctx.current_plan is not None
    rule = declaration.rule
    if not isinstance(rule, Consent):
        answer = with_rule(
            ctx=root_ctx,
            sub_ctx=root_ctx,
            through=through_root,
            full=True,
            draws=draws,
        )
    else:
        d = declaration.destinations.get("self")
        if len(declaration.destinations) != 1 or d is None or d.role is None:
            msg = f"{root_ctx.regime}: a formation by a regime of several members"
            raise NotRepresentable(msg)
        couple_ctx = context(d.regime)
        sub_ctx, couple_states = projected(
            regime=d.regime,
            projection=_landing_projection(declaration=d),
            owner_ctx=root_ctx,
            prefix="composition_action__destinations__self",
            through=through_root,
        )
        if couple_ctx.user.composition_action is None:
            formed = Answer(
                sub=compile_sub(
                    ctx=sub_ctx,
                    periods=periods,
                    targets=targets_of(d.regime),
                    keep=(),
                    budget=budget,
                ),
                members=tuple(couple_ctx.user.members),
                pareto=(),
            )
            formed = dataclasses.replace(
                formed, members=formed.sub.ir.members, pareto=formed.sub.ir.pareto
            )
        else:
            formed = with_rule(
                ctx=couple_ctx,
                sub_ctx=sub_ctx,
                through=couple_states,
                full=False,
                draws=False,
            )
        counterparty = rule.counterparty
        other = raw(
            regime=counterparty.regime,
            projection=_landing_projection(declaration=counterparty),
            owner_ctx=root_ctx,
            prefix="composition_action__counterparty",
            through=through_root,
        )
        # pylcm refuses a counterparty of several members (`Consent` needs singletons)
        keep = (CURRENT_DRAW,) if draws else ()
        stay = compile_sub(
            ctx=root_ctx, periods=periods, targets=targets, keep=keep, budget=budget
        )
        answer = Answer(
            sub=stay,
            members=stay.ir.members,
            pareto=stay.ir.pareto,
            rule=rule,
            formed=(
                formed,
                formed.members.index(d.role),
                formed.members.index(counterparty.role),
            ),
            counterparty=(other, 0),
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
    "reached_regimes",
    "unsupported_composition",
]
