"""Lower a pylcm regime to the Bellman IR.

The front end reads the regime the user wrote (functions, constraints, laws of motion,
processes) and the resolved parameters, traces every function (the bodies level) and
builds the factor graph. Nothing here depends on function or variable names: the
structure comes from the regime's DAG and the facts derived from the bodies.

The lowered IR is deliberately unrewritten: every term and mask has the full scope
(all states and actions), and utility is one term. The rewrite rules then narrow the
scopes and split the terms (see `rules/`).

The IR is built as a value: each section of the lowering takes the IR built so far
and returns it extended. What the lowering reads of the regime (its functions, their
bodies, the lottery feeds) is the frozen `FrontEnd`, whose methods the rules and the
solver call later through the IR's hooks.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from dags import get_free_arguments, with_signature
from numpy.typing import DTypeLike

from _lcm.bellman_compiler.frontend.aggregators import (
    Argument,
    Weight,
    arguments,
    bound,
    is_discounted_sum,
)
from _lcm.bellman_compiler.frontend.binding import (
    Bound,
    Pick,
    bind,
    is_discrete,
    is_transition_weight,
    regime_functions,
)
from _lcm.bellman_compiler.frontend.context import (
    CURRENT_DRAW,
    ModelContext,
    NotRepresentable,
)
from _lcm.bellman_compiler.frontend.functions import (
    Composed,
    ComposedInputs,
    Feed,
    OuterWeight,
    Realiser,
    Stacked,
    StateNode,
    SupportNode,
    TargetCoordinate,
)
from _lcm.bellman_compiler.frontend.support import aggregation, unsupported
from _lcm.bellman_compiler.ir.algebra import MAX_PLUS, Semiring, log_sum_exp_param
from _lcm.bellman_compiler.ir.facts import (
    Facts,
    InputSpec,
    NodeShape,
    analyze,
    example_input,
)
from _lcm.bellman_compiler.ir.graph import (
    MEMBER,
    PROFILE,
    Aggregator,
    BellmanIR,
    EdgeExtension,
    Factor,
    FactorFunction,
    FactorKind,
    FactorSource,
    JointCoordinate,
    Lottery,
    LoweringHooks,
    ParetoFunction,
    Var,
    VarKind,
    VarName,
    carries_member_axis,
    read_only_grid,
)
from _lcm.bellman_compiler.ir.params import ParamAddress, Parametrized, Params
from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.grids import Grid
from _lcm.params.edges import process_param_names
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.regime_building.collective import (
    PARETO_OBJECTIVE_ENTRY,
    build_pareto_weights,
    member_name,
)
from _lcm.solution.contract import one_member_utility_name
from _lcm.typing import ParamsLeaf, ReferenceName
from _lcm.utils.containers import unique_in_order
from lcm.grids import (
    IrregSpacedGrid,
)
from lcm.typing import (
    FloatND,
    FunctionName,
    ParameterName,
    RegimeName,
)


def lower(
    *,
    ctx: ModelContext,
    periods: tuple[int, ...],
    targets: tuple[RegimeName, ...],
    opaque: tuple[FunctionName, ...] = (),
    semiring: Semiring = MAX_PLUS,
    split_reads: bool = True,
    keep: tuple[VarName, ...] = (),
) -> BellmanIR:
    """Return one regime and period group lowered to the (unrewritten) Bellman IR.

    `split_reads` (the rule of that name): off-grid continuation reads become one
    deterministic draw per interpolated axis, read one axis at a time; otherwise all
    interpolated axes of a target are read jointly, in one call, as GridSearch does.
    `keep`: the actions and draws the plan does not reduce (`BellmanIR.keep`).
    """
    reason = unsupported(ctx.user)
    if reason:
        msg = f"{ctx.regime}: {reason}"
        raise NotRepresentable(msg)
    return _lower(
        ctx=ctx,
        periods=periods,
        targets=targets,
        opaque=opaque,
        semiring=semiring,
        split_reads=split_reads,
        keep=keep,
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class FrontEnd:
    """What the lowering read of one regime and period group.

    Frozen: the lowering extends `feeds` by building a new front end, and the IR's
    hooks are its methods, pure functions of these fields (and, for `compose`, of the
    variables its caller passes).
    """

    ctx: ModelContext
    fed: frozenset[VarName]
    """The current shocks' names: their realised value is read by name."""

    fed_inner: frozenset[VarName]
    """The lotteries' names: their node is read inside a target's block only."""

    lotteries: frozendict[RegimeName, tuple[str, ...]]
    """Each target's lotteries whose realized node is read by name (`next_health`, a
    post-decision shock `next_xi`, a joint transition `match`)."""

    funcs: frozendict[FunctionName, Bound | Pick]
    """The regime's functions, parameters bound, keyed as in the DAG."""

    variables: frozenset[VarName]
    """The regime's states and actions."""

    bodies: frozendict[FunctionName, Facts]
    """The facts of every function's body."""

    shock_scope: frozenset[VarName]
    """What a current shock's value reads: its row and the states its law reads."""

    feeds: frozendict[RegimeName, frozendict[VarName, Feed]]
    """Each target's lottery draws, by the name of the value each feeds."""

    realise: Realiser | None
    """The current shocks' realiser; None without current shocks."""

    full: tuple[VarName, ...]
    """Every state and action (and the current draw): the unrewritten scope."""

    def hooks(self, *, utility: FunctionName) -> LoweringHooks:
        """Return the IR's hooks: this front end's methods."""
        return LoweringHooks(
            compose=self.compose,
            scope=self.scope,
            declared=self.declared,
            funcs=self.funcs,
            variables=self.variables,
            inputs_scope=self.inputs_scope,
            utility=utility,
        )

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
        return self._inputs_scope(
            deps=body.signature if declared else body.scope,
            name=name,
            block=block,
            declared=declared,
        )

    def inputs_scope(
        self,
        *,
        deps: tuple[ReferenceName, ...] | frozenset[ReferenceName],
        block: RegimeName | None = None,
    ) -> tuple[VarName, ...]:
        """Return the variables a set of a body's inputs reads, shocks included."""
        return self._inputs_scope(deps=deps, name=None, block=block, declared=False)

    def _inputs_scope(
        self,
        *,
        deps: tuple[ReferenceName, ...] | frozenset[ReferenceName],
        name: FunctionName | None,
        block: RegimeName | None,
        declared: bool,
    ) -> tuple[VarName, ...]:
        feeds = self.feeds.get(block, {}) if block is not None else {}
        out: set[VarName] = set()
        for d in deps:
            if d in self.fed:
                # a shock's value: its row and the states its law reads
                out |= self.shock_scope
            elif d in feeds:
                out |= {feeds[d].draw} | set(feeds[d].scope)
            elif (law := self.block_law(name=d, block=block)) is not None:
                if law != name:
                    out |= set(self._scope(name=law, block=block, declared=declared))
            elif d in self.fed_inner:
                if block is not None and d not in self.lotteries[block]:
                    msg = (
                        f"{self.ctx.regime}: {d!r} is read toward {block!r}, which "
                        "neither draws nor computes it"
                    )
                    raise NotRepresentable(msg)
                continue  # read inside a block only
            elif d in self.bodies and d != name:
                out |= set(self._scope(name=d, block=block, declared=declared))
            else:
                out |= {d} & self.variables
        # in declared order: the states, actions and current draw, then the block's
        # draws in the order its lotteries are declared
        laws = self.lotteries[block] if block is not None else ()
        order = (*self.full, *(feeds[law].draw for law in laws if law in feeds))
        scope = tuple(v for v in order if v in out)
        if len(scope) != len(out):
            msg = f"variables {sorted(out - set(scope))} have no declared position"
            raise ValueError(msg)
        return scope

    def compose(
        self,
        *,
        vars: frozendict[VarName, Var],  # noqa: A002 - the IR's field of that name
        target: FunctionName,
        extra: frozendict[FunctionName, Parametrized] | None = None,
        block: RegimeName | None = None,
    ) -> Composed:
        """Return a DAG function composed with what it depends on (see `Composed`).

        `vars` are the IR's variables when the function is made: the caller passes
        them, so a rule that renamed the variables composes with the renamed ones.
        """
        feeds = self.feeds.get(block, {}) if block is not None else {}
        inputs = ComposedInputs(
            ctx=self.ctx,
            fed=self.fed,
            realise=self.realise,
            vars=vars,
            feeds=frozendict(feeds),
        )
        # a law that reads another law of the block (`next_assets` reading
        # `next_income`) reads that law's value; a draw of the block wins
        laws = {
            law.removesuffix(f"@{block}"): self.funcs[law]
            for law in self.funcs
            if block is not None
            and law.startswith("next_")
            and law.endswith(f"@{block}")
            and law.removesuffix(f"@{block}") not in feeds
        }
        return Composed(
            inputs=inputs,
            funcs=self.funcs,
            target=target,
            extra=frozendict(laws | dict(extra or {})),
        )

    def block_law(
        self, *, name: ReferenceName, block: RegimeName | None
    ) -> FunctionName | None:
        """Return the block's own law `next_<state>@<block>` a name reads, or None.

        A draw of the block feeds the name instead (see `feeds`).
        """
        if block is None or name in self.feeds.get(block, {}):
            return None
        law = f"{name}@{block}"
        return law if name.startswith("next_") and law in self.bodies else None


def _lower(
    *,
    ctx: ModelContext,
    periods: tuple[int, ...],
    targets: tuple[RegimeName, ...],
    opaque: tuple[FunctionName, ...],
    semiring: Semiring,
    split_reads: bool,
    keep: tuple[VarName, ...],
) -> BellmanIR:
    """Return the regime and period group's IR."""
    plan = ctx.current_plan
    fed = frozenset(plan.physical_names) if plan is not None else frozenset()
    lotteries: frozendict[RegimeName, tuple[str, ...]] = frozendict(
        {
            tg: tuple(
                law
                for law in ctx.lottery_order.get(tg, ())
                if f"weight_{tg}__{law}" in ctx.functions
            )
            for tg in targets
        }
    )
    fed_inner = frozenset(x for xs in lotteries.values() for x in xs)
    # a law can read another law of its target by name (`next_income`)
    laws = frozenset(
        law
        for tg in targets
        for law in ctx.transitions.get(tg, {})
        if law.startswith("next_")
    )
    funcs = regime_functions(ctx=ctx, targets=targets, fed=fed | fed_inner | laws)
    variables = frozenset(ctx.state_names) | frozenset(ctx.action_names)
    bodies = _trace_bodies(
        ctx=ctx,
        funcs=funcs,
        targets=targets,
        lotteries=lotteries,
        dag_inputs=variables
        | set(funcs)
        | {n.split(":")[-1] for n in funcs}
        | fed
        | laws,
        fed_inner=fed_inner,
        opaque=opaque,
    )
    shock_scope = (
        frozenset({CURRENT_DRAW} | (set(plan.state_inputs) & variables))
        if plan is not None
        else frozenset()
    )
    variables_of = frozendict(
        {
            s: Var(s, "state", ctx.grids[s], is_discrete(ctx.grids[s]))
            for s in ctx.state_names
        }
    ) | frozendict(
        {
            a: Var(a, "action", ctx.grids[a], is_discrete(ctx.grids[a]))
            for a in ctx.action_names
        }
    )
    full = ctx.state_names + ctx.action_names
    realise = None
    if plan is not None:
        variables_of = variables_of | frozendict(
            {
                CURRENT_DRAW: Var(
                    CURRENT_DRAW,
                    "draw",
                    read_only_grid(np.arange(int(np.shape(plan.indices)[0]))),
                    discrete=True,
                    law="current-period shocks "
                    + ", ".join(sorted(plan.physical_names)),
                )
            }
        )
        full = (*full, CURRENT_DRAW)
        realise = Realiser(plan=plan, ctx=ctx, vars=variables_of)
    front = FrontEnd(
        ctx=ctx,
        fed=fed,
        fed_inner=fed_inner,
        lotteries=lotteries,
        funcs=funcs,
        variables=variables,
        bodies=bodies,
        shock_scope=shock_scope,
        feeds=frozendict({tg: frozendict() for tg in targets}),
        realise=realise,
        full=full,
    )
    ir = BellmanIR(
        regime=ctx.regime,
        periods=periods,
        vars=variables_of,
        axis_order=full,
        target_order=(),
        factors=(),
        states=ctx.state_names,
        actions=ctx.action_names,
        blocks=frozendict(),
        semiring=semiring,
        bodies=bodies,
        keep=keep,
    )
    # utility: one term over the full product (the additive split is a rule). A
    # regime names its member's utility `utility` (member "self") or
    # `utility_<member>`
    util = one_member_utility_name(members=tuple(ctx.user.members))
    if ctx.user.taste_shocks is not None:
        # EV1 taste shocks on the discrete actions: max over the continuous
        # actions, then pylcm's smoothed max with the runtime scale over the
        # discrete ones
        lse = log_sum_exp_param(regime=ctx.regime, key="taste_shocks__scale")
        discrete = [a for a in ctx.action_names if is_discrete(ctx.grids[a])]
        ir = replace(
            ir,
            action_semiring=frozendict.fromkeys(discrete, lse),
            eliminate_first=tuple(a for a in ctx.action_names if a not in discrete),
        )
    ir = _utility(front=front, ir=ir, name=util)
    constraints = [
        f"constraint:{name}"
        for name in ctx.user.constraint_order
        if name in ctx.constraints
    ]
    for i, name in enumerate(constraints):
        ir = _add(
            front=front,
            ir=ir,
            fid=f"c{i}",
            kind="mask",
            name=name,
            source=name.split(":")[1],
            fn=front.compose(
                vars=ir.vars, target=name, extra=frozendict({name: funcs[name]})
            ),
        )
    if plan is not None and realise is not None:
        # the current shocks' weights: pylcm's factors, multiplied across groups
        ws = ir.order(frozenset(plan.state_inputs) & variables)
        ir = replace(
            ir,
            factors=(
                *ir.factors,
                Factor(
                    id="o0",
                    kind="outer_weight",
                    source="current-period shocks",
                    scope=ws,
                    out_var=CURRENT_DRAW,
                    fn=OuterWeight(realise=realise),
                ),
            ),
            exact_scopes=ir.exact_scopes | {"o0": ws},
            declared_scopes=ir.declared_scopes | {"o0": ws},
            outer=(CURRENT_DRAW,),
        )
    combination = _aggregation_of(front=front, targets=targets)
    if ctx.terminal or not targets:
        if not ctx.terminal:
            ir = replace(
                ir,
                notes=(
                    *ir.notes,
                    "no target regime in the next period: V = max over the flow",
                ),
            )
        return replace(ir, hooks=front.hooks(utility=util))
    front, ir = _aggregated(front=front, ir=ir, combination=combination)
    for target in targets:
        front, ir = _target_block(
            front=front, ir=ir, target=target, split_reads=split_reads
        )
    return replace(
        ir,
        notes=(*ir.notes, *_unsupported_notes(bodies)),
        hooks=front.hooks(utility=util),
    )


def _unsupported_notes(bodies: frozendict[FunctionName, Facts]) -> tuple[str, ...]:
    """Return a note for each body with a primitive no transfer rule covers.

    The notes are messages and a regime declares no order of its functions (the
    bodies are traced in waves of a set), so they are sorted by function name.
    """
    return tuple(
        f"{name}: no transfer rule for {sorted(bodies[name].unsupported)}; "
        "dependence only"
        for name in sorted(bodies)
        if bodies[name].unsupported
    )


def _dtype(*, ctx: ModelContext, name: ParameterName) -> DTypeLike:
    known = ctx.input_dtype(name)
    if known is not None:
        return known
    g = ctx.grids.get(name)
    if g is not None and is_discrete(g):
        return jnp.int32
    return jnp.result_type(float)


def _trace_bodies(
    *,
    ctx: ModelContext,
    funcs: frozendict[FunctionName, Bound | Pick],
    targets: tuple[RegimeName, ...],
    lotteries: frozendict[RegimeName, tuple[str, ...]],
    dag_inputs: frozenset[VarName],
    fed_inner: frozenset[VarName],
    opaque: tuple[FunctionName, ...],
) -> frozendict[FunctionName, Facts]:
    """Trace the functions in DAG order, so each input gets its producer's dtype.

    A wave is a set: within it the order of the traces does not matter, as each reads
    only facts of earlier waves, and nothing reads the order of the bodies returned.
    """
    dag_inputs = dag_inputs | fed_inner
    params = Params(flat=ctx.flat)
    bodies: dict[FunctionName, Facts] = {}
    out_dtypes: dict[FunctionName, InputSpec] = {}
    # a lottery with a support function (a joint transition) feeds its laws one
    # node of the support: they wait for the support's trace, which gives its shape
    supports: dict[FunctionName, VarName] = {}
    for tg, law in ((t, x) for t in targets for x in lotteries[t]):
        g = ctx.targets[tg].grids.get(law.removeprefix("next_"))
        if law.startswith("next_") and g is not None and is_discrete(g):
            out_dtypes[law] = jnp.int32  # a discrete target state: its code
        if f"support_{law}@{tg}" in funcs:
            supports[f"support_{law}@{tg}"] = law
    waits = {law: s for s, law in supports.items()}
    reads = _producers(funcs=funcs, targets=targets, lotteries=lotteries)
    pending = dict(funcs)
    while pending:
        # A wave reads only facts computed in earlier waves.
        ready = {
            n
            for n, f in pending.items()
            if all(
                (reads[n][a] not in pending or reads[n][a] == n)
                and waits.get(a) not in pending
                for a in get_free_arguments(f, return_immutables=True)
            )
        }
        if not ready:
            raise NotRepresentable(f"Cyclic function dependencies: {sorted(pending)}")
        for name in ready:
            f = pending.pop(name)
            signature = get_free_arguments(f, return_immutables=True)
            dtypes = frozendict(
                {
                    a: out_dtypes.get(
                        reads[name][a], out_dtypes.get(a, _dtype(ctx=ctx, name=a))
                    )
                    for a in signature
                }
            )
            bodies[name] = analyze(
                name=name,
                fn=f,
                inputs=frozenset(dag_inputs & set(signature)),
                dtypes=dtypes,
                params=params,
                opaque=name in opaque,
            )
            out_dtypes[name] = bodies[name].output
            if name in supports:
                node = _support_node(name=name, fn=f, dtypes=dtypes, params=params)
                law = supports[name]
                if out_dtypes.get(law, node) != node:
                    msg = (
                        f"{ctx.regime}: lottery {law!r} has supports of different "
                        "shapes toward different targets; not lowered yet"
                    )
                    raise NotRepresentable(msg)
                out_dtypes[law] = node
    return frozendict(bodies)


def _producers(
    *,
    funcs: frozendict[FunctionName, Bound | Pick],
    targets: tuple[RegimeName, ...],
    lotteries: frozendict[RegimeName, tuple[str, ...]],
) -> frozendict[FunctionName, frozendict[ReferenceName, FunctionName]]:
    """Return, per function and argument, the function whose output it reads.

    A law's argument `next_<state>` that no lottery of its block draws reads the
    block's own law `next_<state>@<target>`; any other argument reads its name.
    """
    out = {}
    for name, f in funcs.items():
        block = _block_of(name=name, targets=targets)
        own = (
            frozenset()
            if block is None
            else frozenset(
                a
                for a in get_free_arguments(f, return_immutables=True)
                if a.startswith("next_")
                and a not in lotteries[block]
                and f"{a}@{block}" in funcs
            )
        )
        out[name] = frozendict(
            {
                a: f"{a}@{block}" if a in own else a
                for a in get_free_arguments(f, return_immutables=True)
            }
        )
    return frozendict(out)


def _block_of(
    *, name: FunctionName, targets: tuple[RegimeName, ...]
) -> RegimeName | None:
    """Return the target whose block a function belongs to, or None.

    A law `<law>@<target>` and a weight `weight_<target>__<law>` belong to their
    target's block.
    """
    if "@" in name:
        block = name.rsplit("@", 1)[1]
        return block if block in targets else None
    if is_transition_weight(name):
        return next((t for t in targets if name.startswith(f"weight_{t}__")), None)
    return None


def _n_weights(ir: BellmanIR) -> int:
    """Return the number of weights so far: the next weight's id is `w<n>`."""
    return sum(1 for f in ir.factors if f.kind == "weight")


def _utility(*, front: FrontEnd, ir: BellmanIR, name: FunctionName) -> BellmanIR:
    """Add the utility term: the one member's, or every member's over their axis."""
    members = tuple(front.ctx.user.members)
    if not carries_member_axis(members):
        return _add(front=front, ir=ir, fid="u0", kind="term", name=name)
    ir = _members(front=front, ir=ir, members=members)
    return _member_utilities(front=front, ir=ir)


def _members(*, front: FrontEnd, ir: BellmanIR, members: tuple[str, ...]) -> BellmanIR:
    """Give a regime with several members its member axis and Pareto weights."""
    ctx = front.ctx
    regime = ctx.regime
    if ctx.user.taste_shocks is not None:
        msg = f"{regime}: taste shocks in a regime with several members"
        raise NotRepresentable(msg)
    weights = build_pareto_weights(
        objective=ctx.user.pareto_objective,
        members=members,
        # the regime's own states: a destination's are functions of the source's here
        state_names=frozenset(ctx.user.states),
    )
    ir = replace(
        _with_axis(ir=ir, axis=MEMBER, kind="member", entries=members), members=members
    )
    if weights.arg_names:
        name = PARETO_OBJECTIVE_ENTRY
        fn = bind(
            fn=_in_member_order(compute=weights.compute, members=members),
            name=name,
            ctx=ctx,
            dag_names=frozenset(ctx.functions),
        )
        reads = get_free_arguments(fn, return_immutables=True)
        return replace(
            ir,
            pareto=ParetoFunction(
                fn=front.compose(
                    vars=ir.vars, target=name, extra=frozendict({name: fn})
                ),
                scope=front.inputs_scope(deps=frozenset(reads) - {"period", "age"}),
            ),
        )
    # pylcm refuses negative and all-zero weights when the regime is declared
    computed = weights.compute()
    return replace(ir, pareto=tuple(float(computed[m]) for m in members))


def _in_member_order(
    *, compute: Callable[..., frozendict[str, FloatND]], members: tuple[str, ...]
) -> Callable[..., FloatND]:
    """Return the members' weights as one array, in member order."""

    @with_signature(args=list(get_free_arguments(compute, return_immutables=True)))
    def weights(**kwargs: ParamsLeaf) -> FloatND:
        computed = compute(**kwargs)
        return jnp.stack(
            [jnp.asarray(computed[member], dtype=float) for member in members]
        )

    return weights


def _with_axis(
    *, ir: BellmanIR, axis: VarName, kind: VarKind, entries: tuple[str, ...]
) -> BellmanIR:
    """Return the IR with an axis of named entries that no step sums or maximizes."""
    return replace(
        ir,
        axis_order=(*ir.axis_order, axis),
        vars=ir.vars
        | frozendict(
            {
                axis: Var(
                    axis,
                    kind,
                    read_only_grid(np.arange(len(entries))),
                    discrete=True,
                    law=f"{kind}s " + ", ".join(entries),
                )
            }
        ),
    )


def _member_utilities(*, front: FrontEnd, ir: BellmanIR) -> BellmanIR:
    """Add the members' utilities as one term over the member axis."""
    names = tuple(member_name(base="utility", member=m) for m in ir.members)
    return _stacked(front=front, ir=ir, fid="u0", kind="term", names=names, axis=MEMBER)


def _stacked(
    *,
    front: FrontEnd,
    ir: BellmanIR,
    fid: str,
    kind: FactorKind,
    names: tuple[FunctionName, ...],
    axis: VarName,
) -> BellmanIR:
    """Add one factor holding a function per entry of an axis."""
    scope: set[VarName] = {axis}
    declared: set[VarName] = {axis}
    for name in names:
        scope |= set(front.scope(name=name))
        declared |= set(front.declared(name=name))
    factor = Factor(
        id=fid,
        kind=kind,
        source=" | ".join(names),
        scope=(*front.full, axis),
        fn=Stacked(
            functions=tuple(front.compose(vars=ir.vars, target=n) for n in names),
            axis=axis,
        ),
        facts=tuple(f for n in names for f in front.bodies[n].describe()),
        bodies=names,
    )
    return replace(
        ir,
        factors=(*ir.factors, factor),
        exact_scopes=ir.exact_scopes | {fid: ir.order(frozenset(scope))},
        declared_scopes=ir.declared_scopes | {fid: ir.order(frozenset(declared))},
    )


def _add(
    *,
    front: FrontEnd,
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
    cell: tuple[jax.ShapeDtypeStruct, ...] = (),
) -> BellmanIR:
    """Return the IR with a factor over the full scope, built from one function."""
    factor = Factor(
        id=fid,
        kind=kind,
        source=source if source is not None else name,
        scope=front.full,
        out_var=out_var,
        fn=fn if fn is not None else front.compose(vars=ir.vars, target=name),
        block=block,
        facts=tuple(front.bodies[name].describe()) if facts else (),
        bodies=(name,),
        extend=extend,
        cell=cell,
    )
    return replace(
        ir,
        factors=(*ir.factors, factor),
        exact_scopes=ir.exact_scopes | {fid: front.scope(name=name, block=block)},
        declared_scopes=ir.declared_scopes
        | {fid: front.declared(name=name, block=block)},
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _Aggregation:
    """How a regime combines utility and continuation in the solve."""

    aggregators: tuple[Bound, ...] = ()
    """The aggregator, or the objective's and the stored value's; none in a terminal
    regime."""

    certainty_equivalent: CertaintyEquivalent | None = None
    """The nonlinear certainty equivalent, if any."""

    discounted: bool = True
    """Whether every aggregator is `utility + weight * CE` of an expectation."""


def _aggregation_of(
    *, front: FrontEnd, targets: tuple[RegimeName, ...]
) -> _Aggregation:
    """Return the regime's aggregation; refuse one that is not lowered."""
    ctx = front.ctx
    if ctx.terminal:
        return _Aggregation()
    declared, ce = aggregation(ctx)
    aggregators = tuple(
        bound(aggregator=agg, ctx=ctx, functions=frozenset(front.funcs))
        for agg in declared
    )
    discounted = ce is None and all(
        _is_discounted_sum(front=front, aggregator=agg) for agg in aggregators
    )
    if not discounted:
        _check_aggregation(ctx=ctx, targets=targets)
    return _Aggregation(
        aggregators=aggregators, certainty_equivalent=ce, discounted=discounted
    )


def _aggregated(
    *, front: FrontEnd, ir: BellmanIR, combination: _Aggregation
) -> tuple[FrontEnd, BellmanIR]:
    """Add the aggregation: the continuation's weight, or the aggregator itself."""
    aggregators = combination.aggregators
    if len(aggregators) > 1:
        ir = replace(
            _with_axis(
                ir=ir, axis=PROFILE, kind="profile", entries=("objective", "value")
            ),
            decoupled=True,
        )
    if combination.discounted:
        return _discount(front=front, ir=ir, aggregators=aggregators)
    return _aggregator(
        front=front,
        ir=ir,
        aggregators=aggregators,
        ce=combination.certainty_equivalent,
    )


def _is_discounted_sum(*, front: FrontEnd, aggregator: Bound) -> bool:
    """Return whether an aggregator is `utility + weight * CE`."""
    return is_discounted_sum(
        aggregator=aggregator,
        dtypes=frozendict(
            {
                name: front.bodies[name].output
                if name in front.bodies
                else _dtype(ctx=front.ctx, name=name)
                for name in arguments(aggregator)
            }
        ),
        params=Params(flat=front.ctx.flat),
    )


def _check_aggregation(*, ctx: ModelContext, targets: tuple[RegimeName, ...]) -> None:
    """Refuse what is not lowered with a nonlinear aggregator or CE."""
    regime = ctx.regime
    if carries_member_axis(ctx.user.members):
        msg = (
            f"{regime}: a nonlinear aggregator or certainty equivalent in a "
            "regime with several members"
        )
        raise NotRepresentable(msg)
    if ctx.current_plan is not None or ctx.user.taste_shocks is not None:
        msg = (
            f"{regime}: a nonlinear aggregator or certainty equivalent with "
            "current shocks or taste shocks is not lowered yet"
        )
        raise NotRepresentable(msg)
    if not targets:
        msg = f"{regime}: a nonlinear aggregator in a period without targets"
        raise NotRepresentable(msg)
    # a nonlinear certainty equivalent reads V' jointly: `split_reads.alternatives`
    # offers no split lowering for it


def _extended(
    *,
    front: FrontEnd,
    ir: BellmanIR,
    functions: frozendict[FunctionName, Argument | Weight],
) -> tuple[FrontEnd, BellmanIR]:
    """Return the front end and the IR with more functions of the regime's DAG."""
    bodies = frozendict(
        {
            name: analyze(
                name=name,
                fn=fn,
                inputs=frozenset(front.bodies) | front.variables | front.fed,
                dtypes=frozendict(
                    {
                        a: front.bodies[a].output
                        if a in front.bodies
                        else _dtype(ctx=front.ctx, name=a)
                        for a in get_free_arguments(fn, return_immutables=True)
                    }
                ),
                params=Params(flat=front.ctx.flat),
            )
            for name, fn in functions.items()
        }
    )
    front = replace(front, funcs=front.funcs | functions, bodies=front.bodies | bodies)
    return front, replace(ir, bodies=front.bodies)


def _aggregator(
    *,
    front: FrontEnd,
    ir: BellmanIR,
    aggregators: tuple[Bound, ...],
    ce: CertaintyEquivalent | None,
) -> tuple[FrontEnd, BellmanIR]:
    """Add W(utility, CE, args), its arguments as factors over their scopes."""
    names = unique_in_order(tuple(a for agg in aggregators for a in arguments(agg)))
    # an argument no regime function computes: a state, an action, the age, the period
    inputs = {name: f"W:{name}" for name in names if name not in front.funcs}
    front, ir = _extended(
        front=front,
        ir=ir,
        functions=frozendict({key: Argument(name) for name, key in inputs.items()}),
    )
    args = tuple((name, f"k{i}") for i, name in enumerate(names))
    for name, fid in args:
        body = inputs.get(name, name)
        output = front.bodies[body].output
        ir = _add(
            front=front,
            ir=ir,
            fid=fid,
            kind="agg_arg",
            name=body,
            source=name,
            cell=(
                output.leaves
                if isinstance(output, NodeShape)
                else (jax.ShapeDtypeStruct((), output),)
            ),
        )
    lottery = (
        Lottery(
            ce=ce,
            params=frozendict(
                {a: (front.ctx.regime, k) for a, k in ce.flat_param_names.items()}
            ),
        )
        if ce is not None
        else ir.lottery
    )
    ir = replace(
        ir,
        aggregator=Aggregator(fns=aggregators, args=args),
        lottery=lottery,
        notes=(
            *ir.notes,
            f"W = {_described(aggregators)}(utility, CE"
            + "".join(f", {a}" for a in names)
            + ")"
            + (
                f", CE = {type(ce).__name__} of the joint lottery"
                if ce is not None
                else ", CE = sum_r P_r E_r[V']"
            ),
        ),
    )
    return front, ir


def _described(aggregators: tuple[Bound, ...]) -> str:
    """Name the aggregators for the notes: objective, then stored value."""
    return " / ".join(
        getattr(agg.fn, "__name__", type(agg.fn).__name__) for agg in aggregators
    )


def _discount(
    *, front: FrontEnd, ir: BellmanIR, aggregators: tuple[Bound, ...]
) -> tuple[FrontEnd, BellmanIR]:
    """Add the weight of the continuation: one, or the objective's and the value's."""
    names = ("W:weight",) if len(aggregators) == 1 else ("W:objective", "W:value")
    front, ir = _extended(
        front=front,
        ir=ir,
        functions=frozendict(
            {name: Weight(agg) for name, agg in zip(names, aggregators, strict=True)}
        ),
    )
    if len(names) == 1:
        return front, _add(front=front, ir=ir, fid="b0", kind="discount", name=names[0])
    return front, _stacked(
        front=front, ir=ir, fid="b0", kind="discount", names=names, axis=PROFILE
    )


def _lottery_draws(
    *, front: FrontEnd, ir: BellmanIR, target: RegimeName
) -> tuple[FrontEnd, BellmanIR, tuple[VarName, ...]]:
    """Add every lottery's draw toward a target; return the non-state draws too."""
    ctx = front.ctx
    tctx = ctx.targets[target]
    for law in front.lotteries[target]:
        ts = law.removeprefix("next_") if law.startswith("next_") else None
        is_state = ts in tctx.state_names
        wname = f"weight_{target}__{law}"
        n_nodes = int(front.bodies[wname].closed.out_avals[0].shape[-1])
        d = f"{ts if is_state else law}'@{target}"
        support = f"support_{law}@{target}"
        if support in front.funcs:
            # every leaf of the support has the nodes on its leading axis (a joint
            # transition's support is a pytree); the draw feeds one node
            avals = front.bodies[support].closed.out_avals
            if any(not a.shape or a.shape[0] != n_nodes for a in avals):
                msg = (
                    f"{ctx.regime}: lottery {law!r} toward {target}: its "
                    f"support's leaves do not all have {n_nodes} nodes"
                )
                raise NotRepresentable(msg)
            value = SupportNode(
                support=front.compose(
                    vars=ir.vars,
                    target=support,
                    extra=frozendict({support: front.funcs[support]}),
                ),
                draw=d,
            )
            sscope = tuple(front.scope(name=support, block=target))
        elif is_state:
            # the draw's grid is the target grid, so the program feeds it the node
            # value itself (on a discrete grid the code, which is also the index)
            value, sscope = StateNode(d), ()
        else:
            msg = (
                f"{ctx.regime}: lottery {law!r} toward {target} has no support function"
            )
            raise NotRepresentable(msg)
        front = replace(
            front,
            feeds=front.feeds
            | {
                target: front.feeds[target]
                | {law: Feed(draw=d, value=value, scope=sscope)}
            },
        )
        grid = tctx.grids[ts] if ts is not None and is_state else None
        ir = replace(
            ir,
            vars=ir.vars
            | frozendict(
                {
                    d: Var(
                        d,
                        "draw",
                        grid
                        if grid is not None
                        else read_only_grid(np.arange(n_nodes)),
                        is_discrete(grid) if grid is not None else True,
                        target=target,
                        law=law,
                    )
                }
            ),
        )
    draws: list[VarName] = []
    for law in front.lotteries[target]:
        d = front.feeds[target][law].draw
        if d.split("'@")[0] in tctx.state_names:
            continue  # a target state's draw: built with the target's states
        wname = f"weight_{target}__{law}"
        ir = _add(
            front=front,
            ir=ir,
            fid=f"w{_n_weights(ir)}",
            kind="weight",
            name=wname,
            source=f"{wname} -> {d}",
            fn=front.compose(
                vars=ir.vars,
                target=wname,
                extra=frozendict({wname: front.funcs[wname]}),
                block=target,
            ),
            block=target,
            out_var=d,
        )
        draws.append(d)
        ir = replace(ir, axis_order=(*ir.axis_order, d))
    return front, ir, tuple(draws)


def _target_block(
    *, front: FrontEnd, ir: BellmanIR, target: RegimeName, split_reads: bool
) -> tuple[FrontEnd, BellmanIR]:
    """Add a target's draws, its regime weight and its continuation read."""
    ctx = front.ctx
    tctx = ctx.targets[target]
    front, ir, lottery = _lottery_draws(front=front, ir=ir, target=target)
    draws = list(lottery)
    read_axes: list[VarName] = []
    subst_notes: list[str] = []
    coords: list[JointCoordinate] = []
    coords_declared: list[frozenset[VarName]] = []
    for ts in tctx.state_names:
        tgrid = tctx.grids[ts]
        wname = f"weight_{target}__next_{ts}"
        name = f"next_{ts}@{target}"
        d = f"{ts}'@{target}"
        if wname in front.funcs:
            # a draw: pylcm's own weight function (processes and stochastic laws)
            ir = replace(
                ir,
                vars=ir.vars
                | frozendict(
                    {
                        d: Var(
                            d,
                            "draw",
                            tgrid,
                            is_discrete(tgrid),
                            target=target,
                            law=wname.split("__", 1)[1],
                        )
                    }
                ),
            )
            weight = front.funcs[wname]
            rows = weight.edge_rows if isinstance(weight, Bound) else None
            extend = None
            if rows is not None and rows.in_solve:
                # pylcm extends the continuation beyond the process's outer
                # nodes with the neighbour row and the distance (`EdgeRows`)
                nb, dist = f"edge_neighbour__{wname}", f"edge_distance__{wname}"
                extend = (
                    front.compose(
                        vars=ir.vars,
                        target=nb,
                        extra=frozendict({nb: rows.neighbour}),
                        block=target,
                    ),
                    front.compose(
                        vars=ir.vars,
                        target=dist,
                        extra=frozendict({dist: rows.distance}),
                        block=target,
                    ),
                )
            ir = _add(
                front=front,
                ir=ir,
                fid=f"w{_n_weights(ir)}",
                kind="weight",
                name=wname,
                source=f"{wname} -> {d}",
                fn=front.compose(
                    vars=ir.vars,
                    target=wname,
                    extra=frozendict({wname: weight}),
                    block=target,
                ),
                block=target,
                out_var=d,
                extend=extend,
            )
            draws.append(d)
            ir = replace(ir, axis_order=(*ir.axis_order, d))
            read_axes.append(d)
            continue
        # pylcm refuses a target state without a law (or entry law) at build
        origin = front.bodies[name].origin
        if (
            origin is not None
            and origin in ir.vars
            and np.array_equal(np.asarray(ctx.grids[origin]), np.asarray(tgrid))
        ):
            # identity law onto the same grid: a substitution, no read weights
            read_axes.append(origin)
            if origin != ts:
                subst_notes.append(f"{ts}'={origin}")
            continue
        # off-grid law: read V' at the law's value with pylcm's own interpolation
        # (`map_coordinates`, linear with extrapolation on continuous grids, the
        # node itself on discrete ones); an entry between a process's nodes is
        # interpolated on them, NaN off their range
        grid_obj = tctx.grid_objects[ts]
        kind = _read_kind(
            entered=f"next_{ts}" in tctx.entries, discrete=is_discrete(tgrid)
        )
        coord = TargetCoordinate(
            front.compose(
                vars=ir.vars,
                target=name,
                extra=frozendict({name: front.funcs[name]}),
                block=target,
            ),
            grid_obj,
            np.asarray(tgrid),
            None
            if kind == "entry"
            else _runtime_points(ctx=ctx, target=target, state=ts, grid=grid_obj),
            entered_process=kind == "entry",
            entry_params=_entry_params(ctx=ctx, target=target, state=ts, grid=grid_obj)
            if kind == "entry"
            else (),
        )
        if split_reads:
            ir = replace(
                ir,
                vars=ir.vars
                | frozendict(
                    {
                        d: Var(
                            d,
                            "draw",
                            tgrid,
                            is_discrete(tgrid),
                            target=target,
                            law=f"next_{ts} ({kind})",
                        )
                    }
                ),
            )
            fid = f"w{_n_weights(ir)}"
            ir = replace(
                ir,
                factors=(
                    *ir.factors,
                    Factor(
                        id=fid,
                        kind="weight",
                        source=f"next_{ts} -> {d} ({kind})",
                        scope=front.full,
                        out_var=d,
                        fn=coord,
                        block=target,
                        interp=True,
                        bodies=(name,),
                        pinned=is_discrete(tgrid),
                        facts=tuple(front.bodies[name].describe()),
                    ),
                ),
                exact_scopes=ir.exact_scopes
                | {fid: front.scope(name=name, block=target)},
                declared_scopes=ir.declared_scopes
                | {fid: front.declared(name=name, block=target)},
                axis_order=(*ir.axis_order, d),
            )
            draws.append(d)
            read_axes.append(d)
        else:
            coords.append(
                (
                    len(read_axes),
                    coord,
                    front.scope(name=name, block=target),
                    is_discrete(tgrid),
                    f"next_{ts}",
                )
            )
            coords_declared.append(frozenset(front.declared(name=name, block=target)))
            read_axes.append(f"{ts}'=@next_{ts}")
    ir = replace(
        ir,
        target_order=(*ir.target_order, target),
        blocks=ir.blocks | {target: tuple(draws)},
    )
    index = len(ir.blocks) - 1
    p = f"P[{target}]"
    ir = _add(
        front=front,
        ir=ir,
        fid=f"p{index}",
        kind="regime_weight",
        name=p,
        fn=front.compose(vars=ir.vars, target=p, extra=frozendict({p: front.funcs[p]})),
        block=target,
        facts=False,
    )
    # the regime weight's scope is the block's, not the draws'
    ir = replace(
        ir,
        exact_scopes=ir.exact_scopes | {f"p{index}": front.scope(name=p)},
        declared_scopes=ir.declared_scopes | {f"p{index}": front.declared(name=p)},
    )
    return front, _read(
        front=front,
        ir=ir,
        target=target,
        vid=f"v{index}",
        read_axes=tuple(read_axes),
        # a law may read the draw of a state that comes later in the target's
        # order: rank the coordinates' scopes once every draw of the block has its
        # axis position
        coords=tuple(
            (axis, coordinate, ir.order(scope), pinned, law)
            for axis, coordinate, scope, pinned, law in coords
        ),
        coords_declared=tuple(coords_declared),
        subst_notes=tuple(subst_notes),
    )


def _read_kind(*, entered: bool, discrete: bool) -> str:
    """Return how an off-grid law is read off V', for the IR's description."""
    if entered:
        return "entry"
    return "node" if discrete else "linear interpolation"


def _read(
    *,
    front: FrontEnd,
    ir: BellmanIR,
    target: RegimeName,
    vid: str,
    read_axes: tuple[VarName, ...],
    coords: tuple[JointCoordinate, ...],
    coords_declared: tuple[frozenset[VarName], ...],
    subst_notes: tuple[str, ...],
) -> BellmanIR:
    """Add a target's continuation read."""
    tctx = front.ctx.targets[target]
    if ir.collective:
        # each member reads its own slot of the target's value: pylcm refuses a
        # target of a regime with several members that has other members
        read_axes = (*read_axes, MEMBER)
    plain = tuple(
        a
        for a in read_axes
        if not a.startswith(tuple(f"{s}'=@" for s in tctx.state_names))
    )
    notes = [
        *subst_notes,
        *(f"{a.split('=@')[0]} at {a.split('=@')[1]}" for a in read_axes if "=@" in a),
    ]
    if coords:
        law_scope = set[VarName]().union(*(set(c[2]) for c in coords))
        rscope = ir.order(frozenset(plain) | set(front.full))
        ir = replace(
            ir,
            exact_scopes=ir.exact_scopes
            | {vid: ir.order(frozenset(plain) | law_scope)},
            declared_scopes=ir.declared_scopes
            | {vid: ir.order(frozenset(plain).union(*coords_declared))},
        )
    else:
        rscope = read_axes
    return replace(
        ir,
        factors=(
            *ir.factors,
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
            ),
        ),
    )


def _support_node(
    *,
    name: FunctionName,
    fn: Parametrized,
    dtypes: frozendict[ReferenceName, InputSpec],
    params: Params,
) -> InputSpec:
    """Return the shape of one node of a lottery's support.

    A support is a pytree whose leaves have the nodes on their leading axis; a node
    is the same pytree without that axis. A bare array's node is a scalar of its dtype,
    as for any other draw.
    """
    shape = jax.eval_shape(
        lambda inputs: fn(params, **inputs),
        frozendict({a: example_input(d) for a, d in dtypes.items()}),
    )
    leaves, treedef = jax.tree.flatten(shape)
    if not leaves or any(not leaf.shape for leaf in leaves):
        msg = f"{name}: a support needs its nodes on the leading axis of every leaf"
        raise NotRepresentable(msg)
    if treedef == jax.tree.structure(0) and len(leaves[0].shape) == 1:
        return leaves[0].dtype
    return NodeShape(
        treedef=treedef,
        leaves=tuple(
            jax.ShapeDtypeStruct(leaf.shape[1:], leaf.dtype) for leaf in leaves
        ),
    )


def _entry_params(
    *, ctx: ModelContext, target: RegimeName, state: VarName, grid: Grid
) -> tuple[tuple[ParameterName, ParamAddress], ...]:
    """Bind the physical landing to the target's own process leaves."""
    if not isinstance(grid, _ContinuousStochasticProcess):
        return ()
    names = process_param_names(
        state=state, params=grid.params_to_pass_at_runtime, params_regime=None
    )
    for key, _ in names:
        if key not in ctx.flat.get(target, {}):
            msg = f"{target}.{state}: no process parameter {key!r} for entry"
            raise NotRepresentable(msg)
    return tuple((field, (target, key)) for key, field in names)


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
