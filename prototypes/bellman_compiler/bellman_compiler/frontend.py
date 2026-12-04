"""Lower a pylcm regime to the Bellman IR.

The front end reads the regime the user wrote (functions, constraints, laws of motion,
processes) and the resolved parameters, traces every function (the bodies level) and
builds the factor graph. Nothing here depends on function or variable names: the
structure comes from the regime's DAG and the facts derived from the bodies.

The lowered IR is deliberately unrewritten: every term and mask has the full scope
(all states and actions), and utility is one term. The rewrite rules then narrow the
scopes and split the terms (see `rules.py`).

Prototype limits (raised as `NotRepresentable`): continuation reads must land on the
target's grid (identity laws such as `next_wealth = saving` on the same grid), and
only the default aggregator `W = utility + discount_factor * E[V']` is supported.
"""

import dataclasses
import functools
import inspect
from dataclasses import dataclass, field
from types import SimpleNamespace

import dags
import jax
import jax.numpy as jnp
import numpy as np

from _lcm.regime_building.V import _clip_grid_value

from . import params as P
from .facts import Facts, analyze
from .ir import MAX_PLUS, BellmanIR, Factor, Semiring, Var, log_sum_exp_param


class NotRepresentable(Exception):
    """The regime contains a construct the IR cannot represent."""


class UnsupportedModelError(Exception):
    """FactoredGridSearch cannot solve a regime of the user's model.

    Raised instead of solving the regime some other way, so a model never runs on a
    different solver than the one it declares.
    """

    def __init__(self, regime: str, reason: str, *, hint: str | None = None) -> None:
        reason = reason.removeprefix(f"{regime}: ")
        self.regime, self.reason = regime, reason
        hint = hint or (
            "Declare this regime with `solver=GridSearch()`, or change the model so "
            "the regime uses only supported building blocks."
        )
        super().__init__(
            f"FactoredGridSearch does not support regime {regime!r}: {reason}. {hint}"
        )


# --------------------------------------------------------------------------- model context


@dataclass
class RegimeContext:
    name: str
    user: object  # lcm.Regime
    internal: object  # _lcm.engine.Regime
    params: dict  # resolved flat params of this regime (function__param -> value)
    fixed: dict  # resolved fixed params
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    grids: dict  # variable -> grid values
    active_periods: tuple[int, ...]
    terminal: bool
    problem: str | None = None  # why the front end cannot lower this regime


@dataclass
class ModelContext:
    regimes: dict[str, RegimeContext]
    n_periods: int
    transitions: dict = field(default_factory=dict)  # regime -> target -> fn
    ages: object = None  # age of each period
    model: object = None
    flat: object = None  # pylcm's resolved flat params

    def targets(self, regime: str, period: int) -> tuple[str, ...]:
        """Target regimes whose value function exists in the next period."""
        out = []
        reachable = self.regimes[regime].internal.solution.transitions
        for target in self.transitions.get(regime, {}):
            # pylcm's regime-transition function also names unreachable targets
            # (probability 0); the finalized regime has laws only toward real ones
            # (a stateless target such as `dead` needs no laws, so it is never listed)
            if period + 1 in self.regimes[target].active_periods and (
                target in reachable or not self.regimes[target].state_names
            ):
                out.append(target)
        return tuple(out)

    def period_groups(
        self, regime: str
    ) -> list[tuple[tuple[int, ...], tuple[str, ...]]]:
        """Periods sharing targets and every age/period-specialized object."""
        groups: dict = {}
        for p in self.regimes[regime].active_periods:
            targets = self.targets(regime, p)
            key = (targets, specialization_key(self, regime, p, targets))
            groups.setdefault(key, []).append(p)
        return [(tuple(ps), key[0]) for key, ps in groups.items()]

    def grids_at(self, regime: str, period: int) -> dict:
        """A regime's grid values in a period (age/period-specialized grids built)."""
        r = self.regimes[regime]
        out = dict(r.grids)
        for name, w in specialized_grids(r.user).items():
            out[name] = np.asarray(w.build(_coordinate_of(self, w, period)).to_jax())
        return out

    def grid_object_at(self, regime: str, state: str, period: int):
        r = self.regimes[regime]
        w = specialized_grids(r.user).get(state)
        return (
            r.internal.solution.grids[state]
            if w is None
            else w.build(_coordinate_of(self, w, period))
        )


_SPECIALIZED = {
    "AgeSpecializedFunction",
    "PeriodSpecializedFunction",
    "AgeSpecializedGrid",
    "PeriodSpecializedGrid",
}


def _unphased(obj):
    return obj.solve if type(obj).__name__ == "Phased" else obj


def specialized_functions(user) -> dict:
    out = {}
    for name, f in {**user.functions, **user.constraints}.items():
        f = _unphased(f)
        if type(f).__name__ in ("AgeSpecializedFunction", "PeriodSpecializedFunction"):
            out[name] = f
    return out


def specialized_grids(user) -> dict:
    return {
        n: g
        for n, g in {**user.states, **user.actions}.items()
        if type(g).__name__ in ("AgeSpecializedGrid", "PeriodSpecializedGrid")
    }


def _coordinate_of(ctx, wrapper, period: int):
    """`build`'s argument: the period itself, or the period's age."""
    if type(wrapper).__name__.startswith("Period"):
        return period
    return ctx.model._time.exact_values[period]


def specialization_key(ctx, regime: str, period: int, targets) -> tuple:
    """What must be equal for two periods to share one lowered program."""
    r = ctx.regimes[regime]
    key = []
    for name, w in specialized_functions(r.user).items():
        c = _coordinate_of(ctx, w, period)
        key.append(
            (name, w.signature(c) if w.signature is not None else ("period", period))
        )
    for name in specialized_grids(r.user):
        key.append((name, tuple(ctx.grids_at(regime, period)[name].tolist())))
    for t in targets:
        for name in specialized_grids(ctx.regimes[t].user):
            key.append((t, name, tuple(ctx.grids_at(t, period + 1)[name].tolist())))
    plan = _current_plan(r, period)
    if plan is not None:  # node banks are resolved per exact age
        key.append(
            (
                "shocks",
                tuple(
                    np.asarray(leaf).tobytes()
                    for leaf in jax.tree.leaves(plan.node_operands)
                ),
            )
        )
    return tuple(key)


def model_context(model, params) -> ModelContext:
    flat, _ = model._prepare_call(
        params=params, runtime_checks=False, use_categorical_codes=False
    )
    regimes = {}
    transitions = {}
    for name, internal in model._regimes.items():
        user = model._user_regimes[name]
        sas = internal.solution.state_action_space(regime_params=flat[name])
        variables = internal.solution._variables
        grids = {
            **{k: np.asarray(v) for k, v in sas.states.items()},
            **{k: np.asarray(v) for k, v in sas.actions.items()},
        }
        problem = None
        regimes[name] = RegimeContext(
            name=name,
            user=user,
            internal=internal,
            params=dict(flat[name]),
            fixed=dict(internal.resolved_fixed_params),
            state_names=tuple(variables.state_names),
            action_names=tuple(variables.action_names),
            grids=grids,
            active_periods=tuple(internal.active_periods),
            terminal=bool(internal.terminal),
            problem=problem,
        )
        if not internal.terminal:
            edges = dict(flat.get("edges", {}).get(name, {}))
            try:
                with P.runtime(flat):
                    transitions[name] = _regime_transition_functions(
                        internal, edges, grids, name
                    )
            except Exception as e:
                regimes[name].problem = f"regime transition cannot be lowered ({e})"
                transitions[name] = {}
    n_periods = 1 + max(p for r in regimes.values() for p in r.active_periods)
    return ModelContext(
        regimes=regimes,
        n_periods=n_periods,
        transitions=transitions,
        ages=jnp.asarray(np.asarray(model._time.values)),
        model=model,
        flat=flat,
    )


def _regime_transition_functions(
    internal, edge_params: dict, grids: dict, name: str
) -> dict:
    fn = internal.solution.compute_regime_transition_probs
    sig = list(inspect.signature(fn).parameters)
    fixed = internal.resolved_fixed_params
    consts = {a: fixed[a] for a in sig if a in fixed}
    runtime = [a for a in sig if a not in fixed and a in edge_params]
    free = [a for a in sig if a not in consts and a not in runtime]

    def bound(**kw):
        return fn(**consts, **{a: P.get(f"edges/{name}", a) for a in runtime}, **kw)

    probe = bound(
        **{
            a: jnp.asarray(grids[a][0]) if a in grids else jnp.asarray(0, jnp.int32)
            for a in free
        }
    )
    out = {}
    for target in probe:

        def p(*, _t=target, **kw):
            return bound(**kw)[_t]

        p.__signature__ = inspect.Signature(
            [inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY) for a in free]
        )
        p.__name__ = f"P[{target}]"
        out[target] = p
    return out


# --------------------------------------------------------------------------- whitelist

# Regime fields the IR understands. Every other field must hold its default; a regime
# that uses one is refused (`UnsupportedModelError`).
_DEFAULT_FIELDS = {
    "joint_transitions": "joint transitions",
    "taste_shocks": "EV1 taste shocks",
    "koopmans_aggregator": "a custom Koopmans aggregator",
    "certainty_equivalent": "a certainty equivalent",
    "shocks": "current-period shocks (ShockGroup)",
    "composition_action": "a composition action (exit, entry)",
    "pareto_objective": "a Pareto objective",
}
# Regime fields the IR reads (members: exactly one). Every field of `lcm.Regime` must
# be here or in _DEFAULT_FIELDS: a field pylcm adds or renames is refused, not ignored.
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
}


# building blocks lowered natively (see coverage.REGISTRY); anything else is refused
_NATIVE_GRIDS = {
    "DiscreteGrid",
    "LinSpacedGrid",
    "LogSpacedGrid",
    "IrregSpacedGrid",
    "PiecewiseLinSpacedGrid",
    "PiecewiseLogSpacedGrid",
    "RouwenhorstAR1Process",
    "TauchenAR1Process",
    "TauchenNormalMixtureAR1Process",
    "UniformIIDProcess",
    "NormalIIDProcess",
    "LogNormalIIDProcess",
    "NormalMixtureIIDProcess",
}
_NOT_LOWERED = {"JointTransition"}


def aggregation(ctx, regime_name: str):
    """(aggregator, certainty equivalent) of a regime that is not expected utility.

    (None, None): W = utility + discount_factor * E[V'], which the IR folds into the
    max-plus sum. Otherwise the aggregator the regime runs in the solve (its own, else
    the model's) and its certainty equivalent, None when that is the linear
    expectation. A field the regime leaves unset takes the model's.
    """
    from lcm import LinearExpectation
    from lcm.koopmans_aggregation import LinearAggregator

    user = ctx.regimes[regime_name].user
    model = ctx.model
    agg = (
        user.get_koopmans_aggregator(phase="solve")
        if hasattr(user, "get_koopmans_aggregator")
        else getattr(user, "koopmans_aggregator", None)
    )
    agg = agg or getattr(model, "koopmans_aggregator", None) or LinearAggregator()
    ce = getattr(user, "certainty_equivalent", None) or getattr(
        model, "certainty_equivalent", None
    )
    ce = None if ce is None or isinstance(ce, LinearExpectation) else ce
    if type(agg) is LinearAggregator and ce is None:
        return None, None
    return agg, ce


def _leaves(obj):
    """A declaration and what it wraps: per-target dicts and phase variants."""
    yield obj
    if hasattr(obj, "items") and callable(obj.items):
        for v in obj.values():
            yield from _leaves(v)
    for attr in ("solve", "simulate"):
        if type(obj).__name__ == "Phased" and hasattr(obj, attr):
            yield from _leaves(getattr(obj, attr))


def unsupported(user) -> str | None:
    """Why the IR cannot represent a user regime, or None (a whitelist, not a blacklist)."""
    from lcm.solvers import GridSearch

    if type(user).__name__ != "Regime":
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
    if len(user.members) != 1:
        return f"has several members {tuple(user.members)} (one value per member)"
    from lcm import CertaintyEquivalent
    from lcm.koopmans_aggregation import CESAggregator, LinearAggregator

    # the aggregators the IR models: W = utility + discount_factor * CE (folded into
    # the max-plus sum) and Epstein-Zin's CES form; any certainty equivalent with an
    # `aggregate` (the joint lottery is reduced in one piece, see `aggregation`)
    known = {
        "koopmans_aggregator": (LinearAggregator, CESAggregator),
        "certainty_equivalent": (CertaintyEquivalent,),
    }
    for name, what in _DEFAULT_FIELDS.items():
        if not hasattr(user, name):
            msg = f"lcm.Regime has no field {name!r}: update frontend._DEFAULT_FIELDS"
            raise RuntimeError(msg)
        value = getattr(user, name)
        if name == "koopmans_aggregator" and type(value) in known[name]:
            continue
        if name == "certainty_equivalent" and isinstance(value, known[name]):
            continue
        if name == "taste_shocks" and type(value).__name__ == "ExtremeValueTasteShocks":
            continue  # lowered: log-sum-exp over the discrete actions
        if name == "shocks":
            continue  # current-period shocks: a fed draw summed outside the actions
        if value not in (None, (), {}) and not (
            hasattr(value, "__len__") and len(value) == 0
        ):
            shown = type(value).__name__ if name in known else what
            return (
                f"declares {what} ({shown}); the IR has no factor for it yet"
                if (name in known)
                else f"declares {what}; the IR has no factor for it yet"
            )
    for name, grid in {**user.states, **user.actions}.items():
        if type(grid).__name__ == "Phased" and callable(grid.solve):
            continue  # a carried state: a derived function in the solve, no grid axis
        grid = _unphased(grid)  # the solve uses the solve-phase grid
        if type(grid).__name__ in ("AgeSpecializedGrid", "PeriodSpecializedGrid"):
            continue  # built per period group; the built grid must be a native type
        if type(grid).__name__ not in _NATIVE_GRIDS:
            return f"{name!r} is a {type(grid).__name__}"
        if getattr(grid, "off_grid", "extrapolate") == "raise" and not hasattr(
            grid, "compute_transition_probs"
        ):
            return f"{name!r} declares off_grid='raise' (needs GridSearch's landing counts)"
    # laws and functions are read from pylcm's finalized regime (pieces composed,
    # per-target laws resolved); refuse only the forms whose semantics the IR lacks
    for name, law in user.state_transitions.items():
        for leaf in _leaves(law):
            if type(leaf).__name__ in _NOT_LOWERED:
                return f"law of motion of {name!r} is a {type(leaf).__name__}"
    for name, f in user.functions.items():
        for leaf in _leaves(f):
            if type(leaf).__name__ in _NOT_LOWERED:
                return f"function {name!r} is a {type(leaf).__name__}"
    return None


# --------------------------------------------------------------------------- binding


def _bind(fn, *, fname: str, regime: RegimeContext, ctx, dag_names: set) -> object:
    """Bind a finalized function's parameters; keep variables, DAG nodes, period free.

    pylcm's finalized functions name their parameters by their qualified flat keys
    (`work_disutility__work_disutility_grid`). Runtime parameters are read from the
    flat parameters current when the function is traced (`params.runtime`), so they are
    inputs of the compiled program; fixed params are constants, as GridSearch binds them.
    """
    sig = list(inspect.signature(fn).parameters)
    variables = set(regime.state_names) | set(regime.action_names)
    consts, runtime = {}, {}
    for a in sig:
        if a in variables or a in dag_names or a in ("period", "age"):
            continue
        # finalized functions use qualified keys; a function built from a specialized
        # factory names its parameters as the user wrote them
        keys = (a, f"{fname}__{a}", f"{regime.name}__{fname}__{a}")
        # the regime's own runtime params, then its own fixed params, and only then
        # another regime's runtime params: a key that is fixed here can be a runtime
        # param of another regime with a different value (ACA's plan premium)
        found = next(((regime.name, k) for k in keys if k in regime.params), None)
        fixed_key = next((k for k in keys if k in regime.fixed), None)
        if found is None and fixed_key is None:
            found = next(
                (
                    (r, k)
                    for k in keys
                    for r in ctx.regimes
                    if k in ctx.regimes[r].params
                ),
                None,
            )
        if found is not None:
            runtime[a] = found
        elif fixed_key is not None:
            value = regime.fixed[fixed_key]
            # structured fixed params (MappingLeaf, e.g. tax brackets) pass through as is
            consts[a] = (
                value if type(value).__name__ == "MappingLeaf" else jnp.asarray(value)
            )
        else:
            msg = f"{regime.name}: no parameter value for argument {a!r} of {fname!r}"
            raise NotRepresentable(msg)
    free = [a for a in sig if a not in consts and a not in runtime]

    def bound_fn(**kw):
        return fn(**consts, **{a: P.get(r, k) for a, (r, k) in runtime.items()}, **kw)

    bound_fn.__signature__ = inspect.Signature(
        [inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY) for a in free]
    )
    bound_fn.__name__ = fname
    return bound_fn


def regime_functions(
    regime: RegimeContext, ctx, targets, period: int, fed: frozenset = frozenset()
) -> dict:
    """The finalized functions of a regime, parameters bound, keyed as in the DAG.

    Read from pylcm's finalized regime, where case pieces are composed, per-target laws
    resolved and every draw has its weight function `weight_<target>__next_<state>`:

    - DAG functions under their names, constraints as `constraint:<name>`;
    - deterministic laws as `next_<state>@<target>`;
    - weights as `weight_<target>__next_<state>`.
    """
    s = regime.internal.solution
    raw = {n: f for n, f in s.functions.items() if not n.startswith("weight_")}
    dag_names = set(raw)
    raw.update({f"constraint:{k}": v for k, v in s.constraints.items()})
    # age/period-specialized functions: the concrete function of this period group
    for name, w in specialized_functions(regime.user).items():
        built = w.build(_coordinate_of(ctx, w, period))
        key = name if name in s.functions else f"constraint:{name}"
        raw[key] = built
    for target in targets:
        for law, f in s.transitions.get(target, {}).items():
            if f"weight_{target}__{law}" in s.functions:
                raw[f"weight_{target}__{law}"] = s.functions[f"weight_{target}__{law}"]
            else:
                raw[f"{law}@{target}"] = f
    out = {}
    for k, f in raw.items():
        bind = functools.partial(
            _bind, fname=k, regime=regime, ctx=ctx, dag_names=dag_names | set(fed)
        )
        out[k] = bound = bind(f)
        rows = getattr(f, "edge_rows", None)
        if rows is not None:
            # pylcm's extension beyond a process's outer nodes, bound like the weight
            bound.edge_rows = SimpleNamespace(
                neighbour=bind(rows.neighbour),
                distance=bind(rows.distance),
                in_solve=rows.in_solve,
            )
    return out


def _dtype(regime: RegimeContext, name: str):
    if name == "period":
        return jnp.int32
    g = regime.grids.get(name)
    if g is not None and np.issubdtype(np.asarray(g).dtype, np.integer):
        return jnp.int32
    return jnp.float64


# --------------------------------------------------------------------------- lowering


def lower(
    ctx: ModelContext,
    regime_name: str,
    periods: tuple[int, ...],
    targets: tuple[str, ...],
    *,
    opaque: tuple[str, ...] = (),
    semiring: Semiring = MAX_PLUS,
    split_reads: bool = True,
) -> BellmanIR:
    """Lower one regime and period group to the (unrewritten) Bellman IR."""
    with P.runtime(ctx.flat):
        return _lower(
            ctx,
            regime_name,
            periods,
            targets,
            opaque=opaque,
            semiring=semiring,
            split_reads=split_reads,
        )


def _lower(
    ctx: ModelContext,
    regime_name: str,
    periods: tuple[int, ...],
    targets: tuple[str, ...],
    *,
    opaque: tuple[str, ...] = (),
    semiring: Semiring = MAX_PLUS,
    split_reads: bool = True,
) -> BellmanIR:
    """Lower one regime and period group to the (unrewritten) Bellman IR.

    `split_reads` (the rule of that name): off-grid continuation reads become one
    deterministic draw per interpolated axis, read one axis at a time; otherwise all
    interpolated axes of a target are read jointly, in one call, as GridSearch does.
    """
    regime = ctx.regimes[regime_name]
    if regime.problem:
        raise NotRepresentable(f"{regime_name}: {regime.problem}")
    reason = unsupported(regime.user)
    if reason:
        raise NotRepresentable(f"{regime_name}: {reason}")
    if regime.internal.solution.continuation_spec is not None:
        raise NotRepresentable(
            f"{regime_name}: publishes a continuation payload (read by a "
            "participation check); the IR publishes values only"
        )
    for t in targets:
        if ctx.regimes[t].internal.solution.continuation_spec is not None:
            raise NotRepresentable(f"{regime_name}: reads {t}'s continuation payload")
    plan = _current_plan(regime, periods[0])
    if plan is not None and ctx.model._shock_timing.get(regime_name, ((), ()))[1]:
        raise NotRepresentable(
            f"{regime_name}: post-decision shocks are not lowered yet"
        )
    fed = frozenset(plan.physical_names) if plan is not None else frozenset()
    # lotteries of each target's block: their realized node is read by name
    # (`next_health`, a post-decision shock `next_xi`, a joint transition `match`)
    sol = regime.internal.solution
    lotteries = {
        tg: [
            law
            for law in sol.transitions.get(tg, {})
            if f"weight_{tg}__{law}" in sol.functions
        ]
        for tg in targets
    }
    fed_inner = frozenset(x for xs in lotteries.values() for x in xs)
    funcs = regime_functions(regime, ctx, targets, periods[0], fed=fed | fed_inner)
    for target, p in ctx.transitions.get(regime_name, {}).items():
        if target in targets:
            funcs[f"P[{target}]"] = p
    variables = set(regime.state_names) | set(regime.action_names)
    dag_inputs = (
        variables
        | set(funcs)
        | {n.split(":")[-1] for n in funcs}
        | set(fed)
        | set(fed_inner)
    )
    bodies: dict[str, Facts] = {}
    out_dtypes: dict = {}  # DAG node -> dtype of its traced output
    for tg, laws in lotteries.items():  # a discrete target state's draw feeds its code
        for law in laws:
            g = ctx.regimes[tg].grids.get(law.removeprefix("next_"))
            if law.startswith("next_") and g is not None and _is_discrete(g):
                out_dtypes[law] = jnp.int32
    pending = dict(funcs)
    while pending:  # trace in DAG order, so every input gets its producer's dtype
        ready = [
            n
            for n, f in pending.items()
            if all(a not in pending or a == n for a in inspect.signature(f).parameters)
        ]
        if not ready:
            ready = list(
                pending
            )  # a cycle cannot happen in a valid DAG; trace the rest
        for name in ready:
            f = pending.pop(name)
            sig = inspect.signature(f).parameters
            dtypes = {a: out_dtypes.get(a, _dtype(regime, a)) for a in sig}
            bodies[name] = analyze(
                name,
                f,
                inputs=dag_inputs & set(sig),
                dtypes=dtypes,
                opaque=name in opaque,
            )
            outs = bodies[name].closed.out_avals
            if outs:
                out_dtypes[name] = outs[0].dtype

    cur = CURRENT_DRAW
    shock_scope = (
        ({cur} | (set(plan.state_inputs) & variables)) if plan is not None else set()
    )

    feeds: dict = {tg: {} for tg in targets}  # block -> fed name -> (draw, value fn)

    def scope(
        name: str, block: str | None = None, *, _declared=False
    ) -> tuple[str, ...]:
        """The variables a function reads: from its body's facts, through the DAG.

        `_declared`: from the declared arguments instead (the bound function's free
        arguments, so parameters are excluded), an upper bound of the facts' scope.
        """
        out: set = set()
        for d in bodies[name].signature if _declared else bodies[name].scope:
            if d in fed:
                out |= (
                    shock_scope  # a shock's value: its row and the states its law reads
                )
            elif block is not None and d in feeds.get(block, {}):
                out |= {feeds[block][d][0]} | set(feeds[block][d][2])
            elif d in fed_inner:
                continue  # read inside a block only
            else:
                out |= (
                    set(scope(d, block, _declared=_declared))
                    if d in bodies and d != name
                    else ({d} & variables)
                )
        return tuple(out)

    def declared(name: str, block: str | None = None) -> tuple[str, ...]:
        return scope(name, block, _declared=True)

    vars_: dict[str, Var] = {}
    grids = ctx.grids_at(regime_name, periods[0])
    for s in regime.state_names:
        vars_[s] = Var(s, "state", grids[s], _is_discrete(grids[s]))
    for a in regime.action_names:
        vars_[a] = Var(a, "action", grids[a], _is_discrete(grids[a]))
    full = tuple(regime.state_names) + tuple(regime.action_names)
    realise = None
    if plan is not None:
        n_rows = int(np.shape(plan.indices)[0])
        vars_[cur] = Var(
            cur,
            "draw",
            np.arange(n_rows),
            True,
            law="current-period shocks " + ", ".join(sorted(plan.physical_names)),
        )
        full = full + (cur,)
        realise = _realiser(plan, ctx, vars_)

    def composed(target_name: str, extra: dict | None = None, block: str | None = None):
        fns = {
            k: v
            for k, v in funcs.items()
            if not k.startswith(("constraint:", "P[", "weight_")) and "@" not in k
        }
        fns.update(extra or {})
        if target_name in funcs and target_name not in fns:
            fns[target_name] = funcs[target_name]
        c = dags.concatenate_functions(functions=fns, targets=target_name)
        args = list(inspect.signature(c).parameters)

        ages = ctx.ages

        def fn(values, period):
            kw = {}
            for a in args:
                if a == "period":
                    kw[a] = period
                elif a == "age":
                    kw[a] = ages[period]
                elif (
                    a in fed
                ):  # a current shock's value at this row (pylcm's realisation)
                    physical, _ = realise(values, period)
                    kw[a] = physical[a]
                elif block is not None and a in feeds.get(block, {}):
                    kw[a] = feeds[block][a][1](values, period)  # the block draw's node
                else:
                    # an argument outside the factor's exact scope does not change its
                    # value; any node serves, as a JAX array (pylcm type-checks arguments)
                    kw[a] = (
                        values[a]
                        if a in values
                        else jnp.asarray(vars_[a].values[0] if a in vars_ else 0)
                    )
            return c(**kw)

        return fn

    factors: list[Factor] = []
    ir = BellmanIR(
        regime_name,
        periods,
        vars_,
        factors,
        tuple(regime.state_names),
        tuple(regime.action_names),
        {},
        semiring,
        bodies,
    )
    ir.hooks = {
        "compose": composed,
        "scope": scope,
        "declared": declared,
        "funcs": funcs,
        "variables": variables,
    }
    if getattr(regime.user, "taste_shocks", None) is not None:
        # EV1 taste shocks on the discrete actions: max over the continuous actions,
        # then pylcm's smoothed max with the runtime scale over the discrete ones
        lse = log_sum_exp_param(regime_name, "taste_shocks__scale")
        discrete = [a for a in regime.action_names if _is_discrete(grids[a])]
        ir.action_semiring = dict.fromkeys(discrete, lse)
        ir.eliminate_first = tuple(a for a in regime.action_names if a not in discrete)

    # utility: one term over the full product (the additive split is a rule). A regime
    # names its member's utility `utility` (member "self") or `utility_<member>`
    from _lcm.solution.contract import one_member_utility_name

    util = one_member_utility_name(members=tuple(regime.user.members))
    ir.hooks["utility"] = util
    factors.append(
        Factor(
            "u0",
            "term",
            util,
            full,
            fn=composed(util),
            facts=tuple(bodies[util].describe()),
            bodies=(util,),
        )
    )
    ir.exact_scopes = {"u0": scope(util)}
    ir.declared_scopes = {"u0": declared(util)}
    for i, name in enumerate(n for n in funcs if n.startswith("constraint:")):
        fid = f"c{i}"
        factors.append(
            Factor(
                fid,
                "mask",
                name.split(":")[1],
                full,
                fn=composed(name, {name: funcs[name]}),
                facts=tuple(bodies[name].describe()),
                bodies=(name,),
            )
        )
        ir.exact_scopes[fid] = scope(name)
        ir.declared_scopes[fid] = declared(name)

    if plan is not None:
        # the current shocks' weights: pylcm's factors, multiplied across groups
        ws = tuple(sorted(set(plan.state_inputs) & variables))
        factors.append(
            Factor(
                "o0",
                "outer_weight",
                "current-period shocks",
                ws,
                out_var=cur,
                fn=lambda values, period: realise(values, period)[1],
            )
        )
        ir.exact_scopes["o0"] = ws
        ir.declared_scopes["o0"] = ws
        ir.outer = (cur,)

    agg, ce = (None, None) if regime.terminal else aggregation(ctx, regime_name)
    if agg is not None:
        if plan is not None or getattr(regime.user, "taste_shocks", None) is not None:
            raise NotRepresentable(
                f"{regime_name}: a nonlinear aggregator or certainty equivalent with "
                "current shocks or taste shocks is not lowered yet"
            )
        if not targets:
            raise NotRepresentable(
                f"{regime_name}: a nonlinear aggregator in a period without targets"
            )
        if ce is not None and split_reads:
            raise NotRepresentable(
                f"{regime_name}: a nonlinear certainty equivalent reads V' at every "
                "node jointly (split_reads refused)"
            )

    if regime.terminal or not targets:
        if not regime.terminal:
            ir.notes.append(
                "no target regime in the next period: V = max over the flow"
            )
        return ir

    disc = "discount_factor"
    if agg is not None:
        # W(utility, CE, args): every argument besides utility and CE is a regime
        # function (a factor over its scope) or a parameter, qualified under the
        # aggregator's name as pylcm processes it (`koopmans_aggregator__<arg>`)
        args = {}
        names = sorted(set(inspect.signature(agg).parameters) - {"utility", "CE"})
        for i, name in enumerate(names):
            if name in funcs:
                fid = f"k{i}"
                factors.append(
                    Factor(
                        fid,
                        "agg_arg",
                        name,
                        full,
                        fn=composed(name),
                        facts=tuple(bodies[name].describe()),
                        bodies=(name,),
                    )
                )
                ir.exact_scopes[fid] = scope(name)
                ir.declared_scopes[fid] = declared(name)
                args[name] = ("factor", fid)
                continue
            key = next(
                (
                    k
                    for k in (name, f"koopmans_aggregator__{name}")
                    if k in regime.params
                ),
                None,
            )
            if key is None:
                raise NotRepresentable(
                    f"{regime_name}: aggregator argument {name!r} is neither a "
                    "function nor a parameter"
                )
            args[name] = ("param", (regime_name, key))
        ir.aggregator = {"fn": agg, "args": args}
        if ce is not None:
            ir.lottery = {
                "ce": ce,
                "params": {a: (regime_name, k) for a, k in ce.flat_param_names.items()},
            }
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
    elif disc in funcs:
        factors.append(
            Factor(
                "b0",
                "discount",
                disc,
                full,
                fn=composed(disc),
                facts=tuple(bodies[disc].describe()),
                bodies=(disc,),
            )
        )
        ir.exact_scopes["b0"] = scope(disc)
        ir.declared_scopes["b0"] = declared(disc)
    else:
        # beta as a parameter of pylcm's default (Koopmans) aggregator
        keys = [
            k
            for k in regime.params
            if k.endswith("__discount_factor")
            and k.split("__")[0] in ("koopmans_aggregator", "H")
        ]
        if len(keys) != 1:
            msg = (
                f"{regime_name}: only W = utility + discount_factor * E[V'] is supported "
                "(no discount_factor function or aggregator parameter found)"
            )
            raise NotRepresentable(msg)
        factors.append(
            Factor(
                "b0",
                "discount",
                keys[0],
                full,
                fn=lambda values, period, _k=keys[0], _r=regime_name: P.get(_r, _k),
            )
        )
        ir.exact_scopes["b0"] = ()
        ir.declared_scopes["b0"] = ()

    n_w = 0
    for target in targets:
        tctx = ctx.regimes[target]
        draws = []
        read_axes = []
        subst_notes = []
        coords: list = []  # joint read: (V' axis, coordinate fn, its scope, pinned, law)
        coords_declared: list = []  # declared scope of each joint-read coordinate
        tgrids = ctx.grids_at(target, periods[0] + 1)
        # every lottery's draw, and the node value it feeds to the functions reading it
        for law in lotteries[target]:
            ts = law.removeprefix("next_") if law.startswith("next_") else None
            is_state = ts in tctx.state_names
            wname = f"weight_{target}__{law}"
            n_nodes = int(bodies[wname].closed.out_avals[0].shape[-1])
            d = f"{ts if is_state else law}'@{target}"
            support = f"support_{law}@{target}"
            if support in funcs:
                avals = bodies[support].closed.out_avals
                if len(avals) != 1 or len(avals[0].shape) != 1:
                    raise NotRepresentable(
                        f"{regime_name}: lottery {law!r} toward {target} "
                        "feeds a structured node; not lowered yet"
                    )
                sfn = composed(support, {support: funcs[support]})
                sscope = tuple(scope(support, target))

                def value(values, period, _f=sfn, _d=d):
                    return jax.tree.map(
                        lambda leaf: jnp.asarray(leaf)[values[_d]], _f(values, period)
                    )
            elif is_state:
                sscope = ()

                # the draw's grid is the target grid, so the program feeds it the node
                # value itself (on a discrete grid the code, which is also the index)
                def value(values, period, _d=d):
                    return values[_d]
            else:
                raise NotRepresentable(
                    f"{regime_name}: lottery {law!r} toward {target} "
                    "has no support function"
                )
            feeds[target][law] = (d, value, sscope)
            vars_[d] = Var(
                d,
                "draw",
                tgrids[ts] if is_state else np.arange(n_nodes),
                (is_state and _is_discrete(tgrids[ts])) or not is_state,
                target=target,
                law=law,
            )
        for law in lotteries[target]:
            d = feeds[target][law][0]
            if d.split("'@")[0] in tctx.state_names:
                continue  # a target state's draw: built in the loop below
            wname = f"weight_{target}__{law}"
            fid = f"w{n_w}"
            factors.append(
                Factor(
                    fid,
                    "weight",
                    f"{wname} -> {d}",
                    full,
                    out_var=d,
                    fn=composed(wname, {wname: funcs[wname]}, block=target),
                    block=target,
                    bodies=(wname,),
                    facts=tuple(bodies[wname].describe()),
                )
            )
            ir.exact_scopes[fid] = scope(wname, target)
            ir.declared_scopes[fid] = declared(wname, target)
            n_w += 1
            draws.append(d)
        for ts in tctx.state_names:
            tgrid = tgrids[ts]
            wname = f"weight_{target}__next_{ts}"
            name = f"next_{ts}@{target}"
            if wname in funcs:
                # a draw: pylcm's own weight function (processes and stochastic laws)
                d = f"{ts}'@{target}"
                vars_[d] = Var(
                    d,
                    "draw",
                    tgrid,
                    _is_discrete(tgrid),
                    target=target,
                    law=wname.split("__", 1)[1],
                )
                fid = f"w{n_w}"
                rows = getattr(funcs[wname], "edge_rows", None)
                extend = None
                if rows is not None:
                    # pylcm extends the continuation beyond the process's outer
                    # nodes with the neighbour row and the distance (`EdgeRows`)
                    nb, dist = f"edge_neighbour__{wname}", f"edge_distance__{wname}"
                    extend = (
                        composed(nb, {nb: rows.neighbour}, block=target),
                        composed(dist, {dist: rows.distance}, block=target),
                        bool(rows.in_solve),
                    )
                factors.append(
                    Factor(
                        fid,
                        "weight",
                        f"{wname} -> {d}",
                        full,
                        out_var=d,
                        fn=composed(wname, {wname: funcs[wname]}, block=target),
                        block=target,
                        facts=tuple(bodies[wname].describe()),
                        bodies=(wname,),
                        extend=extend,
                    )
                )
                ir.exact_scopes[fid] = scope(wname, target)
                ir.declared_scopes[fid] = declared(wname, target)
                n_w += 1
                draws.append(d)
                read_axes.append(d)
            elif name in funcs:
                origin = bodies[name].origin
                if (
                    origin is not None
                    and origin in vars_
                    and np.array_equal(np.asarray(grids[origin]), np.asarray(tgrid))
                ):
                    # identity law onto the same grid: a substitution, no read weights
                    read_axes.append(origin)
                    if origin != ts:
                        subst_notes.append(f"{ts}'={origin}")
                else:
                    # off-grid law: read V' at the law's value with pylcm's own
                    # interpolation (`map_coordinates`, linear with extrapolation on
                    # continuous grids, the node itself on discrete ones)
                    tgrid_obj = ctx.grid_object_at(target, ts, periods[0] + 1)
                    kind = "node" if _is_discrete(tgrid) else "linear interpolation"
                    coord = _coordinate(
                        composed(name, {name: funcs[name]}, block=target),
                        tgrid_obj,
                        np.asarray(tgrid),
                        _runtime_points(ctx, target, ts, tgrid_obj),
                    )
                    if split_reads:
                        d = f"{ts}'@{target}"
                        vars_[d] = Var(
                            d,
                            "draw",
                            tgrid,
                            _is_discrete(tgrid),
                            target=target,
                            law=f"next_{ts} ({kind})",
                        )
                        fid = f"w{n_w}"
                        factors.append(
                            Factor(
                                fid,
                                "weight",
                                f"next_{ts} -> {d} ({kind})",
                                full,
                                out_var=d,
                                fn=coord,
                                block=target,
                                interp=True,
                                bodies=(name,),
                                pinned=_is_discrete(tgrid),
                                facts=tuple(bodies[name].describe()),
                            )
                        )
                        ir.exact_scopes[fid] = scope(name, target)
                        ir.declared_scopes[fid] = declared(name, target)
                        n_w += 1
                        draws.append(d)
                        read_axes.append(d)
                    else:
                        coords.append(
                            (
                                len(read_axes),
                                coord,
                                ir.order(scope(name, target)),
                                _is_discrete(tgrid),
                                f"next_{ts}",
                            )
                        )
                        coords_declared.append(set(declared(name, target)))
                        read_axes.append(f"{ts}'=@next_{ts}")
            else:
                raise NotRepresentable(
                    f"{target}.{ts}: no law of motion in {regime_name}"
                )
        ir.blocks[target] = tuple(draws)
        factors.append(
            Factor(
                f"p{len(ir.blocks) - 1}",
                "regime_weight",
                f"P[{target}]",
                full,
                fn=composed(f"P[{target}]", {f"P[{target}]": funcs[f"P[{target}]"]}),
                block=target,
                bodies=(f"P[{target}]",),
            )
        )
        ir.exact_scopes[f"p{len(ir.blocks) - 1}"] = scope(f"P[{target}]")
        ir.declared_scopes[f"p{len(ir.blocks) - 1}"] = declared(f"P[{target}]")
        vid = f"v{len(ir.blocks) - 1}"
        plain = tuple(
            a
            for a in read_axes
            if not a.startswith(tuple(f"{s}'=@" for s in tctx.state_names))
        )
        notes = list(subst_notes) + [
            f"{a.split('=@')[0]} at {a.split('=@')[1]}" for a in read_axes if "=@" in a
        ]
        if coords:
            law_scope = set().union(*(set(c[2]) for c in coords))
            rscope = ir.order(set(plain) | set(full))
            ir.exact_scopes[vid] = ir.order(set(plain) | law_scope)
            ir.declared_scopes[vid] = ir.order(set(plain).union(*coords_declared))
        else:
            rscope = tuple(read_axes)
        factors.append(
            Factor(
                vid,
                "read",
                f"V'[{target}]" + (f"  ({', '.join(notes)})" if notes else ""),
                rscope,
                block=target,
                read_axes=tuple(read_axes),
                coords=tuple(coords),
                facts=("ordinary reader",)
                + (("joint interpolated read",) if coords else ()),
            )
        )
    for name, fa in bodies.items():
        if fa.unsupported:
            ir.notes.append(
                f"{name}: no transfer rule for {sorted(fa.unsupported)}; "
                "dependence only"
            )
    return ir


def _coordinate(law, grid_obj, nodes, runtime_points=None):
    """The generalized coordinate of `law(...)` on the target grid, as GridSearch reads.

    Continuous grids use the grid's own `get_coordinate` (pylcm's coordinate
    functions); a discrete grid's coordinate is the position of the code.
    `runtime_points`: (regime, flat key) of the target grid's points when they come from
    the parameters (`IrregSpacedGrid(n_points=...)`); the coordinate then reads them
    when the program runs, as pylcm does, instead of baking them in.
    """
    from _lcm.grids import coordinates as grid_coordinates

    from . import params as P

    discrete = _is_discrete(nodes)
    codes = jnp.asarray(nodes)

    clip = getattr(grid_obj, "off_grid", "extrapolate") in ("clip_lookup", "clip_state")
    points = jnp.asarray(grid_obj.to_jax()) if clip and runtime_points is None else None

    def coordinate(values, period):
        x = law(values, period)
        if discrete:
            return jnp.argmax(codes == x).astype(jnp.float64)
        if runtime_points is not None:
            pts = jnp.asarray(P.get(*runtime_points))
            if clip:
                x = _clip_grid_value(value=x, points=pts)
            return grid_coordinates.get_irreg_coordinate(value=x, points=pts)
        if clip:  # as GridSearch: clip the value to the grid before the coordinate
            x = _clip_grid_value(value=x, points=points)
        return grid_obj.get_coordinate(x)

    return coordinate


def _runtime_points(ctx, target: str, state: str, grid_obj):
    """(regime, flat key) of a target grid's points supplied at run time, or None."""
    if type(grid_obj).__name__ != "IrregSpacedGrid" or grid_obj.points is not None:
        return None
    key = f"{state}__points"
    if key in ctx.regimes[target].params:
        return (target, key)
    msg = (
        f"{target}.{state}: grid points come from the parameters, but no {key!r} found"
    )
    raise NotRepresentable(msg)


CURRENT_DRAW = "shocks~"


def _current_plan(regime: RegimeContext, period: int):
    plans = getattr(regime.internal.solution, "current_iid_plans", None) or {}
    return plans.get(period)


def _realiser(plan, ctx, vars_):
    """pylcm's realisation of the current shocks at one row of their joint support.

    Returns (physical value of every shock, weight of the row): `plan.realise_nodes`
    with the group parameters from the flat parameters, the plan's node banks and rows.
    """

    def realise(values, period):
        agent = P.realised_shocks()
        if agent is not None:
            # a decision at an agent's realised shocks (simulation): those values,
            # the one row of a known outcome
            return {k: agent[k] for k in plan.physical_names}, jnp.asarray(1.0)
        arguments = {
            s: values.get(s, vars_[s].values[0] if s in vars_ else 0)
            for s in plan.state_inputs
        }
        arguments.update(period=period, age=ctx.ages[period])
        group_params = {
            g: {k: P.get(g, k) for k in ctx.flat.get(g, {})}
            for g, _, _ in plan.bindings
        }
        physical, factors, _ = plan.realise_nodes(
            arguments=arguments,
            group_params=group_params,
            node_operands=plan.node_operands,
            indices=plan.indices,
        )
        row = values.get(CURRENT_DRAW, 0)
        return (
            {k: jnp.asarray(v)[row] for k, v in physical.items()},
            jnp.prod(jnp.asarray(factors), axis=0),
        )

    return realise


def _is_discrete(grid) -> bool:
    return bool(np.issubdtype(np.asarray(grid).dtype, np.integer))
