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

import functools
import inspect
import types
from dataclasses import dataclass, field

import dags
import jax.numpy as jnp
import numpy as np

from _lcm.processes.iid import _IIDProcess
from _lcm.regime_building.processing import _get_weights_func_for_process
from lcm import StochasticTransition

from . import params as P
from .facts import Facts, analyze
from .ir import MAX_PLUS, BellmanIR, Factor, Semiring, Var


class NotRepresentable(Exception):
    """The regime contains a construct the IR cannot represent."""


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
    process_probs: dict = field(default_factory=dict)  # process state -> transition matrix
    process_tables: dict = field(default_factory=dict)  # state -> fn() under runtime params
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
        for target in self.transitions.get(regime, {}):
            if period + 1 in self.regimes[target].active_periods:
                out.append(target)
        return tuple(out)

    def period_groups(self, regime: str) -> list[tuple[tuple[int, ...], tuple[str, ...]]]:
        groups: dict = {}
        for p in self.regimes[regime].active_periods:
            groups.setdefault(self.targets(regime, p), []).append(p)
        return [(tuple(ps), t) for t, ps in groups.items()]


def model_context(model, params) -> ModelContext:
    flat, _ = model._prepare_call(params=params, runtime_checks=False,
                                  use_categorical_codes=False)
    regimes = {}
    transitions = {}
    for name, internal in model._regimes.items():
        user = model._user_regimes[name]
        sas = internal.solution.state_action_space(regime_params=flat[name])
        variables = internal.solution._variables
        grids = {**{k: np.asarray(v) for k, v in sas.states.items()},
                 **{k: np.asarray(v) for k, v in sas.actions.items()}}
        process_probs = {}
        process_tables = {}
        problem = None
        for s, proc in user.states.items():
            if not hasattr(proc, "compute_transition_probs"):
                continue
            # processes may take parameters at runtime: resolve them from the flat params
            kw = {**dict(getattr(proc, "params", {}) or {}),
                  **{k.split("__", 1)[1]: v for k, v in flat[name].items()
                     if k.startswith(f"{s}__")}}
            try:
                process_probs[s] = np.asarray(proc.compute_transition_probs(**kw))
                process_tables[s] = _process_table(proc, name, s, flat[name])
            except Exception as e:  # noqa: BLE001 - reported as the fallback's reason
                problem = f"process {s!r} cannot be resolved by the front end ({e})"
        regimes[name] = RegimeContext(
            name=name, user=user, internal=internal, params=dict(flat[name]),
            fixed=dict(internal.resolved_fixed_params),
            state_names=tuple(variables.state_names),
            action_names=tuple(variables.action_names), grids=grids,
            active_periods=tuple(internal.active_periods), terminal=bool(internal.terminal),
            process_probs=process_probs, process_tables=process_tables, problem=problem)
        if not internal.terminal:
            edges = dict(flat.get("edges", {}).get(name, {}))
            try:
                with P.runtime(flat):
                    transitions[name] = _regime_transition_functions(internal, edges, grids,
                                                                     name)
            except Exception as e:  # noqa: BLE001 - reported as the fallback's reason
                regimes[name].problem = f"regime transition cannot be lowered ({e})"
                transitions[name] = {}
    n_periods = 1 + max(p for r in regimes.values() for p in r.active_periods)
    return ModelContext(regimes=regimes, n_periods=n_periods, transitions=transitions,
                        ages=jnp.asarray(np.asarray(model._time.values)), model=model,
                        flat=flat)


def _regime_transition_functions(internal, edge_params: dict, grids: dict, name: str) -> dict:
    fn = internal.solution.compute_regime_transition_probs
    sig = list(inspect.signature(fn).parameters)
    fixed = internal.resolved_fixed_params
    consts = {a: fixed[a] for a in sig if a in fixed}
    runtime = [a for a in sig if a not in fixed and a in edge_params]
    free = [a for a in sig if a not in consts and a not in runtime]

    def bound(**kw):
        return fn(**consts, **{a: P.get(f"edges/{name}", a) for a in runtime}, **kw)

    probe = bound(**{a: jnp.asarray(grids[a][0]) if a in grids else jnp.asarray(0, jnp.int32)
                     for a in free})
    out = {}
    for target in probe:
        def p(*, _t=target, **kw):
            return bound(**kw)[_t]
        p.__signature__ = inspect.Signature(
            [inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY) for a in free])
        p.__name__ = f"P[{target}]"
        out[target] = p
    return out


# --------------------------------------------------------------------------- whitelist

# Regime fields the IR understands. Every other field must hold its default; a regime
# that uses one is lowered by the fallback (GridSearch's own period core) instead.
_DEFAULT_FIELDS = {
    "joint_transitions": "joint transitions",
    "derived_categoricals": "derived categoricals",
    "taste_shocks": "EV1 taste shocks",
    "koopmans_aggregator": "a custom Koopmans aggregator",
    "certainty_equivalent": "a certainty equivalent",
    "shocks": "current-period shocks (ShockGroup)",
    "exit": "an exit",
    "problem": "a problem declaration",
    "stakeholders": "stakeholders (collective regime)",
    "pareto_objective": "a Pareto objective",
    "value_constraints": "value-dependent constraints",
    "same_period_refs": "same-period references",
}


# building blocks lowered natively (see coverage.REGISTRY); anything else -> fallback
_NATIVE_GRIDS = {
    "DiscreteGrid", "LinSpacedGrid", "LogSpacedGrid", "IrregSpacedGrid",
    "PiecewiseLinSpacedGrid", "PiecewiseLogSpacedGrid", "RouwenhorstAR1Process",
    "TauchenAR1Process", "TauchenNormalMixtureAR1Process", "UniformIIDProcess",
    "NormalIIDProcess", "LogNormalIIDProcess", "NormalMixtureIIDProcess",
}
_NATIVE_LAWS = {"StochasticTransition", "DeterministicTransition", "_IdentityTransition"}
_PLAIN_FUNCTIONS = (types.FunctionType, functools.partial)


def unsupported(user) -> str | None:
    """Why the IR cannot represent a user regime, or None (a whitelist, not a blacklist)."""
    from lcm.solvers import GridSearch  # noqa: PLC0415

    if type(user).__name__ != "Regime":
        return f"is a {type(user).__name__}, not a plain Regime"
    if not isinstance(user.solver, GridSearch):
        return f"uses solver {type(user.solver).__name__}"
    from lcm import LinearExpectation  # noqa: PLC0415
    from lcm.koopmans_aggregation import LinearAggregator  # noqa: PLC0415

    # W = utility + discount_factor * E[V'] is the one aggregator the IR models
    linear = {"koopmans_aggregator": LinearAggregator, "certainty_equivalent": LinearExpectation}
    for name, what in _DEFAULT_FIELDS.items():
        value = getattr(user, name, None)
        if name in linear and type(value) is linear[name]:
            continue
        if value not in (None, (), {}) and not (hasattr(value, "__len__") and len(value) == 0):
            shown = type(value).__name__ if name in linear else what
            return f"declares {what} ({shown}); the IR has no factor for it yet" if (
                name in linear) else f"declares {what}; the IR has no factor for it yet"
    for name, grid in {**user.states, **user.actions}.items():
        if type(grid).__name__ not in _NATIVE_GRIDS:
            return f"{name!r} is a {type(grid).__name__}"
        if getattr(grid, "state_conditioned", None) is not None:
            return f"process {name!r} is state-conditioned (StateConditioned)"
        if getattr(grid, "off_grid", "extrapolate") != "extrapolate":
            return f"{name!r} declares off_grid={grid.off_grid!r}; reads extrapolate"
    for name, law in user.state_transitions.items():
        if not (isinstance(law, _PLAIN_FUNCTIONS) or type(law).__name__ in _NATIVE_LAWS):
            return f"law of motion of {name!r} is a {type(law).__name__}"
    for name, f in {**user.functions, **user.constraints}.items():
        if not isinstance(f, _PLAIN_FUNCTIONS):
            return f"function {name!r} is a {type(f).__name__}"
    return None


# --------------------------------------------------------------------------- binding


def _bind(fn, *, fname: str, regime: RegimeContext, dag_names: set) -> object:
    """Bind a function's parameters; keep variables, DAG nodes and `period` free.

    Runtime parameters are read from the flat parameters current when the function is
    traced (`params.runtime`), so they are inputs of the compiled program; fixed params
    are constants, as GridSearch binds them.
    """
    sig = list(inspect.signature(fn).parameters)
    variables = set(regime.state_names) | set(regime.action_names)
    consts, runtime = {}, {}
    for a in sig:
        if a in variables or a in dag_names or a in ("period", "age"):
            continue
        for key in (f"{fname}__{a}", f"{regime.name}__{fname}__{a}", a):
            if key in regime.params:
                runtime[a] = key
                break
            if key in regime.fixed:
                consts[a] = jnp.asarray(regime.fixed[key])
                break
        else:
            msg = f"{regime.name}: no parameter value for argument {a!r} of {fname!r}"
            raise NotRepresentable(msg)
    free = [a for a in sig if a not in consts and a not in runtime]
    name = regime.name

    def bound_fn(**kw):
        return fn(**consts, **{a: P.get(name, k) for a, k in runtime.items()}, **kw)

    bound_fn.__signature__ = inspect.Signature(
        [inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY) for a in free])
    bound_fn.__name__ = fname
    return bound_fn


def _process_table(proc, regime: str, state: str, flat_regime) -> object:
    """The transition matrix of a process, computed from its runtime parameters."""
    static = dict(getattr(proc, "params", {}) or {})
    keys = [k for k in flat_regime if k.startswith(f"{state}__")]

    def table():
        kw = {**static, **{k.split("__", 1)[1]: P.get(regime, k) for k in keys}}
        return proc.compute_transition_probs(**kw)

    return table


def regime_functions(regime: RegimeContext) -> dict:
    """All functions of a regime, parameters bound, keyed as in the DAG."""
    user = regime.user
    raw = dict(user.functions)
    raw.update({f"constraint:{k}": v for k, v in user.constraints.items()})
    for state, law in user.state_transitions.items():
        raw[f"next_{state}"] = law.func if type(law).__name__ in (
            "StochasticTransition", "DeterministicTransition") else law
    dag_names = {k for k in user.functions}
    return {k: _bind(f, fname=k.split(":")[-1], regime=regime, dag_names=dag_names)
            for k, f in raw.items()}


def _dtype(regime: RegimeContext, name: str):
    if name == "period":
        return jnp.int32
    g = regime.grids.get(name)
    if g is not None and np.issubdtype(np.asarray(g).dtype, np.integer):
        return jnp.int32
    return jnp.float64


# --------------------------------------------------------------------------- lowering


def lower(ctx: ModelContext, regime_name: str, periods: tuple[int, ...],
          targets: tuple[str, ...], *, opaque: tuple[str, ...] = (),
          semiring: Semiring = MAX_PLUS, split_reads: bool = True) -> BellmanIR:
    """Lower one regime and period group to the (unrewritten) Bellman IR."""
    with P.runtime(ctx.flat):
        return _lower(ctx, regime_name, periods, targets, opaque=opaque, semiring=semiring,
                      split_reads=split_reads)


def _lower(ctx: ModelContext, regime_name: str, periods: tuple[int, ...],
           targets: tuple[str, ...], *, opaque: tuple[str, ...] = (),
           semiring: Semiring = MAX_PLUS, split_reads: bool = True) -> BellmanIR:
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
        raise NotRepresentable(f"{regime_name}: publishes a continuation payload (read by a "
                               "participation check); the IR publishes values only")
    for t in targets:
        if ctx.regimes[t].internal.solution.continuation_spec is not None:
            raise NotRepresentable(f"{regime_name}: reads {t}'s continuation payload")
    funcs = regime_functions(regime)
    for target, p in ctx.transitions.get(regime_name, {}).items():
        if target in targets:
            funcs[f"P[{target}]"] = p
    variables = set(regime.state_names) | set(regime.action_names)
    dag_inputs = variables | set(funcs) | {n.split(":")[-1] for n in funcs}
    bodies: dict[str, Facts] = {}
    out_dtypes: dict = {}  # DAG node -> dtype of its traced output
    pending = dict(funcs)
    while pending:  # trace in DAG order, so every input gets its producer's dtype
        ready = [n for n, f in pending.items()
                 if all(a not in pending or a == n for a in inspect.signature(f).parameters)]
        if not ready:
            ready = list(pending)  # a cycle cannot happen in a valid DAG; trace the rest
        for name in ready:
            f = pending.pop(name)
            sig = inspect.signature(f).parameters
            dtypes = {a: out_dtypes.get(a, _dtype(regime, a)) for a in sig}
            bodies[name] = analyze(name, f, inputs=dag_inputs & set(sig), dtypes=dtypes,
                                   opaque=name in opaque)
            outs = bodies[name].closed.out_avals
            if outs:
                out_dtypes[name] = outs[0].dtype

    def scope(name: str) -> tuple[str, ...]:
        out: set = set()
        for d in bodies[name].scope:
            out |= set(scope(d)) if d in bodies and d != name else ({d} & variables)
        return tuple(out)

    vars_: dict[str, Var] = {}
    for s in regime.state_names:
        vars_[s] = Var(s, "state", regime.grids[s], _is_discrete(regime.grids[s]))
    for a in regime.action_names:
        vars_[a] = Var(a, "action", regime.grids[a], _is_discrete(regime.grids[a]))
    full = tuple(regime.state_names) + tuple(regime.action_names)

    def composed(target_name: str, extra: dict | None = None):
        fns = {k: v for k, v in funcs.items() if not k.startswith(("constraint:", "next_", "P["))}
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
                else:
                    kw[a] = values.get(a, vars_[a].values[0] if a in vars_ else 0)
            return c(**kw)

        return fn

    factors: list[Factor] = []
    ir = BellmanIR(regime_name, periods, vars_, factors, tuple(regime.state_names),
                   tuple(regime.action_names), {}, semiring, bodies)
    ir.hooks = {"compose": composed, "scope": scope, "funcs": funcs, "variables": variables}

    # utility: one term over the full product (the additive split is a rule)
    util = "utility"
    factors.append(Factor("u0", "term", util, full, fn=composed(util),
                          facts=tuple(bodies[util].describe()), bodies=(util,)))
    ir.exact_scopes = {"u0": scope(util)}
    for i, name in enumerate(n for n in funcs if n.startswith("constraint:")):
        fid = f"c{i}"
        factors.append(Factor(fid, "mask", name.split(":")[1], full,
                              fn=composed(name, {name: funcs[name]}),
                              facts=tuple(bodies[name].describe()), bodies=(name,)))
        ir.exact_scopes[fid] = scope(name)

    if regime.terminal or not targets:
        if not regime.terminal:
            ir.notes.append("no target regime in the next period: V = max over the flow")
        return ir

    disc = "discount_factor"
    if disc in funcs:
        factors.append(Factor("b0", "discount", disc, full, fn=composed(disc),
                              facts=tuple(bodies[disc].describe()), bodies=(disc,)))
        ir.exact_scopes["b0"] = scope(disc)
    else:
        # beta as a parameter of pylcm's default (Koopmans) aggregator
        keys = [k for k in regime.params if k.endswith("__discount_factor")
                and k.split("__")[0] in ("koopmans_aggregator", "H")]
        if len(keys) != 1:
            msg = (f"{regime_name}: only W = utility + discount_factor * E[V'] is supported "
                   "(no discount_factor function or aggregator parameter found)")
            raise NotRepresentable(msg)
        factors.append(Factor("b0", "discount", keys[0], full,
                              fn=lambda values, period, _k=keys[0], _r=regime_name:
                              P.get(_r, _k)))
        ir.exact_scopes["b0"] = ()

    n_w = 0
    for target in targets:
        tctx = ctx.regimes[target]
        draws = []
        read_axes = []
        subst_notes = []
        coords: list = []  # joint read: (V' axis, coordinate fn, its scope, pinned, law)
        for ts in tctx.state_names:
            tgrid = tctx.grids[ts]
            proc = tctx.user.states.get(ts) if tctx.user is not None else None
            law = regime.user.state_transitions.get(ts)
            if proc is not None and hasattr(proc, "get_transition_probs"):
                d = f"{ts}'@{target}"
                vars_[d] = Var(d, "draw", tgrid, _is_discrete(tgrid), target=target,
                               law=type(proc).__name__)
                # GridSearch's own row function: the law's row at the current value (the
                # tabulated row exactly at a node), Rouwenhorst rows blended between nodes
                weights = _get_weights_func_for_process(
                    name=ts, grid=proc, source_grid=regime.user.states.get(ts))
                wsig = [a for a in inspect.signature(weights).parameters if a != ts]
                if isinstance(proc, _IIDProcess):
                    scope_w = ()
                else:
                    if ts not in regime.state_names:
                        raise NotRepresentable(f"{target}.{ts}: process without a source state")
                    scope_w = (ts,)

                def wfn(values, period, _w=weights, _s=ts, _args=tuple(wsig), _t=target,
                        _r=regime_name, _iid=not scope_w):
                    kw = {a: P.get(_t if a in ctx.flat[_t] else _r, a) for a in _args}
                    return _w(**kw) if _iid else _w(**{_s: values[_s]}, **kw)

                factors.append(Factor(f"w{n_w}", "weight", f"{type(proc).__name__} -> {d}",
                                      scope_w, out_var=d, fn=wfn, block=target,
                                      facts=("iid: reads no state",) if not scope_w else ()))
                n_w += 1
                draws.append(d)
                read_axes.append(d)
            elif law is not None and isinstance(law, StochasticTransition):
                d = f"{ts}'@{target}"
                vars_[d] = Var(d, "draw", tgrid, _is_discrete(tgrid), target=target,
                               law=f"next_{ts}")
                name = f"next_{ts}"
                factors.append(Factor(f"w{n_w}", "weight", f"{name} -> {d}", full, out_var=d,
                                      fn=composed(name, {name: funcs[name]}), block=target,
                                      facts=tuple(bodies[name].describe()), bodies=(name,)))
                ir.exact_scopes[f"w{n_w}"] = scope(name)
                n_w += 1
                draws.append(d)
                read_axes.append(d)
            elif law is not None:
                name = f"next_{ts}"
                origin = bodies[name].origin
                if origin is not None and origin in vars_ and np.array_equal(
                        np.asarray(regime.grids[origin]), np.asarray(tgrid)):
                    # identity law onto the same grid: a substitution, no read weights
                    read_axes.append(origin)
                    if origin != ts:
                        subst_notes.append(f"{ts}'={origin}")
                else:
                    # off-grid law: read V' at the law's value with pylcm's own
                    # interpolation (`map_coordinates`, linear with extrapolation on
                    # continuous grids, the node itself on discrete ones)
                    tgrid_obj = tctx.user.states[ts]
                    kind = "node" if _is_discrete(tgrid) else "linear interpolation"
                    coord = _coordinate(composed(name, {name: funcs[name]}), tgrid_obj,
                                        np.asarray(tgrid))
                    if split_reads:
                        d = f"{ts}'@{target}"
                        vars_[d] = Var(d, "draw", tgrid, _is_discrete(tgrid), target=target,
                                       law=f"{name} ({kind})")
                        fid = f"w{n_w}"
                        factors.append(Factor(
                            fid, "weight", f"{name} -> {d} ({kind})", full, out_var=d,
                            fn=coord, block=target, interp=True, bodies=(name,),
                            pinned=_is_discrete(tgrid), facts=tuple(bodies[name].describe())))
                        ir.exact_scopes[fid] = scope(name)
                        n_w += 1
                        draws.append(d)
                        read_axes.append(d)
                    else:
                        coords.append((len(read_axes), coord, ir.order(scope(name)),
                                       _is_discrete(tgrid), name))
                        read_axes.append(f"{ts}'=@{name}")
            else:
                raise NotRepresentable(f"{target}.{ts}: no law of motion in {regime_name}")
        ir.blocks[target] = tuple(draws)
        factors.append(Factor(f"p{len(ir.blocks) - 1}", "regime_weight", f"P[{target}]",
                              full, fn=composed(f"P[{target}]", {f"P[{target}]": funcs[f"P[{target}]"]}),
                              block=target, bodies=(f"P[{target}]",)))
        ir.exact_scopes[f"p{len(ir.blocks) - 1}"] = scope(f"P[{target}]")
        vid = f"v{len(ir.blocks) - 1}"
        plain = tuple(a for a in read_axes if not a.startswith(tuple(
            f"{s}'=@" for s in tctx.state_names)))
        notes = list(subst_notes) + [f"{a.split('=@')[0]} at {a.split('=@')[1]}"
                                     for a in read_axes if "=@" in a]
        if coords:
            law_scope = set().union(*(set(c[2]) for c in coords))
            rscope = ir.order(set(plain) | set(full))
            ir.exact_scopes[vid] = ir.order(set(plain) | law_scope)
        else:
            rscope = tuple(read_axes)
        factors.append(Factor(vid, "read",
                              f"V'[{target}]" + (f"  ({', '.join(notes)})" if notes else ""),
                              rscope, block=target, read_axes=tuple(read_axes),
                              coords=tuple(coords),
                              facts=("ordinary reader",) + (
                                  ("joint interpolated read",) if coords else ())))
    for name, fa in bodies.items():
        if fa.unsupported:
            ir.notes.append(f"{name}: no transfer rule for {sorted(fa.unsupported)}; "
                            "dependence only")
    return ir


def _coordinate(law, grid_obj, nodes):
    """The generalized coordinate of `law(...)` on the target grid, as GridSearch reads.

    Continuous grids use the grid's own `get_coordinate` (pylcm's coordinate
    functions); a discrete grid's coordinate is the position of the code.
    """
    discrete = _is_discrete(nodes)
    codes = jnp.asarray(nodes)

    def coordinate(values, period):
        x = law(values, period)
        if discrete:
            return jnp.argmax(codes == x).astype(jnp.float64)
        return grid_obj.get_coordinate(x)

    return coordinate


def _is_discrete(grid) -> bool:
    return bool(np.issubdtype(np.asarray(grid).dtype, np.integer))
