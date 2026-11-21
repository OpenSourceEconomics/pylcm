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

import inspect
from dataclasses import dataclass, field

import dags
import jax.numpy as jnp
import numpy as np

from _lcm.processes.iid import _IIDProcess
from lcm import StochasticTransition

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


@dataclass
class ModelContext:
    regimes: dict[str, RegimeContext]
    n_periods: int
    transitions: dict = field(default_factory=dict)  # regime -> target -> fn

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
        sas = internal.solution._base_state_action_space
        variables = internal.solution._variables
        grids = {**{k: np.asarray(v) for k, v in sas.states.items()},
                 **{k: np.asarray(v) for k, v in sas.actions.items()}}
        regimes[name] = RegimeContext(
            name=name, user=user, internal=internal, params=dict(flat[name]),
            fixed=dict(internal.resolved_fixed_params),
            state_names=tuple(variables.state_names),
            action_names=tuple(variables.action_names), grids=grids,
            active_periods=tuple(internal.active_periods), terminal=bool(internal.terminal))
        if not internal.terminal:
            transitions[name] = _regime_transition_functions(internal)
    n_periods = 1 + max(p for r in regimes.values() for p in r.active_periods)
    return ModelContext(regimes=regimes, n_periods=n_periods, transitions=transitions)


def _regime_transition_functions(internal) -> dict:
    fn = internal.solution.compute_regime_transition_probs
    sig = list(inspect.signature(fn).parameters)
    fixed = internal.resolved_fixed_params
    bound = {a: fixed[a] for a in sig if a in fixed}
    free = [a for a in sig if a not in bound]
    probe = fn(**bound, **{a: jnp.asarray(0, jnp.int32) for a in free})
    out = {}
    for target in probe:
        def p(*, _t=target, **kw):
            return fn(**bound, **kw)[_t]
        p.__signature__ = inspect.Signature(
            [inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY) for a in free])
        p.__name__ = f"P[{target}]"
        out[target] = p
    return out


# --------------------------------------------------------------------------- binding


def _bind(fn, *, fname: str, regime: RegimeContext, dag_names: set) -> object:
    """Bind a function's parameters; keep variables, DAG nodes and `period` free."""
    sig = list(inspect.signature(fn).parameters)
    variables = set(regime.state_names) | set(regime.action_names)
    bound = {}
    for a in sig:
        if a in variables or a in dag_names or a in ("period", "age"):
            continue
        for key in (f"{fname}__{a}", f"{regime.name}__{fname}__{a}", a):
            src = regime.params if key in regime.params else regime.fixed
            if key in src:
                bound[a] = jnp.asarray(src[key])
                break
        else:
            msg = f"{regime.name}: no parameter value for argument {a!r} of {fname!r}"
            raise NotRepresentable(msg)
    free = [a for a in sig if a not in bound]

    def bound_fn(**kw):
        return fn(**bound, **kw)

    bound_fn.__signature__ = inspect.Signature(
        [inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY) for a in free])
    bound_fn.__name__ = fname
    return bound_fn


def regime_functions(regime: RegimeContext) -> dict:
    """All functions of a regime, parameters bound, keyed as in the DAG."""
    user = regime.user
    raw = dict(user.functions)
    raw.update({f"constraint:{k}": v for k, v in user.constraints.items()})
    for state, law in user.state_transitions.items():
        raw[f"next_{state}"] = law.func if isinstance(law, StochasticTransition) else law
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
          semiring: Semiring = MAX_PLUS) -> BellmanIR:
    """Lower one regime and period group to the (unrewritten) Bellman IR."""
    regime = ctx.regimes[regime_name]
    funcs = regime_functions(regime)
    for target, p in ctx.transitions.get(regime_name, {}).items():
        if target in targets:
            funcs[f"P[{target}]"] = p
    variables = set(regime.state_names) | set(regime.action_names)
    dag_inputs = variables | set(funcs) | {n.split(":")[-1] for n in funcs}
    bodies: dict[str, Facts] = {}
    for name, f in funcs.items():
        sig = inspect.signature(f).parameters
        dtypes = {a: _dtype(regime, a) for a in sig}
        bodies[name] = analyze(name, f, inputs=dag_inputs & set(sig), dtypes=dtypes,
                               opaque=name in opaque)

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

        def fn(values, period):
            kw = {a: (period if a == "period" else values.get(a, vars_[a].values[0] if a in vars_ else 0))
                  for a in args}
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
    if disc not in funcs:
        msg = f"{regime_name}: only the default aggregator with a discount_factor is supported"
        raise NotRepresentable(msg)
    factors.append(Factor("b0", "discount", disc, full, fn=composed(disc),
                          facts=tuple(bodies[disc].describe()), bodies=(disc,)))
    ir.exact_scopes["b0"] = scope(disc)

    n_w = 0
    for target in targets:
        tctx = ctx.regimes[target]
        draws = []
        read_axes = []
        subst_notes = []
        for ts in tctx.state_names:
            tgrid = tctx.grids[ts]
            proc = tctx.user.states.get(ts) if tctx.user is not None else None
            law = regime.user.state_transitions.get(ts)
            if proc is not None and hasattr(proc, "get_transition_probs"):
                d = f"{ts}'@{target}"
                vars_[d] = Var(d, "draw", tgrid, _is_discrete(tgrid), target=target,
                               law=type(proc).__name__)
                probs = np.asarray(proc.get_transition_probs())
                if isinstance(proc, _IIDProcess):
                    factors.append(Factor(f"w{n_w}", "weight", f"{type(proc).__name__} -> {d}",
                                          (), out_var=d, table=probs[0], block=target,
                                          facts=("iid: reads no state",)))
                else:
                    if ts not in regime.state_names:
                        raise NotRepresentable(f"{target}.{ts}: process without a source state")
                    factors.append(Factor(f"w{n_w}", "weight", f"{type(proc).__name__} -> {d}",
                                          (ts,), out_var=d, table=probs, block=target))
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
                if origin is None or origin not in vars_:
                    msg = (f"{regime_name} -> {target}: {name} is not an identity of a grid "
                           "variable; interpolated continuation reads are not supported")
                    raise NotRepresentable(msg)
                if not np.array_equal(np.asarray(regime.grids[origin]), np.asarray(tgrid)):
                    msg = f"{name} = {origin} does not land on {target}'s {ts} grid"
                    raise NotRepresentable(msg)
                read_axes.append(origin)
                if origin != ts:
                    subst_notes.append(f"{ts}'={origin}")
            else:
                raise NotRepresentable(f"{target}.{ts}: no law of motion in {regime_name}")
        ir.blocks[target] = tuple(draws)
        factors.append(Factor(f"p{len(ir.blocks) - 1}", "regime_weight", f"P[{target}]",
                              full, fn=composed(f"P[{target}]", {f"P[{target}]": funcs[f"P[{target}]"]}),
                              block=target, bodies=(f"P[{target}]",)))
        ir.exact_scopes[f"p{len(ir.blocks) - 1}"] = scope(f"P[{target}]")
        factors.append(Factor(f"v{len(ir.blocks) - 1}", "read",
                              f"V'[{target}]" + (f"  ({', '.join(subst_notes)} on grid)"
                                                 if subst_notes else ""),
                              tuple(read_axes), block=target, read_axes=tuple(read_axes),
                              facts=("ordinary reader",)))
    for name, fa in bodies.items():
        if fa.unsupported:
            ir.notes.append(f"{name}: no transfer rule for {sorted(fa.unsupported)}; "
                            "dependence only")
    return ir


def _is_discrete(grid) -> bool:
    return bool(np.issubdtype(np.asarray(grid).dtype, np.integer))
