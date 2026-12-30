"""Binding a regime's functions to the model: parameters, DAG inputs and edges.

`bind` resolves a function's arguments (variables, parameters, other DAG
functions); `regime_probabilities` and `regime_functions` read the regime's
transition probabilities and functions as the factors will call them.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import jax.numpy as jnp
import numpy as np
from dags import get_free_arguments

from _lcm.bellman_compiler.frontend.context import (
    Function,
    ModelContext,
    NotRepresentable,
)
from _lcm.bellman_compiler.ir.graph import (
    VarName,
)
from _lcm.bellman_compiler.ir.params import (
    FlatParamsView,
    ParamAddress,
    Parametrized,
    Params,
    addresses_of,
    joined,
)
from _lcm.params.mapping_leaf import MappingLeaf
from _lcm.typing import ArgumentTree, HostArray, ParamsLeaf, ReferenceName
from lcm.typing import (
    FloatND,
    FunctionName,
    ParameterName,
    RegimeName,
    ValueND,
)


@dataclass(frozen=True, kw_only=True)
class EdgeRows:
    """pylcm's extension of a process beyond its outer nodes, bound like its weight."""

    neighbour: Bound
    distance: Bound
    in_solve: bool


class Bound[Output: ArgumentTree = ArgumentTree]:
    """A finalized function with its parameters bound; variables and DAG nodes free.

    Runtime parameters are read from the `Params` the caller hands over, so they are
    inputs of the compiled program; fixed parameters are constants, as GridSearch
    binds them. The signature names the free arguments only.
    """

    def __init__(
        self,
        *,
        fn: Callable[..., Output],
        name: FunctionName,
        consts: frozendict[ParameterName, ParamsLeaf],
        runtime: frozendict[ParameterName, ParamAddress],
        free: tuple[ParameterName, ...],
        edge_rows: EdgeRows | None = None,
    ) -> None:
        self.fn = fn
        self.consts = consts
        self.runtime = runtime
        self.runtime_names: tuple[ParameterName, ...] = tuple(
            a for a in get_free_arguments(fn, return_immutables=True) if a in runtime
        )
        """The runtime parameters in the order `fn` declares them: a call reads
        them in this order."""
        if len(self.runtime_names) != len(runtime):
            missing = sorted(set(runtime) - set(self.runtime_names))
            msg = f"{name}: runtime parameters {missing} are no arguments of it"
            raise ValueError(msg)
        self.__name__ = name
        self.__signature__ = inspect.Signature(
            [inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY) for a in free]
        )
        self.edge_rows = edge_rows
        """For a process weight: pylcm's extension beyond its outer nodes."""

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        """The function's own runtime parameters, then those its body reads."""
        return joined(
            tuple(self.runtime[a] for a in self.runtime_names), addresses_of(self.fn)
        )

    def __call__(self, params: Params, /, **kwargs: ArgumentTree) -> Output:
        runtime = {
            a: params.get(regime=self.runtime[a][0], key=self.runtime[a][1])
            for a in self.runtime_names
        }
        arguments = frozendict({**self.consts, **runtime, **kwargs})
        if isinstance(self.fn, Parametrized):
            return cast("Output", self.fn(params, **arguments))
        return self.fn(**arguments)


class Pick:
    """One target's entry of the regime transition probabilities."""

    def __init__(
        self,
        *,
        probabilities: Bound[frozendict[RegimeName, FloatND]],
        target: RegimeName,
    ) -> None:
        self.probabilities = probabilities
        self.target = target
        self.__name__ = f"P[{target}]"
        self.__signature__ = probabilities.__signature__

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return self.probabilities.addresses

    def __call__(self, params: Params, /, **kwargs: ArgumentTree) -> ArgumentTree:
        return self.probabilities(params, **kwargs)[self.target]


def _foreign_parameter(
    *, flat: FlatParamsView, keys: tuple[ParameterName, ...]
) -> ParamAddress | None:
    """Resolve the first matching spelling only if its owner is unambiguous."""
    for key in keys:
        owners = {
            name for name, params in flat.items() if name != "edges" and key in params
        }
        if len(owners) > 1:
            msg = f"Parameter {key!r} belongs to multiple regimes. Qualify its owner."
            raise NotRepresentable(msg)
        if owners:
            (owner,) = owners
            return owner, key
    return None


def _shock_law_parameter(
    *, ctx: ModelContext, name: FunctionName, key: ParameterName
) -> ParamAddress | None:
    """Return the parameter of a function that only the regime's shock laws read.

    pylcm gives such a function no parameter in the regime: each shock group whose law
    reads it holds its own. The laws are evaluated with their group's parameters, not
    through this binding, so where several groups read the function any of them serves.
    """
    if ctx.current_plan is None:
        return None
    return next(
        (
            (group, key)
            for group, binding, _ in ctx.current_plan.bindings
            if name in binding.helper_order and key in ctx.flat.get(group, {})
        ),
        None,
    )


def bind(
    *,
    fn: Function,
    name: FunctionName,
    ctx: ModelContext,
    dag_names: frozenset[FunctionName],
    edge_rows: EdgeRows | None = None,
) -> Bound:
    """Bind a finalized function's parameters; keep variables, DAG nodes, period free.

    pylcm's finalized functions name their parameters by their qualified flat keys
    (`work_disutility__work_disutility_grid`); a function built from a specialized
    factory names them as the user wrote them.
    """
    regime = ctx.regime
    own = ctx.runtime_keys
    signature = list(get_free_arguments(fn, return_immutables=True))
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
            found = _shock_law_parameter(
                ctx=ctx, name=name, key=a
            ) or _foreign_parameter(flat=ctx.flat, keys=keys)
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
    return Bound(
        fn=fn,
        name=name,
        consts=frozendict(consts),
        runtime=frozendict(runtime),
        free=free,
        edge_rows=edge_rows,
    )


def _example_value(*, ctx: ModelContext, name: ReferenceName) -> ValueND:
    """Return a value of the dtype the regime transition law gets for an input."""
    if name in ctx.grids:
        return jnp.asarray(ctx.grids[name][0])
    if name == "age":
        return jnp.asarray(ctx.ages[0])
    dtype = ctx.input_dtype(name)
    return jnp.asarray(0, jnp.int32 if dtype is None else dtype)


def regime_probabilities(ctx: ModelContext) -> frozendict[RegimeName, Pick]:
    """Return per target its regime transition probability, parameters bound.

    The targets are read off one evaluation at the context's parameters.
    """
    fn = ctx.regime_transition_probs
    if fn is None:
        return frozendict()
    signature = list(get_free_arguments(fn, return_immutables=True))
    edges = cast("FlatParamsView", ctx.flat.get("edges", frozendict())).get(
        ctx.regime, frozendict()
    )
    consts = {a: ctx.fixed[a] for a in signature if a in ctx.fixed}
    variables = set(ctx.state_names) | set(ctx.action_names) | {"period", "age"}
    runtime: dict[ParameterName, ParamAddress] = {}
    for a in signature:
        if a in ctx.fixed or a in variables:
            continue
        if a in edges:
            runtime[a] = (f"edges/{ctx.regime}", a)
        elif a in ctx.runtime_keys:
            # a parameter of a regime function pylcm composed into the law
            runtime[a] = (ctx.regime, a)
        else:
            # another regime's runtime parameter; anything else (a DAG node, a
            # shock) is computed where the law is composed
            found = _foreign_parameter(flat=ctx.flat, keys=(a,))
            if found is not None:
                runtime[a] = found
    free = tuple(a for a in signature if a not in consts and a not in runtime)
    bound = Bound(
        fn=fn,
        name="P",
        consts=frozendict(consts),
        runtime=frozendict(runtime),
        free=free,
    )
    probe = bound(
        Params(flat=ctx.flat), **{a: _example_value(ctx=ctx, name=a) for a in free}
    )
    return frozendict({t: Pick(probabilities=bound, target=t) for t in probe})


def regime_functions(
    *,
    ctx: ModelContext,
    targets: tuple[RegimeName, ...],
    fed: frozenset[VarName],
) -> frozendict[FunctionName, Bound | Pick]:
    """Return a regime's finalized functions, parameters bound, keyed as in the DAG.

    - DAG functions under their names, constraints as `constraint:<name>`;
    - deterministic laws as `next_<state>@<target>`, an entry between a process's
      nodes included (its weight function is an interpolation basis);
    - lotteries' weights as `weight_<target>__next_<state>` (pylcm's own weight
      functions);
    - regime transition probabilities as `P[<target>]`.
    """
    raw = {n: f for n, f in ctx.functions.items() if not is_transition_weight(n)}
    dag_names = frozenset(raw) | fed
    raw.update({f"constraint:{k}": v for k, v in ctx.constraints.items()})
    for target in targets:
        entries = ctx.targets[target].entries if target in ctx.targets else ()
        for law, f in ctx.transitions.get(target, {}).items():
            weight = f"weight_{target}__{law}"
            if weight in ctx.functions and law not in entries:
                if law not in ctx.lottery_order.get(target, ()):
                    # a weight is a lottery's probabilities, or nothing at all
                    msg = (
                        f"{ctx.regime}: {weight!r} weighs {law!r}, which is neither "
                        f"a lottery toward {target!r} nor an entry between nodes"
                    )
                    raise NotRepresentable(msg)
                raw[weight] = ctx.functions[weight]
            else:
                raw[f"{law}@{target}"] = f
    out: dict[FunctionName, Bound | Pick] = {}
    for k, f in raw.items():
        rows = getattr(f, "edge_rows", None)
        out[k] = bind(
            fn=f,
            name=k,
            ctx=ctx,
            dag_names=dag_names,
            edge_rows=None
            if rows is None
            else EdgeRows(
                neighbour=bind(fn=rows.neighbour, name=k, ctx=ctx, dag_names=dag_names),
                distance=bind(fn=rows.distance, name=k, ctx=ctx, dag_names=dag_names),
                in_solve=bool(rows.in_solve),
            ),
        )
    for target, p in regime_probabilities(ctx).items():
        if target in targets:
            out[f"P[{target}]"] = p
    return frozendict(out)


def is_transition_weight(name: FunctionName) -> bool:
    """Whether a function is pylcm's weight of a law: `weight_<target>__next_<state>`.

    A user's own function may start with `weight_` too; it stays a DAG function.
    """
    return name.startswith("weight_") and "__next_" in name


def is_discrete(grid: HostArray) -> bool:
    return bool(np.issubdtype(np.asarray(grid).dtype, np.integer))
