"""Binding a regime's functions to the model: parameters, DAG inputs and edges.

`bind` resolves a function's arguments (variables, parameters, other DAG
functions); `regime_probabilities` and `regime_functions` read the regime's
transition probabilities and functions as the factors will call them.
"""

import inspect
from dataclasses import dataclass
from typing import cast

import jax.numpy as jnp
import numpy as np

from _lcm.bellman_compiler.frontend.context import (
    Function,
    ModelContext,
    NotRepresentable,
)
from _lcm.bellman_compiler.ir import params
from _lcm.bellman_compiler.ir.graph import (
    VarName,
)
from _lcm.bellman_compiler.ir.params import FlatParamsView, ParamAddress
from _lcm.params.mapping_leaf import MappingLeaf
from _lcm.typing import ArgumentTree, HostArray, ParamsLeaf
from lcm.typing import (
    FloatND,
    FunctionName,
    ParameterName,
    RegimeName,
)


class Bound:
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
        consts: frozendict[ParameterName, ParamsLeaf],
        runtime: frozendict[ParameterName, ParamAddress],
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

    neighbour: Bound
    distance: Bound
    in_solve: bool


class Pick:
    """One target's entry of the regime transition probabilities."""

    def __init__(self, *, probabilities: Bound, target: RegimeName) -> None:
        self.probabilities = probabilities
        self.target = target
        self.__name__ = f"P[{target}]"
        self.__signature__ = probabilities.__signature__

    def __call__(self, **kwargs: ArgumentTree) -> ArgumentTree:
        probabilities = cast(  # noqa: IMM008 - pylcm's regime transition probabilities, by regime, returned through a user function typed ArgumentTree
            "frozendict[RegimeName, ArgumentTree]", self.probabilities(**kwargs)
        )
        return probabilities[self.target]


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


def bind(
    *,
    fn: Function,
    name: FunctionName,
    ctx: ModelContext,
    dag_names: frozenset[FunctionName],
) -> Bound:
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
            found = _foreign_parameter(flat=ctx.flat, keys=keys)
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
    )


def regime_probabilities(ctx: ModelContext) -> frozendict[RegimeName, Pick]:
    """Return per target its regime transition probability, parameters bound.

    Call inside `params.runtime`: the targets are read off one evaluation.
    """
    fn = ctx.regime_transition_probs
    if fn is None:
        return frozendict()
    signature = list(inspect.signature(fn).parameters)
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
    probe = cast(  # noqa: IMM008 - pylcm's regime transition probabilities, by regime, returned through a user function typed ArgumentTree
        "frozendict[RegimeName, FloatND]",
        bound(
            **{
                a: jnp.asarray(ctx.grids[a][0])
                if a in ctx.grids
                else jnp.asarray(0, jnp.int32)
                for a in free
            }
        ),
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
    - deterministic laws as `next_<state>@<target>`;
    - weights as `weight_<target>__next_<state>` (pylcm's own weight functions);
    - regime transition probabilities as `P[<target>]`.
    """
    raw = {n: f for n, f in ctx.functions.items() if not is_transition_weight(n)}
    dag_names = frozenset(raw) | fed
    raw.update({f"constraint:{k}": v for k, v in ctx.constraints.items()})
    for target in targets:
        for law, f in ctx.transitions.get(target, {}).items():
            weight = f"weight_{target}__{law}"
            if weight in ctx.functions:
                raw[weight] = ctx.functions[weight]
            else:
                raw[f"{law}@{target}"] = f
    out: dict[FunctionName, Bound | Pick] = {}
    for k, f in raw.items():
        bound = bind(fn=f, name=k, ctx=ctx, dag_names=dag_names)
        rows = getattr(f, "edge_rows", None)
        if rows is not None:
            bound.edge_rows = EdgeRows(
                neighbour=bind(fn=rows.neighbour, name=k, ctx=ctx, dag_names=dag_names),
                distance=bind(fn=rows.distance, name=k, ctx=ctx, dag_names=dag_names),
                in_solve=bool(rows.in_solve),
            )
        out[k] = bound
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
