"""The factors' functions: callables of the grid variables, as the IR evaluates them.

Each wraps what a factor computes at a point (a composed DAG function, a lottery
node, a coordinate on a target grid, a runtime parameter) behind one signature:
`(values=..., period=...)`.
"""

import inspect
from dataclasses import dataclass
from typing import Protocol, cast, runtime_checkable

import dags
import jax
import jax.numpy as jnp

from _lcm.bellman_compiler.frontend.binding import (
    is_discrete,
    is_transition_weight,
)
from _lcm.bellman_compiler.frontend.context import (
    CURRENT_DRAW,
    Coordinates,
    Function,
    ModelContext,
)
from _lcm.bellman_compiler.ir import params
from _lcm.bellman_compiler.ir.graph import (
    MEMBER,
    FactorFunction,
    Period,
    Var,
    VarName,
    VarValues,
)
from _lcm.bellman_compiler.ir.params import ParamAddress
from _lcm.current_iid import AdmittedGroupParams, CurrentIIDPlan
from _lcm.grids import Grid
from _lcm.grids import coordinates as grid_coordinates
from _lcm.regime_building.V import _clip_grid_value
from _lcm.typing import ArgumentTree, HostArray
from lcm.shocks import LawInput
from lcm.typing import (
    BoolND,
    FloatND,
    FunctionName,
    IntND,
    RegimeName,
)


@dataclass(frozen=True)
class MemberUtilities:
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


class Composed:
    """A DAG function and everything it depends on, as a function of the variables.

    Called with the variables' values and the period: every other argument is the
    period, the age, a current shock's realised value, a lottery's node, or a node of a
    variable outside the factor's exact scope (any node serves).
    """

    def __init__(
        self,
        *,
        lowering: LoweringState,
        target: FunctionName,
        extra: frozendict[FunctionName, Function] | None = None,
        block: RegimeName | None = None,
    ) -> None:
        funcs = lowering.funcs
        fns: dict[FunctionName, Function] = {
            k: v
            for k, v in funcs.items()
            if not k.startswith(("constraint:", "P["))
            and not is_transition_weight(k)
            and "@" not in k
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


def current_group_params(
    *, ctx: ModelContext, plan: CurrentIIDPlan
) -> AdmittedGroupParams:
    """Read each shock group's parameters from the active parameter context."""
    return frozendict(
        {
            group: frozendict(
                {
                    key: cast("LawInput | BoolND", params.get(regime=group, key=key))
                    for key in ctx.flat.get(group, {})
                }
            )
            for group, _, _ in plan.bindings
        }
    )


@dataclass(frozen=True, eq=False)
class Realiser:
    """pylcm's realisation of the current shocks at one row of their joint support.

    Returns (physical value of every shock, weight of the row): `plan.realise_nodes`
    with the group parameters from the flat parameters, the plan's node banks and rows.
    """

    plan: CurrentIIDPlan
    ctx: ModelContext
    vars: dict[VarName, Var]
    """The lowering's variables, filled while it lowers."""

    def __call__(
        self, *, values: VarValues, period: Period
    ) -> tuple[dict[VarName, FloatND | IntND], FloatND]:
        plan = self.plan
        arguments = {
            s: values.get(s, self.vars[s].values[0] if s in self.vars else 0)
            for s in plan.state_inputs
        }
        arguments.update(period=period, age=self.ctx.ages[period])
        physical, factors, _ = plan.realise_nodes(
            arguments=arguments,
            group_params=current_group_params(ctx=self.ctx, plan=plan),
            node_operands=plan.node_operands,
            indices=plan.indices,
        )
        row = values.get(CURRENT_DRAW, 0)
        return (
            {k: jnp.asarray(v)[row] for k, v in physical.items()},
            jnp.prod(jnp.asarray(factors), axis=0),
        )


@dataclass(frozen=True, eq=False)
class OuterWeight:
    """The current shocks' row weight."""

    realise: Realiser

    def __call__(self, *, values: VarValues, period: Period) -> FloatND:
        return self.realise(values=values, period=period)[1]


@dataclass(frozen=True, eq=False)
class SupportNode:
    """A lottery's node value: its support at the draw's index."""

    support: Composed
    draw: VarName

    def __call__(self, *, values: VarValues, period: Period) -> ArgumentTree:
        index = values[self.draw]
        return jax.tree.map(
            lambda leaf: jnp.asarray(leaf)[index],
            self.support(values=values, period=period),
        )


@dataclass(frozen=True, eq=False)
class StateNode:
    """A target state's draw: the node value itself (on a discrete grid the code)."""

    draw: VarName

    def __call__(self, *, values: VarValues, period: Period) -> ArgumentTree:
        del period
        return values[self.draw]


@dataclass(frozen=True, eq=False)
class RuntimeParameter:
    """A runtime parameter, constant over every variable."""

    address: ParamAddress

    def __call__(self, *, values: VarValues, period: Period) -> ArgumentTree:
        del values, period
        return params.get(regime=self.address[0], key=self.address[1])


@dataclass(frozen=True, eq=False)
class TargetCoordinate:
    """The generalized coordinate of a law's value on the target grid, as GridSearch.

    Continuous grids use the grid's own `get_coordinate` (pylcm's coordinate
    functions); a discrete grid's coordinate is the position of the code.
    `runtime_points`: the address of the target grid's points when they come from the
    parameters (`IrregSpacedGrid(n_points=...)`); the coordinate then reads them when
    the program runs, as pylcm does, instead of baking them in.
    """

    law: Composed
    grid: Grid
    nodes: HostArray
    runtime_points: ParamAddress | None

    def __call__(self, *, values: VarValues, period: Period) -> FloatND:
        x = jnp.asarray(self.law(values=values, period=period))
        if is_discrete(self.nodes):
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
        if not isinstance(self.grid, Coordinates):
            msg = f"a {type(self.grid).__name__} has no coordinates"
            raise TypeError(msg)
        if clip:  # as GridSearch: clip the value to the grid before the coordinate
            x = _clip_grid_value(value=x, points=jnp.asarray(self.grid.to_jax()))
        return self.grid.get_coordinate(x)


@dataclass(frozen=True, kw_only=True)
class Feed:
    """A lottery draw and the node value it feeds to the functions reading it."""

    draw: VarName
    value: SupportNode | StateNode
    scope: tuple[VarName, ...]
    """The variables the node value reads besides the draw."""


@runtime_checkable
class LoweringState(Protocol):
    """What a composed function reads of the lowering that made it, as it fills up."""

    @property
    def ctx(self) -> ModelContext: ...

    @property
    def funcs(self) -> frozendict[FunctionName, Function]: ...

    @property
    def vars(self) -> dict[VarName, Var]: ...

    @property
    def fed(self) -> frozenset[str]: ...

    @property
    def feeds(self) -> dict[RegimeName, dict[VarName, Feed]]: ...

    @property
    def realise(self) -> Realiser | None: ...
