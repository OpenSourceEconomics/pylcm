"""The factors' functions: callables of the grid variables, as the IR evaluates them.

Each wraps what a factor computes at a point (a composed DAG function, a lottery
node, a coordinate on a target grid, a runtime parameter) behind one signature:
`(values=..., period=..., params=...)`. Each declares the parameters a call reads.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import dags
import jax
import jax.numpy as jnp
import networkx as nx
from dags import get_free_arguments

from _lcm.bellman_compiler.frontend.binding import (
    is_discrete,
    is_transition_weight,
)
from _lcm.bellman_compiler.frontend.context import (
    CURRENT_DRAW,
    Coordinates,
    ModelContext,
)
from _lcm.bellman_compiler.ir.graph import (
    MEMBER,
    FactorFunction,
    Period,
    Var,
    VarName,
    VarValues,
)
from _lcm.bellman_compiler.ir.params import (
    ParamAddress,
    Parametrized,
    Params,
    joined,
)
from _lcm.current_iid import AdmittedGroupParams, CurrentIIDPlan
from _lcm.grids import Grid
from _lcm.grids import coordinates as grid_coordinates
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.regime_building.V import (
    _clip_grid_value,
    _get_entered_process_coordinate_finder,
)
from _lcm.typing import ArgumentTree, ReadOnlyHostArray, ReferenceName
from lcm.grids import DiscreteGrid
from lcm.shocks import LawInput
from lcm.typing import (
    BoolND,
    FloatND,
    FunctionName,
    IntND,
)


@dataclass(frozen=True)
class MemberUtilities:
    """Every member's utility at a point, read at the point's member index."""

    utilities: tuple[FactorFunction, ...]
    """Each member's composed utility, in member order."""

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return joined(*(u.addresses for u in self.utilities))

    def __call__(
        self, *, values: VarValues, period: Period, params: Params
    ) -> ArgumentTree:
        stacked = jnp.stack(
            [
                jnp.asarray(u(values=values, period=period, params=params), dtype=float)
                for u in self.utilities
            ]
        )
        return stacked[values[MEMBER]]


class Composed:
    """A DAG function and everything it depends on, as a function of the variables.

    Called with the variables' values, the period and the parameters: every other
    argument is the period, the age, a current shock's realised value, a lottery's
    node, or a node of a variable outside the factor's exact scope (any node serves).
    The functions run in the order `dags` runs a concatenated function (its
    lexicographical topological sort), each handed the parameters.
    """

    def __init__(
        self,
        *,
        inputs: ComposedInputs,
        funcs: frozendict[FunctionName, Parametrized],
        target: FunctionName,
        extra: frozendict[FunctionName, Parametrized] | None = None,
    ) -> None:
        fns: dict[FunctionName, Parametrized] = {
            k: v
            for k, v in funcs.items()
            if not k.startswith(("constraint:", "P["))
            and not is_transition_weight(k)
            and "@" not in k
        }
        fns.update(extra or {})
        if target in funcs and target not in fns:
            fns[target] = funcs[target]
        dag = dags.create_dag(functions=fns, targets=target)
        self.target = target
        self.steps: tuple[
            tuple[FunctionName, Parametrized, tuple[ReferenceName, ...]], ...
        ] = tuple(
            (
                name,
                fns[name],
                tuple(get_free_arguments(fns[name], return_immutables=True)),
            )
            for name in nx.lexicographical_topological_sort(dag)
            if name in fns
        )
        """Each function the target needs with its arguments, in running order."""
        # the free arguments in the order `dags` gives a concatenated function's
        self.args: tuple[ReferenceName, ...] = tuple(sorted(set(dag.nodes) - set(fns)))
        self.inputs = inputs

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        low = self.inputs
        before = []
        for a in self.args:
            if a in ("period", "age"):
                continue
            if a in low.fed and low.realise is not None:
                before.append(low.realise.addresses)
            elif a in low.feeds:
                before.append(low.feeds[a].value.addresses)
        return joined(*before, *(fn.addresses for _, fn, _ in self.steps))

    def __call__(
        self, *, values: VarValues, period: Period, params: Params
    ) -> ArgumentTree:
        low = self.inputs
        feeds = low.feeds
        kw = {}
        for a in self.args:
            if a == "period":
                kw[a] = period
            elif a == "age":
                kw[a] = low.ctx.ages[period]
            elif a in low.fed and low.realise is not None:
                kw[a] = low.realise(values=values, period=period, params=params)[0][
                    a
                ]  # the shock at this row
            elif a in feeds:
                # the block draw's node; any node serves for a draw outside the
                # factor's exact scope
                draw = feeds[a].draw
                kw[a] = feeds[a].value(
                    values=values
                    if draw in values
                    else values | {draw: jnp.asarray(low.vars[draw].values[0])},
                    period=period,
                    params=params,
                )
            else:
                # an argument outside the factor's exact scope does not change its
                # value; any node serves, as a JAX array (pylcm type-checks arguments)
                kw[a] = (
                    values[a]
                    if a in values
                    else jnp.asarray(low.vars[a].values[0] if a in low.vars else 0)
                )
        for name, fn, arguments in self.steps:
            kw[name] = fn(params, **{a: kw[a] for a in arguments})
        return kw[self.target]


def group_param_addresses(
    *, ctx: ModelContext, plan: CurrentIIDPlan
) -> tuple[ParamAddress, ...]:
    """Return the address of every parameter of the plan's shock groups."""
    return joined(
        tuple(
            (group, key)
            for group, _, _ in plan.bindings
            for key in ctx.flat.get(group, {})
        )
    )


def current_group_params(
    *, ctx: ModelContext, plan: CurrentIIDPlan, params: Params
) -> AdmittedGroupParams:
    """Read each shock group's parameters from `params`."""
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
    vars: frozendict[VarName, Var]
    """The regime's states and actions (and its current draw): the lowering's
    variables when the realiser is made, before any target's draws."""

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return group_param_addresses(ctx=self.ctx, plan=self.plan)

    def __call__(
        self, *, values: VarValues, period: Period, params: Params
    ) -> tuple[frozendict[VarName, FloatND | IntND], FloatND]:
        plan = self.plan
        arguments = {
            s: values.get(s, self.vars[s].values[0] if s in self.vars else 0)
            for s in plan.state_inputs
        }
        arguments.update(period=period, age=self.ctx.ages[period])
        physical, factors, _ = plan.realise_nodes(
            arguments=frozendict(arguments),
            group_params=current_group_params(ctx=self.ctx, plan=plan, params=params),
            node_operands=plan.node_operands,
            indices=plan.indices,
        )
        row = values.get(CURRENT_DRAW, 0)
        return (
            frozendict({k: jnp.asarray(v)[row] for k, v in physical.items()}),
            jnp.prod(jnp.asarray(factors), axis=0),
        )


@dataclass(frozen=True, eq=False)
class OuterWeight:
    """The current shocks' row weight."""

    realise: Realiser

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return self.realise.addresses

    def __call__(self, *, values: VarValues, period: Period, params: Params) -> FloatND:
        return self.realise(values=values, period=period, params=params)[1]


@dataclass(frozen=True, eq=False)
class SupportNode:
    """A lottery's node value: its support at the draw's index."""

    support: Composed
    draw: VarName

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return self.support.addresses

    def __call__(
        self, *, values: VarValues, period: Period, params: Params
    ) -> ArgumentTree:
        index = values[self.draw]
        return jax.tree.map(
            lambda leaf: jnp.asarray(leaf)[index],
            self.support(values=values, period=period, params=params),
        )


@dataclass(frozen=True, eq=False)
class StateNode:
    """A target state's draw: the node value itself (on a discrete grid the code)."""

    draw: VarName

    addresses: tuple[ParamAddress, ...] = ()
    """A node value reads no parameter."""

    def __call__(
        self, *, values: VarValues, period: Period, params: Params
    ) -> ArgumentTree:
        del period, params
        return values[self.draw]


@dataclass(frozen=True, eq=False)
class RuntimeParameter:
    """A runtime parameter, constant over every variable."""

    address: ParamAddress

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return (self.address,)

    def __call__(
        self, *, values: VarValues, period: Period, params: Params
    ) -> ArgumentTree:
        del values, period
        return params.get(regime=self.address[0], key=self.address[1])


@dataclass(frozen=True, eq=False)
class LinkedDiscount:
    """The discount factor of a regime whose edges land in its own period at some age.

    The regime's aggregator is linear, so its value at a utility of zero and a
    continuation of one is its discount factor: one where the edges stay in the period.
    """

    aggregator: Callable[..., FloatND]
    discount: FactorFunction

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return self.discount.addresses

    def __call__(self, *, values: VarValues, period: Period, params: Params) -> FloatND:
        return self.aggregator(
            utility=jnp.zeros(()),
            CE=jnp.ones(()),
            discount_factor=self.discount(values=values, period=period, params=params),
            period=period,
        )


@dataclass(frozen=True, eq=False)
class TargetCoordinate:
    """The generalized coordinate of a law's value on the target grid, as GridSearch.

    Continuous grids use the grid's own `get_coordinate` (pylcm's coordinate
    functions); a discrete grid's coordinate is the position of the code.
    `runtime_points`: the address of the target grid's points when they come from the
    parameters (`IrregSpacedGrid(n_points=...)`); the coordinate then reads them when
    the program runs, as pylcm does, instead of baking them in.
    `entered_process`: the law enters a process between its nodes; its coordinate is
    GridSearch's on the process's nodes, NaN for a value off their range.
    """

    law: Composed
    grid: Grid
    nodes: ReadOnlyHostArray
    runtime_points: ParamAddress | None
    entered_process: bool = False
    entry_params: tuple[tuple[str, ParamAddress], ...] = ()

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        if self.entry_params:
            return joined(
                self.law.addresses, tuple(address for _, address in self.entry_params)
            )
        if self.runtime_points is None or is_discrete(self.nodes):
            return self.law.addresses
        return joined(self.law.addresses, (self.runtime_points,))

    def __call__(self, *, values: VarValues, period: Period, params: Params) -> FloatND:
        x = jnp.asarray(self.law(values=values, period=period, params=params))
        if self.entered_process:
            if not isinstance(self.grid, DiscreteGrid | _ContinuousStochasticProcess):
                msg = f"a {type(self.grid).__name__} is no process to enter"
                raise TypeError(msg)
            find = _get_entered_process_coordinate_finder(
                in_name="value",
                process=self.grid,
                param_names=tuple(
                    (key, field) for field, (_, key) in self.entry_params
                ),
            )
            return find(
                value=x,
                **{
                    key: jnp.asarray(params.get(regime=owner, key=key))
                    for _, (owner, key) in self.entry_params
                },
            )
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


@dataclass(frozen=True, kw_only=True)
class ComposedInputs:
    """What a composed function reads besides the variables' values.

    Taken from the lowering when the function is made: the regime's states and
    actions, the current shocks' realiser and the block's lottery feeds are complete
    by then (a draw's or the members' name is no argument a function can declare).
    """

    ctx: ModelContext
    fed: frozenset[str]
    """The current shocks' names: their realised value is read by name."""

    realise: Realiser | None
    vars: frozendict[VarName, Var]
    """The lowering's variables when the function is made."""

    feeds: frozendict[VarName, Feed]
    """The block's lottery draws, by the name of the value each feeds; none outside
    a block."""
