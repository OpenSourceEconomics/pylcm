"""The primitive registry: per step kind, one rule per concern.

As JAX keeps per-primitive rule tables (`def_abstract_eval`, `def_impl`,
`primitive_jvps`, `primitive_batchers`), each step kind of a plan registers its rules
here:

- `abstract_eval`: the axes of the step's table, from its inputs' (the planner builds
  steps by it, before any data exists); by default the inputs' axes less those it
  reduces;
- `work`: the entries the step touches, the cost model's measure; by default the
  size of its inputs' joint axes;
- `table_bytes`, `temp_bytes`: the memory of its table and of its evaluation;
- `impl`: evaluate the step on the solve's grid (every kind has one);
- `decide`: evaluate it while deciding for one agent, returning the argmax tables the
  backtrack reads (kinds that choose nothing, or decide as they solve, have none);
- `members`: evaluate it in a regime with several members (the members' common
  choice); kinds that only carry the member axis have none;
- `stream`: evaluate it streamed over the action it reduces, when the schedule says so.

`run_step` picks the rule: members first (a collective regime decides by its own rule
in both modes), then a stream, then decide, then impl. A missing rule a mode needs is a
named error, not a fall-through.
"""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import jax.numpy as jnp
import numpy as np

from _lcm.bellman_compiler.ir.graph import BellmanIR, Period, VarName
from _lcm.bellman_compiler.ir.steps import Schedule, Step, StepKind
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import (
    Blocks,
    Env,
    EnvTable,
    Grids,
    ValueInputs,
)
from lcm.typing import ValueND

type Argmax = tb.ArgmaxTables | None


@dataclass(frozen=True, kw_only=True)
class EvalContext:
    """What a rule may read: the plan's IR, the grids and inputs of this evaluation."""

    ir: BellmanIR
    order: tuple[VarName, ...]
    """Every variable, in the IR's order: the axis order of every table."""

    grids: Grids
    full_grids: Mapping[VarName, np.ndarray]
    """Each variable's whole grid (an agent's state lies on or between its nodes)."""

    blocks: Blocks
    """The loop blocks the step runs in."""

    period: Period
    v_next: ValueInputs
    schedule: Schedule
    drawn: tuple[VarName, ...]
    """The actions reduced by a smoothed max (taste shocks): drawn when deciding."""

    decide: bool = False
    """Whether the evaluation decides for one agent (`decide` rules apply)."""


@runtime_checkable
class Rule(Protocol):
    """Evaluate a step: its table."""

    def __call__(self, *, ctx: EvalContext, step: Step, env: Env) -> EnvTable: ...


@runtime_checkable
class DecideRule(Protocol):
    """Evaluate a step and say what it chose: its table and argmax tables, if any."""

    def __call__(
        self, *, ctx: EvalContext, step: Step, env: Env
    ) -> tuple[EnvTable, Argmax]: ...


@runtime_checkable
class AbstractEvalRule(Protocol):
    """The axes of a step's table, from its inputs (no data)."""

    def __call__(
        self, *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]
    ) -> tuple[VarName, ...]: ...


@runtime_checkable
class WorkRule(Protocol):
    """The entries a step touches, once its axes are known."""

    def __call__(
        self, *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]
    ) -> int: ...


@runtime_checkable
class TableBytesRule(Protocol):
    """The bytes of a step's output table."""

    def __call__(self, *, ir: BellmanIR, step: Step) -> int: ...


@runtime_checkable
class TempBytesRule(Protocol):
    """The bytes a step needs while it runs, beyond its inputs and output (whole)."""

    def __call__(
        self, *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]
    ) -> int: ...


def entries(*, ir: BellmanIR, step: Step) -> int:
    """Return the entries a step's table holds (a read coordinate has no read axis)."""
    n = ir.size(step.axes)
    f = step.factor
    if f is not None and f.interp and f.out_var is not None:
        n //= ir.vars[f.out_var].size
    return n


def joint_axes(*, ir: BellmanIR, inputs: tuple[Step, ...]) -> tuple[VarName, ...]:
    """Return the union of the inputs' axes, in the IR's order."""
    return ir.order(set[VarName]().union(*(s.axes for s in inputs)))


def reduced_axes(
    *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]
) -> tuple[VarName, ...]:
    """The inputs' joint axes, less the ones the step reduces."""
    return tuple(a for a in joint_axes(ir=ir, inputs=inputs) if a not in step.reduces)


def joint_work(*, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]) -> int:
    """Every entry of the inputs' joint axes, once."""
    del step
    return ir.size(joint_axes(ir=ir, inputs=inputs))


def float_table_bytes(*, ir: BellmanIR, step: Step) -> int:
    """Float64 values only."""
    return ir.size(step.axes) * 8


def masked_table_bytes(*, ir: BellmanIR, step: Step) -> int:
    """Float64 values and a feasibility mask."""
    return ir.size(step.axes) * 9


def result_temp_bytes(*, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]) -> int:
    """Elementwise, or an add fused into its reduction: XLA materializes the result
    only (once more while it is finalized)."""
    del inputs
    return ir.size(step.axes) * 8


@dataclass
class Primitive:
    """A step kind's rules."""

    kind: StepKind
    impl: Rule
    decide: DecideRule | None = None
    members: DecideRule | None = None
    stream: Rule | None = None
    abstract_eval: AbstractEvalRule = reduced_axes
    work: WorkRule = joint_work
    table_bytes: TableBytesRule = float_table_bytes
    temp_bytes: TempBytesRule = result_temp_bytes
    doc: str = field(default="", repr=False)


PRIMITIVES: dict[StepKind, Primitive] = {}


def register(primitive: Primitive) -> Primitive:
    """Register a step kind's rules; each kind is registered once."""
    if primitive.kind in PRIMITIVES:
        msg = f"the step kind {primitive.kind!r} is registered twice"
        raise ValueError(msg)
    PRIMITIVES[primitive.kind] = primitive
    return primitive


def infer(*, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]) -> Step:
    """Return the step with its axes and work, by its primitive's rules."""
    primitive = PRIMITIVES[step.kind]
    step = dataclasses.replace(
        step, axes=primitive.abstract_eval(ir=ir, step=step, inputs=inputs)
    )
    return dataclasses.replace(
        step, work=primitive.work(ir=ir, step=step, inputs=inputs)
    )


def run_step(*, ctx: EvalContext, step: Step, env: Env) -> tuple[EnvTable, Argmax]:
    """Evaluate one step by the rule its mode needs; return its table and argmax."""
    primitive = PRIMITIVES.get(step.kind)
    if primitive is None:
        msg = f"no primitive is registered for the step kind {step.kind!r}"
        raise NotImplementedError(msg)
    if ctx.ir.collective and primitive.members is not None:
        return primitive.members(ctx=ctx, step=step, env=env)
    stream = ctx.schedule.stream
    if stream and stream[0] == step.id:
        if primitive.stream is None:
            msg = f"the step kind {step.kind!r} has no stream rule"
            raise NotImplementedError(msg)
        return primitive.stream(ctx=ctx, step=step, env=env), None
    if ctx.decide and primitive.decide is not None:
        return primitive.decide(ctx=ctx, step=step, env=env)
    return primitive.impl(ctx=ctx, step=step, env=env), None


def at_agent(
    *, ctx: EvalContext, arr: ValueND, axes: tuple[VarName, ...], interpolate: bool
) -> ValueND:
    """Return an array indexed by current states, at one agent's states.

    On the solve's grid a plain current-state axis is the state's own grid. An agent's
    state is a node for discrete states and for processes (a table's rows: the node
    itself) but may lie between nodes for a continuous state read by an identity law:
    there V' is interpolated linearly, as on the grid.
    """
    ir = ctx.ir
    for i, a in enumerate(axes):
        if a not in ir.states:
            continue
        nodes, x = jnp.asarray(ctx.full_grids[a]), jnp.asarray(ctx.grids[a])
        if ir.vars[a].discrete or not interpolate:
            k = jnp.argmin(jnp.abs(nodes[:, None] - x[None, :]), axis=0)
            arr = jnp.take(arr, k, axis=i)
            continue
        lo = jnp.clip(jnp.searchsorted(nodes, x, side="right") - 1, 0, nodes.size - 2)
        u = (x - nodes[lo]) / (nodes[lo + 1] - nodes[lo])
        a_lo, a_hi = jnp.take(arr, lo, axis=i), jnp.take(arr, lo + 1, axis=i)
        shape = [1] * arr.ndim
        shape[i] = -1
        u = u.reshape(shape)
        arr = jnp.where(
            u == 0, a_lo, jnp.where(u == 1, a_hi, (1 - u) * a_lo + u * a_hi)
        )
    return arr
