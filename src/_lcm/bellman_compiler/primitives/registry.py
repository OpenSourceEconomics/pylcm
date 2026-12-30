"""The primitive registry: per step kind, one rule per concern.

As JAX keeps per-primitive rule tables (`def_abstract_eval`, `def_impl`,
`primitive_jvps`, `primitive_batchers`), each step kind of a plan declares its rules
in one `Primitive`, and the package collects them by kind:

- `abstract_eval`: the axes of the step's table, from its inputs' (the planner builds
  steps by it, before any data exists); by default the inputs' axes less those it
  reduces;
- `work`: the entries the step touches, the cost model's measure; by default the
  size of its inputs' joint axes;
- `table_bytes`, `temp_bytes`: the memory of its table and of its evaluation;
- `impl`: evaluate the step on the solve's grid (every kind has one);
- `members`: evaluate it in a regime with several members (the members' common
  choice); kinds that only carry the member axis have none;
- `stream`: evaluate it streamed over the action it reduces, when the schedule says so.

`run_step` picks the rule: members first (a collective regime has its own rule), then
a stream, then impl. A missing rule a mode needs is a
named error, not a fall-through.
"""

import dataclasses
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from _lcm.bellman_compiler.ir.graph import BellmanIR, Period, VarName
from _lcm.bellman_compiler.ir.params import Params
from _lcm.bellman_compiler.ir.steps import Schedule, Step, StepKind
from _lcm.bellman_compiler.primitives.env import (
    Blocks,
    Env,
    EnvTable,
    Grids,
    ValueInputs,
)


@dataclass(frozen=True, kw_only=True)
class EvalContext:
    """What a rule may read: the plan's IR, the grids and inputs of this evaluation."""

    ir: BellmanIR
    order: tuple[VarName, ...]
    """Every variable, in the IR's order: the axis order of every table."""

    grids: Grids

    blocks: Blocks
    """The loop blocks the step runs in."""

    period: Period
    v_next: ValueInputs
    schedule: Schedule
    params: Params
    """The program's parameters, as the factors' functions read them."""


@runtime_checkable
class Rule(Protocol):
    """Evaluate a step: its table."""

    def __call__(self, *, ctx: EvalContext, step: Step, env: Env) -> EnvTable: ...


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
    """The bytes a step needs while it runs, beyond its inputs and output (whole).

    `workspace`: the step's chunk workspace as the plan measured it, or None.
    """

    def __call__(
        self,
        *,
        ir: BellmanIR,
        step: Step,
        inputs: tuple[Step, ...],
        workspace: int | None,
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
    return ir.order(frozenset[VarName]().union(*(s.axes for s in inputs)))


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


def result_temp_bytes(
    *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...], workspace: int | None
) -> int:
    """Elementwise, or an add fused into its reduction: XLA materializes the result
    only (once more while it is finalized)."""
    del inputs, workspace
    return ir.size(step.axes) * 8


@dataclass(frozen=True)
class Primitive:
    """A step kind's rules."""

    kind: StepKind
    impl: Rule
    members: Rule | None = None
    decoupled: Rule | None = None
    stream: Rule | None = None
    abstract_eval: AbstractEvalRule = reduced_axes
    work: WorkRule = joint_work
    table_bytes: TableBytesRule = float_table_bytes
    temp_bytes: TempBytesRule = result_temp_bytes
    doc: str = field(default="", repr=False)


def by_kind(*, primitives: tuple[Primitive, ...]) -> frozendict[StepKind, Primitive]:
    """Return the primitives by step kind; each kind is registered once."""
    kinds = tuple(primitive.kind for primitive in primitives)
    for kind in kinds:
        if kinds.count(kind) > 1:
            msg = f"the step kind {kind!r} is registered twice"
            raise ValueError(msg)
    return frozendict({primitive.kind: primitive for primitive in primitives})


def infer(
    *,
    primitives: frozendict[StepKind, Primitive],
    ir: BellmanIR,
    step: Step,
    inputs: tuple[Step, ...],
) -> Step:
    """Return the step with its axes and work, by its primitive's rules."""
    primitive = primitives[step.kind]
    step = dataclasses.replace(
        step, axes=primitive.abstract_eval(ir=ir, step=step, inputs=inputs)
    )
    return dataclasses.replace(
        step, work=primitive.work(ir=ir, step=step, inputs=inputs)
    )


def run_step(
    *,
    primitives: frozendict[StepKind, Primitive],
    ctx: EvalContext,
    step: Step,
    env: Env,
) -> EnvTable:
    """Evaluate one step by the rule its mode needs; return its table."""
    primitive = primitives.get(step.kind)
    if primitive is None:
        msg = f"no primitive is registered for the step kind {step.kind!r}"
        raise NotImplementedError(msg)
    if ctx.ir.collective and primitive.members is not None:
        return primitive.members(ctx=ctx, step=step, env=env)
    if ctx.ir.decoupled and primitive.decoupled is not None:
        return primitive.decoupled(ctx=ctx, step=step, env=env)
    stream = ctx.schedule.stream
    if stream and stream[0] == step.id:
        if primitive.stream is None:
            msg = f"the step kind {step.kind!r} has no stream rule"
            raise NotImplementedError(msg)
        return primitive.stream(ctx=ctx, step=step, env=env)
    return primitive.impl(ctx=ctx, step=step, env=env)
