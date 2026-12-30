"""A plan's steps: the equations the planner emits and the primitives evaluate.

A step is one equation, `out = kind[detail](inputs)`, over named axes; `Schedule` says
where a plan's loops go. The planner builds steps (`backend/planner.py`), each step
kind's rules evaluate and cost them (`primitives/`).
"""

from dataclasses import dataclass
from typing import Literal

from _lcm.bellman_compiler.ir.graph import Factor, VarName
from lcm.typing import ParameterName

# Points per block when codegen evaluates a factor over a large product.
EVAL_CHUNK = 2**18

# A step's id: its factor's id for a build, `t<n>` otherwise, `V` for the final.
type StepId = str

type StepKind = Literal[
    "build",
    "sum",
    "mix",
    "combine",
    "lottery",
    "koopmans",
    "max",
    "stay_switch",
    "outer_sum",
    "final",
]


@dataclass(frozen=True, kw_only=True)
class Mixing:
    """A mix step's parts: each target's own table and its regime weights."""

    parts: tuple[tuple[StepId, tuple[StepId, ...]], ...]


@dataclass(frozen=True, kw_only=True)
class Combination:
    """A combine step's blocks, discount factors and mixed expectations."""

    blocks: tuple[tuple[StepId, tuple[StepId, ...]], ...]
    """Per target: its expectation and its regime weights."""

    discount: tuple[StepId, ...]
    """The discount factors' tables."""

    mixed: frozendict[StepId, tuple[tuple[StepId, ...], ...]]
    """Mixed expectations: the regime weights of every target mixed into them."""


@dataclass(frozen=True, kw_only=True)
class LotteryNodes:
    """A lottery step's blocks: per target its tables, regime weights and draws."""

    blocks: tuple[
        tuple[tuple[StepId, ...], tuple[StepId, ...], tuple[VarName, ...]], ...
    ]


@dataclass(frozen=True, kw_only=True)
class Koopmans:
    """A koopmans step's utility tables, continuation and aggregator arguments."""

    utility: tuple[StepId, ...]
    continuation: StepId
    args: frozendict[ParameterName, tuple[StepId, ...]]


@dataclass(frozen=True, kw_only=True)
class StaySwitchParts:
    """A stay_switch step's value tables, switch cost and the state it compares."""

    values: tuple[StepId, ...]
    switch_cost: StepId
    state: VarName


@dataclass(frozen=True, kw_only=True)
class OuterSum:
    """An outer_sum step's shock weights and the tables it sums."""

    weight: StepId
    parts: tuple[StepId, ...]


type StepDetail = (
    Factor | Mixing | Combination | LotteryNodes | Koopmans | StaySwitchParts | OuterSum
)


@dataclass(frozen=True, kw_only=True)
class Step:
    """One step of a plan: a table computed from earlier steps' tables."""

    id: StepId
    kind: StepKind
    inputs: tuple[StepId, ...]
    axes: tuple[VarName, ...]
    """The output table's axes."""

    reduces: tuple[VarName, ...] = ()
    work: int = 0
    note: str = ""
    detail: StepDetail | None = None
    """The factor a build evaluates, or what a composite step combines."""

    @property
    def factor(self) -> Factor | None:
        """Return the factor a build step evaluates, or None for other steps."""
        return self.detail if isinstance(self.detail, Factor) else None

    @property
    def is_input_read(self) -> bool:
        """Return whether the step is the next-period value itself (no joint read)."""
        f = self.factor
        return f is not None and f.kind == "read" and not f.coords


@dataclass(frozen=True, kw_only=True)
class Schedule:
    """Where a plan's loops go: split axes, a streamed max, and stored steps."""

    loops: tuple[tuple[VarName, int], ...] = ()
    """(axis, width), outermost first."""

    stream: tuple[StepId, int] | None = None
    """A max step and the block width over its action.

    Only the `PlanOptions.schedule` test instrument sets it, so tests can reach
    streamed plans the planner does not choose on small models.
    """

    store: frozenset[StepId] = frozenset()
    """Steps forced out of every loop.

    Only the `PlanOptions.store` test instrument fills it, so tests can reach plans
    the planner does not choose on small models.
    """

    def describe(self) -> str:
        """Return the schedule in one line."""
        parts = [f"loop {a} (width {w})" for a, w in self.loops]
        if self.stream:
            parts.append(f"stream {self.stream[0]} (width {self.stream[1]})")
        if self.store:
            parts.append("store " + ",".join(sorted(self.store)))
        return ", ".join(parts) or "no loops"
