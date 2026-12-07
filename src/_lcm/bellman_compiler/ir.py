"""Factor-graph level of the IR: variables, factors and reductions.

The IR of a regime (for one group of periods with the same targets) is

    V[S] = max_{A} ( sum of terms  [masked by the constraints]
                     + beta * sum_r P_r * sum_{D_r} prod(weights of r) * V'_r )

- variables: states S, actions A, and per target regime r the draws D_r (next-period
  variables that are summed out);
- factors: terms (max-plus summands), masks (constraints), weights (probabilities over
  a draw), regime weights P_r, the discount factor and the continuation reads V'_r;
- reductions: one semiring per reduced variable kind (actions: max or log-sum-exp,
  draws: the weighted expectation).

Each factor keeps the bodies it came from, so the rules can read their facts.
"""

import math
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import jax.numpy as jnp
import numpy as np

from _lcm.bellman_compiler import params
from _lcm.bellman_compiler.facts import Facts
from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.typing import ArgumentTree, HostArray, QualifiedName
from lcm.typing import (
    FloatND,
    FunctionName,
    ParameterName,
    RegimeName,
    ValueND,
)

# An IR variable: a state, an action, a draw (`<state>'@<target>`) or the members.
type VarName = str

# A factor's id within its IR (`u0`, `c1`, `w2`, `v0`, ...).
type FactorId = str

type VarKind = Literal["state", "action", "draw", "member"]

# The members axis of a regime with several members: every value-carrying table has
# it, trailing like pylcm's value arrays, and no step reduces it.
MEMBER: VarName = "member~"


def carries_member_axis(members: Iterable[str]) -> bool:
    """Return whether a regime's tables carry the `MEMBER` axis.

    pylcm gives every value a trailing members axis, of size 1 for a single. The
    compiler drops it for a single at the kernel boundary and restores it on the way
    out, so a single's plan is the plain one-agent plan with no axis that no step
    reduces. This is the compiler's one condition on how many members a regime has.
    """
    return len(tuple(members)) > 1


type FactorKind = Literal[
    "term",
    "mask",
    "weight",
    "regime_weight",
    "discount",
    "read",
    "outer_weight",
    "agg_arg",
]

# A variable's grid: its node values (codes for a discrete grid).
type GridValues = HostArray | ValueND

# What a factor was built from (a function, a law, a read), as printed.
type FactorSource = str

# The values of the variables a factor function reads, by name.
type VarValues = Mapping[VarName, ValueND]

# A period: an int, or a scalar array of any integer width (replay passes int64).
type Period = ValueND | int


@runtime_checkable
class FactorFunction(Protocol):
    """A factor's function of its variables' values and the period."""

    def __call__(self, *, values: VarValues, period: Period) -> ArgumentTree:
        """Return the factor's value at `values` in `period`."""
        ...


# The variables a regime function reads, through the DAG (optionally per target).
type ScopeFunction = Callable[..., tuple[VarName, ...]]

# Compose a regime function with the DAG nodes it reads into a factor function.
type ComposeFunction = Callable[..., FactorFunction]

# A joint read's axis: (V' axis, coordinate function, its scope, pinned, law).
type JointCoordinate = tuple[int, FactorFunction, tuple[VarName, ...], bool, str]

# A process weight pylcm extends beyond its outer nodes: neighbour row, distance,
# and whether the extension applies in the solve.
type EdgeExtension = tuple[FactorFunction, FactorFunction, bool]


@dataclass(frozen=True)
class StaySwitch:
    """A term `sign * where(a != b, value, 0)` whose value reads neither `a` nor `b`."""

    a: VarName
    """One side of the comparison."""

    b: VarName
    """The other side."""

    value: FactorFunction
    """The switch cost."""

    value_scope: tuple[VarName, ...]
    """The variables the switch cost reads."""

    sign: int
    """The term's sign in the utility."""


@dataclass(frozen=True)
class Var:
    """A variable of the IR."""

    name: VarName
    """The variable's name."""

    kind: VarKind
    """Whether the variable is a state, an action or a draw."""

    values: GridValues
    """The grid's node values (codes for a discrete grid)."""

    discrete: bool
    """Whether the grid is discrete (integer codes)."""

    target: RegimeName | None = None
    """For a draw: the target regime it belongs to."""

    law: str = ""
    """For a draw: what it draws (shown when printing the IR)."""

    @property
    def size(self) -> int:
        """Return the number of nodes."""
        return int(np.shape(self.values)[0])


@dataclass
class Factor:
    """A factor of the IR: one term, mask, weight, regime weight, discount or read."""

    id: FactorId
    """The factor's id."""

    kind: FactorKind
    """What the factor contributes to the Bellman equation."""

    source: FactorSource
    """What the factor was built from, for printing."""

    scope: tuple[VarName, ...]
    """The variables the factor's function reads."""

    fn: FactorFunction | None = None
    """The factor's function; a weight returns probabilities over `out_var`."""

    out_var: VarName | None = None
    """For a weight: the draw it returns probabilities over."""

    block: RegimeName | None = None
    """The target regime of a weight, read or regime weight."""

    read_axes: tuple[VarName, ...] = ()
    """For a read: the IR variable of each axis of the target's value function."""

    facts: tuple[str, ...] = ()
    """The facts of the bodies the factor was composed from, for printing."""

    select: StaySwitch | None = None
    """For a term: its stay/switch form, if it has one."""

    bodies: tuple[FunctionName, ...] = ()
    """The regime functions the factor was composed from."""

    interp: bool = False
    """For a weight: a split read along `out_var`; `fn` returns the coordinate."""

    pinned: bool = False
    """For a split read: the target grid is discrete (one node, no interpolation)."""

    coords: tuple[JointCoordinate, ...] = ()
    """For a joint read: the coordinate of each interpolated axis."""

    key: Hashable | None = None
    """For a weight: equal keys mean equal tables (one build serves both)."""

    extend: EdgeExtension | None = None
    """For a process weight: pylcm's extension beyond the outer nodes.

    Applied as `w + d * (w - neighbour)` in a decision, where simulated states leave
    the nodes, and in a solve when the process asks for it.
    """

    @property
    def full_scope(self) -> tuple[VarName, ...]:
        """Return the scope, then the draw a weight returns probabilities over."""
        return self.scope + ((self.out_var,) if self.out_var else ())


@dataclass(frozen=True)
class Semiring:
    """The reduction over actions. Expectations always use the weighted sum."""

    name: Literal["max", "logsumexp"]
    """Maximum (max-plus) or smoothed maximum (log-sum-exp)."""

    idempotent: bool
    """Whether `max(x, x) = x`; stay/switch needs it."""

    scale: float = 0.0
    """The log-sum-exp temperature, when it is a constant."""

    scale_param: tuple[RegimeName, QualifiedName] | None = None
    """The log-sum-exp temperature's parameter, when it is a runtime parameter."""

    def scale_value(self) -> float | FloatND:
        """Return the temperature, read from the current parameters if one."""
        if self.scale_param is None:
            return self.scale
        return jnp.asarray(
            params.get(regime=self.scale_param[0], key=self.scale_param[1])
        )

    def describe(self) -> str:
        """Return the semiring's name for printing."""
        if self.name == "max":
            return "max-plus"
        scale = self.scale_param[1] if self.scale_param else self.scale
        return f"log-sum-exp(scale={scale})-plus"


MAX_PLUS = Semiring("max", idempotent=True)


def log_sum_exp_param(*, regime: RegimeName, key: QualifiedName) -> Semiring:
    """Return the log-sum-exp semiring whose temperature is a runtime parameter."""
    return Semiring("logsumexp", idempotent=False, scale_param=(regime, key))


type AggregatorArgument = (
    tuple[Literal["param"], tuple[RegimeName, QualifiedName]]
    | tuple[Literal["factor"], FactorId]
)


@dataclass(frozen=True)
class Aggregator:
    """A nonlinear Koopmans aggregator `W(utility, CE, args)` (Epstein-Zin's CES)."""

    fn: Callable[..., ValueND]
    """The aggregator."""

    args: Mapping[ParameterName, AggregatorArgument]
    """Every argument besides utility and CE: a parameter or a factor."""


@dataclass(frozen=True)
class Lottery:
    """A nonlinear certainty equivalent of the whole joint lottery."""

    ce: CertaintyEquivalent
    """The certainty equivalent."""

    params: Mapping[str, tuple[RegimeName, QualifiedName]]
    """The flat parameter of each of its runtime parameters."""


@dataclass
class LoweringHooks:
    """Front-end callbacks the rewrite rules and the code generator use."""

    compose: ComposeFunction
    """Compose a regime function with the DAG nodes it reads."""

    scope: ScopeFunction
    """The variables a regime function reads, from its body's facts."""

    declared: ScopeFunction
    """The variables a regime function may read, from its declared arguments."""

    funcs: Mapping[FunctionName, Callable[..., ArgumentTree]]
    """The regime's functions, parameters bound, keyed as in the DAG."""

    variables: frozenset[VarName]
    """The regime's states and actions."""

    utility: FunctionName = "utility"
    """The name of the regime's utility function."""

    scope_mode: Literal["exact", "declared", "full"] = "exact"
    """Which scopes the scopes rule applied: exact, declared, or the full product."""

    chunk_workspace: dict[str, int] = field(default_factory=dict)
    """Each step's chunk workspace in bytes, measured by the code generator."""


@dataclass
class BellmanIR:
    """One regime's Bellman equation, for one group of periods with the same targets."""

    regime: RegimeName
    """The regime."""

    periods: tuple[int, ...]
    """The periods the IR serves."""

    vars: dict[VarName, Var]
    """Every variable, in canonical order: states, actions, draws."""

    factors: list[Factor]
    """Every factor."""

    states: tuple[VarName, ...]
    """The states, in the order of pylcm's value arrays."""

    actions: tuple[VarName, ...]
    """The actions."""

    blocks: dict[RegimeName, tuple[VarName, ...]]
    """Each target regime's draws."""

    semiring: Semiring = MAX_PLUS
    """The default reduction over actions."""

    bodies: dict[str, Facts] = field(default_factory=dict)
    """The facts of every regime function's body."""

    exact_scopes: dict[FactorId, tuple[VarName, ...]] = field(default_factory=dict)
    """Each factor's scope from the facts: what its bodies read."""

    declared_scopes: dict[FactorId, tuple[VarName, ...]] = field(default_factory=dict)
    """Each factor's scope from the declared arguments: what its bodies may read."""

    hooks: LoweringHooks | None = None
    """The front end's callbacks."""

    action_semiring: dict[VarName, Semiring] = field(default_factory=dict)
    """Actions reduced with another semiring than the default."""

    eliminate_first: tuple[VarName, ...] = ()
    """Actions eliminated before all others (taste shocks: the continuous actions)."""

    outer: tuple[VarName, ...] = ()
    """Current-period draws, summed outside every action."""

    aggregator: Aggregator | None = None
    """A nonlinear Koopmans aggregator; None for `utility + discount * CE`."""

    lottery: Lottery | None = None
    """A nonlinear certainty equivalent; None for expectations."""

    notes: list[str] = field(default_factory=list)
    """What the lowering and the rules decided, for printing."""

    members: tuple[str, ...] = ("self",)
    """The regime's members; with several, the tables carry the `MEMBER` axis."""

    pareto: tuple[float, ...] = (1.0,)
    """Each member's Pareto weight, normalized as pylcm normalizes it."""

    keep: tuple[VarName, ...] = ()
    """Actions and draws the plan does not reduce: they stay axes of its output.

    A composition action's rule reads the stay problem before its choice (the
    members' values at every action, each current-shock row), so its sub-problems keep
    those axes and the rule reduces them.
    """

    @property
    def collective(self) -> bool:
        """Return whether the regime has several members (the `MEMBER` axis)."""
        return carries_member_axis(self.members)

    @property
    def value_axes(self) -> tuple[VarName, ...]:
        """Return the axes of the regime's value: its states, then its members."""
        return (*self.states, MEMBER) if self.collective else self.states

    @property
    def output_axes(self) -> tuple[VarName, ...]:
        """Return the axes of the plan's output: the value's, then the kept axes."""
        return (*self.value_axes, *self.keep)

    def semiring_of(self, action: VarName) -> Semiring:
        """Return the semiring that reduces `action`."""
        return self.action_semiring.get(action, self.semiring)

    def size(self, scope: Iterable[VarName]) -> int:
        """Return the number of cells of a scope."""
        return math.prod(self.vars[v].size for v in scope)

    def factor(self, fid: FactorId) -> Factor:
        """Return the factor with id `fid`."""
        return next(f for f in self.factors if f.id == fid)

    @property
    def draws(self) -> tuple[VarName, ...]:
        """Return every target's draws."""
        return tuple(d for ds in self.blocks.values() for d in ds)

    def order(self, scope: Iterable[VarName]) -> tuple[VarName, ...]:
        """Return a scope in canonical axis order: states, actions, draws."""
        rank = {v: i for i, v in enumerate(self.vars)}
        return tuple(sorted(set(scope), key=rank.__getitem__))
