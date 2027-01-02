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
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import jax
import numpy as np

from _lcm.bellman_compiler.ir.algebra import EXPECTATION, MAX_PLUS, Semiring
from _lcm.bellman_compiler.ir.facts import Facts
from _lcm.bellman_compiler.ir.params import ParamAddress, Parametrized, Params
from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.typing import (
    ArgumentTree,
    HostArraySource,
    QualifiedName,
    ReadOnlyHostArray,
)
from lcm.typing import (
    FunctionName,
    ParameterName,
    RegimeName,
    ValueND,
)

# An IR variable: a state, an action, a draw (`<state>'@<target>`) or the members.
type VarName = str

# A factor's id within its IR (`u0`, `c1`, `w2`, `v0`, ...).
type FactorId = str

type VarKind = Literal["state", "action", "draw", "member", "profile"]

# The members axis of a regime with several members: every value-carrying table has
# it, trailing like pylcm's value arrays, and no step reduces it.
MEMBER: VarName = "member~"

# The axis of a regime that chooses with one aggregator and stores another
# (`Decoupled`): slot 0 is the objective, slot 1 the stored value. The max steps carry
# it, and the final step keeps the stored value only.
PROFILE: VarName = "profile~"


def carries_member_axis(members: tuple[str, ...]) -> bool:
    """Return whether a regime's tables carry the `MEMBER` axis.

    pylcm gives every value a trailing members axis, of size 1 for a single. The
    compiler drops it for a single at the kernel boundary and restores it on the way
    out, so a single's plan is the plain one-agent plan with no axis that no step
    reduces. This is the compiler's one condition on how many members a regime has.
    """
    return len(members) > 1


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
type GridValues = ReadOnlyHostArray | ValueND


def read_only_grid(values: HostArraySource) -> ReadOnlyHostArray:
    """Return a copy of a grid's node values on the host that refuses writes."""
    arr = np.array(values)
    arr.flags.writeable = False
    return arr


# What a factor was built from (a function, a law, a read), as printed.
type FactorSource = str

# The values of the variables a factor function reads, by name.
type VarValues = frozendict[VarName, ValueND]

# A period: an int, or a scalar array of any integer width (pylcm may pass int64).
type Period = ValueND | int


@runtime_checkable
class FactorFunction(Protocol):
    """A factor's function of its variables' values, the period and the parameters."""

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        """Every parameter a call reads, each once, in the order a call reads them."""
        ...

    def __call__(
        self, *, values: VarValues, period: Period, params: Params
    ) -> ArgumentTree:
        """Return the factor's value at `values` in `period` under `params`."""
        ...


# The variables a regime function reads, through the DAG (optionally per target).
type ScopeFunction = Callable[..., tuple[VarName, ...]]

# Compose a regime function with the DAG nodes it reads into a factor function.
type ComposeFunction = Callable[..., FactorFunction]

# A joint read's axis: (V' axis, coordinate function, its scope, pinned, law).
type JointCoordinate = tuple[int, FactorFunction, tuple[VarName, ...], bool, str]

# A process weight pylcm extends beyond its outer nodes in the solve: neighbour row
# and distance.
type EdgeExtension = tuple[FactorFunction, FactorFunction]


@dataclass(frozen=True, eq=False, kw_only=True)
class ParetoFunction:
    """The members' Pareto weights as a function of states, period and parameters."""

    fn: FactorFunction
    """Every member's normalized weight at a point, in member order."""

    scope: tuple[VarName, ...]
    """The states the weights read."""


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


@dataclass(frozen=True, eq=False)
class Factor:
    """A factor of the IR: one term, mask, weight, regime weight, discount or read.

    A rule that changes a factor builds a new one (`dataclasses.replace`). Equality is
    identity: plan steps point at the IR's factors, and two factors built apart are
    two tables even when every field agrees.
    """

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

    Applied as `w + d * (w - neighbour)`, when the process asks for it in the solve.
    """

    cell: tuple[jax.ShapeDtypeStruct, ...] = ()
    """For an aggregator's argument: the shape and dtype of each of its leaves at one
    point. The argument may be a tuple or a mapping."""

    @property
    def full_scope(self) -> tuple[VarName, ...]:
        """Return the scope, then the draw a weight returns probabilities over."""
        return self.scope + ((self.out_var,) if self.out_var else ())


@dataclass(frozen=True)
class Aggregator:
    """A Koopmans aggregator `W(utility, CE, args)` that is not a discounted sum."""

    fns: tuple[Parametrized, ...]
    """The aggregator with its parameters bound; of a decoupled regime, the
    objective and then the stored value."""

    args: tuple[tuple[ParameterName, FactorId], ...]
    """The factor of every other argument: a regime function, a state, an action,
    the age or the period."""


@dataclass(frozen=True)
class Lottery:
    """A nonlinear certainty equivalent of the whole joint lottery."""

    ce: CertaintyEquivalent
    """The certainty equivalent."""

    params: frozendict[str, tuple[RegimeName, QualifiedName]]
    """The flat parameter of each of its runtime parameters."""


@dataclass(frozen=True, eq=False)
class LoweringHooks:
    """Front-end callbacks the rewrite rules and the code generator use.

    The callbacks are pure functions of the front end's frozen data. `compose` takes
    the IR's variables (`vars=ir.vars`) from its caller, so a rule's renaming of the
    variables reaches the functions it composes through the IR it passes, not through
    a builder kept alive.
    """

    compose: ComposeFunction
    """Compose a regime function with the DAG nodes it reads, given the variables."""

    scope: ScopeFunction
    """The variables a regime function reads, from its body's facts."""

    declared: ScopeFunction
    """The variables a regime function may read, from its declared arguments."""

    funcs: frozendict[FunctionName, Callable[..., ArgumentTree]]
    """The regime's functions, parameters bound, keyed as in the DAG."""

    variables: frozenset[VarName]
    """The regime's states and actions."""

    inputs_scope: ScopeFunction | None = None
    """The variables a set of a body's inputs reads: states, actions, shock rows."""

    utility: FunctionName = "utility"
    """The name of the regime's utility function."""

    scope_mode: Literal["exact", "declared", "full"] = "exact"
    """Which scopes the scopes rule applied: exact, declared, or the full product."""


@dataclass(frozen=True, eq=False)
class BellmanIR:
    """One regime's Bellman equation, for one group of periods with the same targets.

    A value: the lowering builds it, and each graph rule returns a new one. Equality
    is identity, as for its factors: value equality would compare grids and functions
    field by field, and nothing keys on an IR's content.
    """

    regime: RegimeName
    """The regime."""

    periods: tuple[int, ...]
    """The periods the IR serves."""

    vars: frozendict[VarName, Var]
    """Every variable, in canonical order: states, actions, draws."""

    factors: tuple[Factor, ...]
    """Every factor."""

    states: tuple[VarName, ...]
    """The states, in the order of pylcm's value arrays."""

    actions: tuple[VarName, ...]
    """The actions."""

    axis_order: tuple[VarName, ...]
    """State, action, current draw, member and continuation axes in lowering order."""

    target_order: tuple[RegimeName, ...]
    """Blocks in the order of the reachable targets."""

    blocks: frozendict[RegimeName, tuple[VarName, ...]]
    """Each target regime's draws."""

    semiring: Semiring = MAX_PLUS
    """The default reduction over actions."""

    bodies: frozendict[str, Facts] = frozendict()
    """The facts of every regime function's body."""

    exact_scopes: frozendict[FactorId, tuple[VarName, ...]] = frozendict()
    """Each factor's scope from the facts: what its bodies read."""

    declared_scopes: frozendict[FactorId, tuple[VarName, ...]] = frozendict()
    """Each factor's scope from the declared arguments: what its bodies may read."""

    hooks: LoweringHooks | None = None
    """The front end's callbacks."""

    action_semiring: frozendict[VarName, Semiring] = frozendict()
    """Actions reduced with another semiring than the default."""

    eliminate_first: tuple[VarName, ...] = ()
    """Actions eliminated before all others (taste shocks: the continuous actions)."""

    outer: tuple[VarName, ...] = ()
    """Current-period draws, summed outside every action."""

    aggregator: Aggregator | None = None
    """The Koopmans aggregator; None for `utility + discount * CE`."""

    decoupled: bool = False
    """Whether one aggregator chooses the actions and another is stored (the
    `PROFILE` axis)."""

    lottery: Lottery | None = None
    """A nonlinear certainty equivalent; None for expectations."""

    notes: tuple[str, ...] = ()
    """What the lowering and the rules decided, for printing."""

    members: tuple[str, ...] = ("self",)
    """The regime's members; with several, the tables carry the `MEMBER` axis."""

    pareto: tuple[float, ...] | ParetoFunction = (1.0,)
    """Each member's Pareto weight, normalized as pylcm normalizes it: constants, or
    a function of the variables."""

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

    def reduction_of(self, var: VarName) -> Semiring:
        """Return the semiring that reduces `var` (a draw's: the expectation)."""
        return EXPECTATION if var in self.draws else self.semiring_of(var)

    def size(self, scope: tuple[VarName, ...]) -> int:
        """Return the number of cells of a scope."""
        return math.prod(self.vars[v].size for v in scope)

    def factor(self, fid: FactorId) -> Factor:
        """Return the factor with id `fid`."""
        return next(f for f in self.factors if f.id == fid)

    @property
    def draws(self) -> tuple[VarName, ...]:
        """Return every target's draws."""
        return tuple(d for target in self.target_order for d in self.blocks[target])

    def order(
        self, scope: frozenset[VarName] | tuple[VarName, ...]
    ) -> tuple[VarName, ...]:
        """Return a scope in canonical axis order: states, actions, draws."""
        rank = {v: i for i, v in enumerate(self.axis_order)}
        return tuple(sorted(set(scope), key=rank.__getitem__))  # noqa: MOR006 - the key is each name's own position in axis_order
