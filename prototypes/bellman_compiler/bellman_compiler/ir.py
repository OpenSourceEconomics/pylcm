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
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Var:
    name: str
    kind: str  # state | action | draw
    values: Any  # grid values (codes for discrete grids)
    discrete: bool
    target: str | None = None  # draws: the target regime they belong to
    law: str = ""

    @property
    def size(self) -> int:
        return int(np.shape(self.values)[0])


@dataclass
class Factor:
    id: str
    kind: str  # term | mask | weight | regime_weight | discount | read
    source: str  # what it was built from, for printing
    scope: tuple[str, ...]
    fn: Callable | None = (
        None  # fn(values: dict[var, scalar], period) -> scalar or (n,) array
    )
    out_var: str | None = None  # weight: the draw over which fn returns probabilities
    table: Any = None  # weight given as data (process transition matrices)
    block: str | None = None  # target regime of a weight / read / regime weight
    read_axes: tuple[str, ...] = ()  # read: IR variable for each axis of V'_target
    facts: tuple[str, ...] = ()
    select: tuple | None = None  # stay/switch candidate: (action, state, value factor)
    bodies: tuple[str, ...] = ()  # names of the functions the factor was composed from
    interp: bool = False  # split read along out_var: fn returns the coordinate
    pinned: bool = False  # split read on a discrete grid (one node, no interpolation)
    coords: tuple = ()  # joint read: (V' axis, coordinate fn, scope, pinned, law name)
    key: Any = (
        None  # shared_draws: equal keys mean equal tables (one build serves both)
    )
    # a process weight pylcm extends beyond the outer nodes (`EdgeRows`):
    # (neighbour row fn, distance fn, in_solve); applied as w + d * (w - neighbour)
    # in a decision (simulated states leave the nodes), in a solve where in_solve
    extend: Any = None

    @property
    def full_scope(self) -> tuple[str, ...]:
        return self.scope + ((self.out_var,) if self.out_var else ())


@dataclass(frozen=True)
class Semiring:
    """The reduction over actions. Expectations always use the weighted sum."""

    name: str
    idempotent: bool  # max(x, x) = x: needed by stay/switch
    scale: float = 0.0  # log-sum-exp temperature
    scale_param: tuple | None = (
        None  # (regime, flat key): the scale is a runtime parameter
    )

    def scale_value(self):
        if self.scale_param is None:
            return self.scale
        from . import params as P

        return P.get(*self.scale_param)

    def describe(self) -> str:
        if self.name == "max":
            return "max-plus"
        s = self.scale_param[1] if self.scale_param else self.scale
        return f"log-sum-exp(scale={s})-plus"


MAX_PLUS = Semiring("max", idempotent=True)


def log_sum_exp(scale: float) -> Semiring:
    return Semiring("logsumexp", idempotent=False, scale=scale)


def log_sum_exp_param(regime: str, key: str) -> Semiring:
    """EV1 taste shocks: log-sum-exp whose scale is the runtime parameter `key`."""
    return Semiring("logsumexp", idempotent=False, scale_param=(regime, key))


@dataclass
class BellmanIR:
    regime: str
    periods: tuple[int, ...]
    vars: dict[str, Var]
    factors: list[Factor]
    states: tuple[str, ...]  # in the order of pylcm's value arrays
    actions: tuple[str, ...]
    blocks: dict[str, tuple[str, ...]]  # target regime -> its draws
    semiring: Semiring = MAX_PLUS
    bodies: dict = field(default_factory=dict)  # function name -> Facts
    exact_scopes: dict = field(
        default_factory=dict
    )  # factor id -> scope from the facts (what the body reads)
    declared_scopes: dict = field(
        default_factory=dict
    )  # factor id -> scope from the declared arguments (what the body may read)
    hooks: dict = field(default_factory=dict)  # front-end callbacks the rules use
    action_semiring: dict = field(
        default_factory=dict
    )  # action -> semiring (default above)
    # actions that must all be eliminated before the others (taste shocks: continuous
    # actions are maxed out before the smoothed max over the discrete ones)
    eliminate_first: tuple[str, ...] = ()
    outer: tuple[str, ...] = ()  # current-period draws, summed outside every action
    # a nonlinear Koopmans aggregator W(utility, CE, args) (Epstein-Zin's CES form):
    # {"fn": the aggregator, "args": {arg: ("param", (regime, flat key)) | ("factor", id)}}.
    # None: the linear W = utility + discount * CE, folded into the max-plus sum
    aggregator: Any = None
    # a nonlinear certainty equivalent: {"ce": the CertaintyEquivalent, "params":
    # {arg: (regime, flat key)}}. The whole joint lottery (every node of every target,
    # weighted by P_target) is reduced in one piece, as GridSearch; None: expectations
    lottery: Any = None

    def semiring_of(self, action: str) -> Semiring:
        return self.action_semiring.get(action, self.semiring)

    notes: list[str] = field(default_factory=list)

    def size(self, scope) -> int:
        return math.prod(self.vars[v].size for v in scope)

    def factor(self, fid: str) -> Factor:
        return next(f for f in self.factors if f.id == fid)

    @property
    def draws(self) -> tuple[str, ...]:
        return tuple(d for ds in self.blocks.values() for d in ds)

    def order(self, scope) -> tuple[str, ...]:
        """Canonical axis order: states, actions, draws."""
        rank = {v: i for i, v in enumerate(self.vars)}
        return tuple(sorted(set(scope), key=rank.__getitem__))

    # ----------------------------------------------------------------- printing

    def pretty(self) -> str:
        lines = [
            f"bellman_ir @{self.regime}  periods {_fmt_periods(self.periods)}  "
            f"semiring {self.semiring.describe()}",
            "",
            "  variables",
        ]
        for v in self.vars.values():
            extra = f"   {v.law}" if v.law else ""
            lines.append(f"    %{v.name:28s} {v.kind:6s} [{v.size}]{extra}")
        lines += ["", "  factors"]
        for f in self.factors:
            facts = ("   {" + "; ".join(f.facts) + "}") if f.facts else ""
            lines.append(f"    {f.id:4s} {f.kind:13s} {f.source}")
            lines.append(f"         scope ({', '.join(f.full_scope)}){facts}")
        terms = [f.id for f in self.factors if f.kind == "term"]
        masks = [f.id for f in self.factors if f.kind == "mask"]
        disc = [f.id for f in self.factors if f.kind == "discount"]
        lines += ["", "  equation", f"    V[{', '.join(self.states)}] ="]
        red = (
            "max"
            if all(self.semiring_of(a).name == "max" for a in self.actions)
            else (
                "lse"
                if all(self.semiring_of(a).name != "max" for a in self.actions)
                else "lse·max"
            )
        )
        lines.append(
            f"      {red}_{{{', '.join(self.actions)}}} [{' & '.join(masks)}] ( "
            + " + ".join(terms)
        )
        for r, draws in self.blocks.items():
            w = [f.id for f in self.factors if f.block == r and f.kind == "weight"]
            p = [
                f.id for f in self.factors if f.block == r and f.kind == "regime_weight"
            ]
            v = [f.id for f in self.factors if f.block == r and f.kind == "read"]
            lines.append(
                f"        + {'*'.join(disc)} * {'*'.join(p)} * "
                f"sum_{{{', '.join(draws)}}} {' * '.join(w + v)}"
            )
        lines[-1] += " )"
        if self.notes:
            lines += ["", "  notes"] + [f"    {n}" for n in self.notes]
        return "\n".join(lines)


def _fmt_periods(periods) -> str:
    periods = list(periods)
    if len(periods) > 2 and periods == list(range(periods[0], periods[-1] + 1)):
        return f"{periods[0]}..{periods[-1]}"
    return ",".join(map(str, periods))
