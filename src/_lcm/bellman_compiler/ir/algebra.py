"""The algebra of the Bellman equation's reductions: semirings and their traits.

Each reduced variable is reduced with one semiring: an action by max-plus (or, under
taste shocks, log-sum-exp-plus), a draw by the expectation (sum-product). Whether a
plan may reorder two reductions is a property of their semirings alone: two adjacent
reductions over different variables may be swapped iff they commute, and a reduction
commutes with another of the same semiring (`max_a max_b = max_b max_a`, and so for
log-sum-exp with one temperature and for sums). Different semirings do not:
`E[max] != max E[]`, and a max does not commute with a smoothed max.

So the legal elimination orders are exactly those reachable from the Bellman
equation's own nesting by swapping adjacent commuting reductions: the orders that keep
every pair of non-commuting reductions in the nesting's order (`order_conflict`).
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp

from _lcm.bellman_compiler.ir import params
from _lcm.typing import QualifiedName
from lcm.typing import FloatND, RegimeName


@dataclass(frozen=True)
class Semiring:
    """A reduction: its operation and the traits the rules read."""

    name: Literal["max", "logsumexp", "sum"]
    """Maximum (max-plus), smoothed maximum (log-sum-exp) or expectation (sum)."""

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
        if self.name == "sum":
            return "the expectation"
        scale = self.scale_param[1] if self.scale_param else self.scale
        return f"log-sum-exp(scale={scale})-plus"


MAX_PLUS = Semiring("max", idempotent=True)

# The reduction over draws. It orders reductions only: no kernel reduces with it.
EXPECTATION = Semiring("sum", idempotent=False)


def log_sum_exp_param(*, regime: RegimeName, key: QualifiedName) -> Semiring:
    """Return the log-sum-exp semiring whose temperature is a runtime parameter."""
    return Semiring("logsumexp", idempotent=False, scale_param=(regime, key))


def commutes(*, a: Semiring, b: Semiring) -> bool:
    """Return whether reductions by `a` and by `b` over different variables commute."""
    return a == b


def order_conflict(
    *, nesting: Sequence[tuple[str, Semiring]], order: Iterable[str]
) -> tuple[str, str] | None:
    """Return the first pair `order` reduces against the nesting, if any.

    Args:
        nesting: Every variable with its semiring, innermost reduction first.
        order: Variables of the nesting in the order they are reduced.

    Returns:
        `(early, late)`: `order` reduces `early` before `late`, the nesting reduces
        `late` inside `early`, and their semirings do not commute. None if every
        pair of non-commuting reductions keeps the nesting's order.
    """
    rank = {v: i for i, (v, _) in enumerate(nesting)}
    semiring = dict(nesting)
    seen: list[str] = []
    for v in order:
        for u in seen:
            if rank[u] > rank[v] and not commutes(a=semiring[u], b=semiring[v]):
                return u, v
        seen.append(v)
    return None


def commuting_runs(
    nesting: Sequence[tuple[str, Semiring]],
) -> tuple[tuple[str, ...], ...]:
    """Return the nesting split into maximal runs of one semiring, innermost first.

    The variables of one run may be reduced jointly; the runs keep their order.
    """
    runs: list[tuple[str, ...]] = []
    last: Semiring | None = None
    for v, s in nesting:
        if runs and last is not None and commutes(a=last, b=s):
            runs[-1] = (*runs[-1], v)
        else:
            runs.append((v,))
        last = s
    return tuple(runs)
