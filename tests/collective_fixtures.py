"""Collective-regime models shared by the collective-regime tests.

Every factory returns a model small enough that its whole solution is an exact
small-integer expression, so a test can assert the value itself rather than the
absence of NaN. Each factory's hand computation is stated in its docstring and
the resulting arrays are published as module constants.

The economics are the same throughout: a two-member household choosing
between work and leisure, where the wife `f` values her own leisure and the
husband `m` values household consumption. The household maximizes the equally
weighted scalarization $O = (Q^f + Q^m) / 2$ and each partner reads off their
OWN value at that shared argmax, so the two member slices genuinely
differ and neither equals $O$.

A collective regime's stored value function carries one axis per solve state
plus one trailing member axis.
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import TypeGuard, Unpack

import jax.numpy as jnp
import pytest

from _lcm.solution import backward_induction
from _lcm.solution.contract import SolvedPolicies
from _lcm.typing import RegimeName, SimulationPolicy
from lcm import (
    AgeGrid,
    CollectiveUtility,
    DiscreteGrid,
    InitialNodes,
    LinSpacedGrid,
    Model,
    NormalIIDProcess,
    Regime,
    categorical,
)
from lcm._solver_api.entries import _LazyEntry
from lcm.solver_api import KernelOutput
from lcm.solvers import GridSearch
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    FloatND,
    IntND,
    ScalarInt,
)
from tests.solution.test_solution_result import _KernelKwargs

# Nested `{regime: {function: {parameter: value}}}` params, as `solve` takes them.
type ParamsDict = dict[str, dict[str, dict[str, float]]]

# Flat `{state_name: column}` initial conditions, plus the `regime_id` column.
type InitialConditions = dict[str, FloatND | IntND]


@contextmanager
def recorded_dissolution_flags() -> Generator[dict[int, dict[RegimeName, BoolND]]]:
    """Record each collective kernel's dissolved cells while a solve runs.

    A collective kernel writes the `-inf` sentinel into every member's value
    on the state cells whose household action set is empty; solve publishes no
    separate flag. The recorded flag `D` is `True` where every member slice
    is `-inf`, so a feasible cell whose best value is itself `-inf` would also
    count; the models these tests solve have none. The yielded mapping fills in,
    by period and regime, as the solve runs.
    """
    flags: dict[int, dict[RegimeName, BoolND]] = {}
    original = backward_induction._run_period_kernel

    def recording(**kwargs: Unpack[_KernelKwargs]) -> KernelOutput:
        output = original(**kwargs)
        if kwargs["regime"].members != ("self",):
            flags.setdefault(kwargs["period"], {})[kwargs["regime_name"]] = jnp.all(
                jnp.isneginf(output.value), axis=-1
            )
        return output

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(backward_induction, "_run_period_kernel", recording)
        yield flags


@categorical(ordered=True)
class Work:
    """The single binary action every collective regime here offers."""

    leisure: ScalarInt  # code 0
    work: ScalarInt  # code 1


@categorical(ordered=False)
class CoupleRegimeId:
    """Regime ids of every collective model in this module."""

    couple: ScalarInt  # code 0
    couple_terminal: ScalarInt  # code 1


@categorical(ordered=False)
class ShockRegimeId:
    """Regime ids of the shocked singleton model."""

    shocked: ScalarInt  # code 0
    shocked_terminal: ScalarInt  # code 1


# Discount factor every factory's params dict supplies.
DISCOUNT_FACTOR = 0.95

# Three periods: the source regime is active at age 0, the terminal from age 1.
AGES = AgeGrid(start=0, inclusive_stop=2, step="Y")

# The collective regimes' only continuous state.
WAGE_GRID = LinSpacedGrid(start=8.0, stop=40.0, n_points=2)

# `WAGE_GRID`'s two nodes, so initial conditions can name them directly.
WAGE_GRID_POINTS = (8.0, 40.0)

# Payoff of the shocked singleton model's stateless terminal regime.
SHOCKED_TERMINAL_PAYOFF = 4.0

# The IID shock of `make_shocked_singleton_model`.
WAGE_SHOCK = NormalIIDProcess(n_points=5, gauss_hermite=True, mu=0.0, sigma=2.0)

# `make_two_member_model`'s value functions, indexed (wage, member).
TWO_MEMBER_V_PERIOD_0 = ((46.0, 92.0), (78.0, 156.0))
TWO_MEMBER_V_TERMINAL = ((30.0, 0.0), (40.0, 80.0))

# `make_stateless_collective_target_model`'s value functions. The terminal one
# carries the member axis alone, the period-0 one (wage, member).
STATELESS_TARGET_V_TERMINAL = (10.0, 0.0)
STATELESS_TARGET_V_PERIOD_0 = ((39.5, 0.0), (49.5, 80.0))


def make_two_member_model() -> tuple[Model, ParamsDict]:
    """Build a two-member collective model over one 2-point wage state.

    `couple` is active at age 0 and transitions with probability one into
    `couple_terminal`, active from age 1 on. Both regimes carry the members
    `("f", "m")` and the same 2-point `wage` grid, so each stored value function
    has one wage axis plus the trailing member axis, shape `(2, 2)`.

    Hand computation, wage grid $\\{8, 40\\}$, $\\beta = 0.95$, and
    `next_wage = 40 * work + 8 * (1 - work)`:

    - Terminal, myopic argmax of $O$: at wage 8 leisure wins with $(30, 0)$;
      at wage 40 work wins with $(40, 80)$.
    - Period 0, $Q^s = u^s + 0.95 V'^s$: at wage 8 work wins with $(46, 92)$,
      at wage 40 work wins with $(78, 156)$. The continuation flips the low-wage
      argmax, so a dropped continuation is visible in the value.

    Returns:
        Tuple of the model and the params dict that solves it.

    """
    couple = Regime(
        states={"wage": WAGE_GRID},
        state_transitions={"wage": _next_wage},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={
            "utility": CollectiveUtility(
                utilities={"m": _utility_m, "f": _utility_f}, tie_order=("f", "m")
            )
        },
    )
    couple_terminal = Regime(
        states={"wage": WAGE_GRID},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={
            "utility": CollectiveUtility(
                utilities={"m": _utility_m, "f": _utility_f}, tie_order=("f", "m")
            )
        },
    )
    model = Model(
        regimes={"couple": couple, "couple_terminal": couple_terminal},
        ages=AGES,
        regime_id_class=CoupleRegimeId,
        initial_nodes={0: "couple"},
        edges={"couple": {"couple_terminal": 0}},
    )
    return model, _couple_params()


def make_stateless_collective_target_model() -> tuple[Model, ParamsDict]:
    """Build a collective model whose only target carries no state.

    `couple` is the same two-member wage regime as in
    `make_two_member_model`, but it transitions with probability one into a
    collective terminal regime declaring `states={}`. That target's value
    function is rank one — the member axis alone — with no state to
    interpolate at, and its value still belongs in the continuation.

    Hand computation, $\\beta = 0.95$:

    - Terminal: work gives $(10, 0)$ with $O = 5$, leisure gives $(0, 5)$ with
      $O = 2.5$, so the terminal value is $(10, 0)$.
    - Period 0, $Q^s = u^s + 0.95 \\cdot (10, 0)^s$: at wage 8 leisure wins with
      $(39.5, 0)$; at wage 40 work wins with $(49.5, 80)$.

    Dropping the continuation entirely would leave the flow payoffs at the same
    argmaxes, $((30, 0), (40, 80))$, which is why the terminal payoff is chosen
    small enough not to move either argmax.

    Returns:
        Tuple of the model and the params dict that solves it.

    """
    couple = Regime(
        states={"wage": WAGE_GRID},
        state_transitions={"wage": _next_wage},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={
            "utility": CollectiveUtility(
                utilities={"m": _utility_m, "f": _utility_f}, tie_order=("f", "m")
            )
        },
    )
    couple_terminal = Regime(
        states={},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={
            "utility": CollectiveUtility(
                utilities={"m": _stateless_utility_m, "f": _stateless_utility_f},
                tie_order=("f", "m"),
            )
        },
    )
    model = Model(
        regimes={"couple": couple, "couple_terminal": couple_terminal},
        ages=AGES,
        regime_id_class=CoupleRegimeId,
        initial_nodes={0: "couple"},
        edges={"couple": {"couple_terminal": 0}},
    )
    return model, _couple_params()


def make_shocked_singleton_model() -> tuple[Model, ParamsDict]:
    """Build a singleton model whose only state is an IID shock.

    `shocked` declares `wage_shock` as a `NormalIIDProcess` that enters its own
    utility, so the stored value function carries the shock's axis.
    `shocked_terminal` declares no state and pays a constant, so the
    continuation is live.

    Hand computation: work pays $10 + \\varepsilon$ and leisure pays nothing, and
    $10 + \\varepsilon > 0$ at every node of a $\\sigma = 2$ shock, so work is
    chosen everywhere and the period-0 value is
    $E[10 + \\varepsilon] + 0.95 \\cdot 4 = 13.8$.

    Returns:
        Tuple of the model and the params dict that solves it.

    """
    shocked = Regime(
        states={"wage_shock": WAGE_SHOCK},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions={"utility": _shock_utility},
    )
    shocked_terminal = Regime(
        functions={"utility": _shocked_terminal_utility},
    )
    model = Model(
        regimes={"shocked": shocked, "shocked_terminal": shocked_terminal},
        ages=AGES,
        regime_id_class=ShockRegimeId,
        initial_nodes={0: "shocked"},
        edges={"shocked": {"shocked_terminal": 0}},
    )
    params: ParamsDict = {
        "shocked": {"koopmans_aggregator": {"discount_factor": DISCOUNT_FACTOR}},
        "shocked_terminal": {},
    }
    return model, params


def wage_shock_nodes() -> FloatND:
    """Return `WAGE_SHOCK`'s quadrature nodes at the ambient float precision.

    `make_shocked_singleton_initial_conditions` seeds agent `i` at node
    `i % 5`, so a test computing that agent's expected utility reads the node
    from here rather than hardcoding a value only one precision can represent.

    Returns:
        Array of the five nodes, in the process's own order.

    """
    return WAGE_SHOCK.to_jax()


# Shares the tied household of `make_tied_shares_model` chooses from.
SHARE_GRID_POINTS = (0.0, 0.25, 0.5, 0.75, 1.0)


@categorical(ordered=False)
class SharesRegimeId:
    """Regime id of `make_tied_shares_model`."""

    couple: ScalarInt


def make_tied_shares_model(
    *, action_order: tuple[str, str], solver: GridSearch | None = None
) -> Model:
    """Build a one-period, stateless household whose every feasible action ties.

    Two members split one unit: actions `a` and `b` on `SHARE_GRID_POINTS` with
    `a + b == 1`, `u_f = a`, `u_m = b`, equal weights. The objective is `1/2` at
    every feasible action, so the household's tie rule alone decides: `f`, the
    first declared member, values `a = 1` most, which gives `V = (1, 0)` whatever
    the order the two actions are declared in.

    Args:
        action_order: The order in which `a` and `b` are declared.
        solver: The regime's solver; `GridSearch` when omitted.

    Returns:
        The model, whose only regime is `couple`.

    """
    grid = DiscreteGrid(values=jnp.asarray(SHARE_GRID_POINTS))
    couple = Regime(
        actions=dict.fromkeys(action_order, grid),
        functions={
            "utility": CollectiveUtility(
                utilities={"m": _share_utility_m, "f": _share_utility_f},
                tie_order=("f", "m"),
            )
        },
        constraints={"shares_sum_to_one": _shares_sum_to_one},
        solver=GridSearch() if solver is None else solver,
    )
    return Model(
        regimes={"couple": couple},
        regime_id_class=SharesRegimeId,
        n_periods=1,
        initial_nodes=InitialNodes(by_period={0: ("couple",)}),
        edges={},
    )


def make_couple_initial_conditions(*, n_agents: int = 2) -> InitialConditions:
    """Build initial conditions for the collective models in this module.

    Every agent starts at age 0 in `couple`, with wages cycling through
    `WAGE_GRID_POINTS` so that consecutive agents sit on different nodes.

    Args:
        n_agents: Number of agents to simulate.

    Returns:
        Dict of `wage`, `age` and `regime_id` columns, each of length
        `n_agents`.

    """
    wages = [
        WAGE_GRID_POINTS[index % len(WAGE_GRID_POINTS)] for index in range(n_agents)
    ]
    return {
        "wage": jnp.asarray(wages),
        "age": jnp.zeros(n_agents),
        "regime_id": jnp.full(n_agents, CoupleRegimeId.couple, dtype=jnp.int32),
    }


def make_shocked_singleton_initial_conditions(
    *, n_agents: int = 2
) -> InitialConditions:
    """Build initial conditions for `make_shocked_singleton_model`.

    Every agent starts at age 0 in `shocked`, seeded at a node of
    `WAGE_SHOCK` — agent `i` at `wage_shock_nodes()[i % 5]` — so a test
    can state each agent's realized utility from the node it was given.

    Args:
        n_agents: Number of agents to simulate.

    Returns:
        Dict of `wage_shock`, `age` and `regime_id` columns, each of length
        `n_agents`.

    """
    nodes = wage_shock_nodes()
    return {
        "wage_shock": jnp.asarray(
            [nodes[index % len(nodes)] for index in range(n_agents)]
        ),
        "age": jnp.zeros(n_agents),
        "regime_id": jnp.full(n_agents, ShockRegimeId.shocked, dtype=jnp.int32),
    }


def _couple_params() -> ParamsDict:
    """Return the params dict every `couple` / `couple_terminal` model takes."""
    return {
        "couple": {"koopmans_aggregator": {"discount_factor": DISCOUNT_FACTOR}},
        "couple_terminal": {},
    }


def _utility_f(*, wage: ContinuousState, work: DiscreteAction) -> FloatND:
    """Wife: values her own leisure highly, also sees household consumption."""
    return wage * work + 30.0 * (1.0 - work)


def _utility_m(*, wage: ContinuousState, work: DiscreteAction) -> FloatND:
    """Husband: values household consumption, indifferent to leisure."""
    return 2.0 * (wage * work)


def _stateless_utility_f(work: DiscreteAction) -> FloatND:
    """Wife's payoff in the stateless terminal regime: 10 for work, 0 for leisure."""
    return 10.0 * work


def _stateless_utility_m(work: DiscreteAction) -> FloatND:
    """Husband's payoff in the stateless terminal regime: 5 for leisure, 0 for work."""
    return 5.0 * (1.0 - work)


def _share_utility_f(a: DiscreteAction) -> FloatND:
    """Member `f` values its own share."""
    return a


def _share_utility_m(b: DiscreteAction) -> FloatND:
    """Member `m` values its own share."""
    return b


def _shares_sum_to_one(*, a: DiscreteAction, b: DiscreteAction) -> BoolND:
    """The two shares exhaust one unit."""
    return a + b == 1.0


def _next_wage(work: DiscreteAction) -> ContinuousState:
    """Deterministic wage law: working today yields the high wage tomorrow."""
    return 40.0 * work + 8.0 * (1.0 - work)


def _shock_utility(*, wage_shock: ContinuousState, work: DiscreteAction) -> FloatND:
    """Working earns the base wage plus the shock; leisure earns nothing."""
    return work * (10.0 + wage_shock)


def _shocked_terminal_utility() -> FloatND:
    """Constant terminal payoff, so the shocked regime has a live continuation."""
    return jnp.asarray(SHOCKED_TERMINAL_PAYOFF)


def policies_not_on_disk(
    policies: SolvedPolicies,
) -> TypeGuard[frozendict[int, frozendict[RegimeName, SimulationPolicy]]]:
    """Whether every policy a solve returned is the policy, none a disk entry."""
    return not any(
        isinstance(policy, _LazyEntry)
        for regime_to_policy in policies.values()
        for policy in regime_to_policy.values()
    )
