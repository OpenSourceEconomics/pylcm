"""Declarations a regime makes about collective choice.

Five objects, each declared inside a slot that already exists:
`CollectiveUtility` and its `ParetoObjective` in a regime's
`functions["utility"]`, and a `Gate` with member routes in the `gates` of the
source's `Transition` in `Model(edges=...)`. `ProjectedRegimeValue` is the
reference a route's fallback names — a reading of another regime's value in the
period a gated row lands in.
"""

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from beartype import beartype

from _lcm.beartype_conf import REGIME_CONF
from _lcm.entry_validation import check_fields_first
from _lcm.typing import RegimeName, StateName
from _lcm.utils.containers import ensure_containers_are_immutable
from lcm.exceptions import GateReadsValueError, RegimeInitializationError
from lcm.phased import Phased
from lcm.typing import MemberName, UserFunction

type ParetoNormalization = Literal["pointwise", "none"]


@check_fields_first(fields=("weights",), error=RegimeInitializationError)
@beartype(conf=REGIME_CONF)
@dataclass(frozen=True, kw_only=True)
class ParetoObjective:
    r"""The Pareto scalarization of a collective regime's member action values.

    A collective regime takes one action for everybody, and this declares how
    the members' action values are traded off in taking it:

    ```{math}
        a^*(x) = \arg\max_{a\,:\,F(x,a)} \sum_\kappa \lambda_\kappa(x)\, Q^\kappa(x, a),
        \qquad V^\kappa(x) = Q^\kappa(x, a^*(x)).
    ```

    Declaring it rather than writing the sum as an ordinary function is what
    lets the engine own what a Pareto weight means: one per member, finite
    and non-negative, with a strictly positive total, normalized cell by cell,
    and multiplied in zero-safely — so a member carrying no weight cannot
    decide the members' choice through an admissible `-inf` of her own.

    Omit it (the regime's default) for equal weights.
    """

    weights: Mapping[str, UserFunction | float]
    r"""One weight $\lambda_\kappa$ per member, keyed by member name.

    A `float` is a constant. A callable is a function of the regime's STATES
    and of `period` / `age`; every other argument it names becomes a free
    scalar parameter under the regime's `pareto_objective` key in
    `get_params_template()`, so a weight is estimated like anything else. Note
    what that means for a name collision: an argument spelled like one of the
    regime's other functions does NOT receive that function's output — it
    becomes a parameter you must supply. A weight may not read an action: a
    weight that varies with the choice states a different objective per
    candidate, whose maximizer is a Pareto optimum of no fixed weighting.
    """

    normalization: ParetoNormalization = "pointwise"
    """How the declared weights are turned into the weights actually used.

    - `"pointwise"` (the default) divides by the total at each cell, so the
      weights sum to one wherever the objective is evaluated and a
      state-dependent declaration keeps one scale across the grid.
    - `"none"` uses the declared weights as they stand. The scalarization is
      then not on the members' own scale, and comparing values across
      cells whose totals differ compares different objectives.
    """

    def __post_init__(self) -> None:
        weights = {
            name: weight if callable(weight) else float(weight)
            for name, weight in self.weights.items()
        }
        object.__setattr__(self, "weights", ensure_containers_are_immutable(weights))
        if self.normalization not in {"pointwise", "none"}:
            msg = (
                f"`ParetoObjective.normalization` is {self.normalization!r}, "
                'which is neither "pointwise" nor "none".'
            )
            raise ValueError(msg)


@check_fields_first(fields=("projection",), error=RegimeInitializationError)
@beartype(conf=REGIME_CONF)
@dataclass(frozen=True, kw_only=True)
class ProjectedRegimeValue:
    """Another regime's value in the period a gated row lands in.

    Declared as a `Gate` route's `fallback`. The reference regime's value
    function in the target's period — already solved when the source decides —
    is interpolated at the projected coordinates with the machinery the
    continuation uses. The projection maps the TARGET regime's grid onto the
    reference regime's states, receives that target fold's `period` / `age`,
    and its free arguments are collected as that edge's own parameters.
    """

    regime: RegimeName
    """Name of the reference regime whose value is read.

    Must be another regime of the model, active in every period the gated
    target is reached. No transition edge into it is required — a reference read
    works across otherwise unconnected regime "islands".
    """

    projection: Mapping[StateName, UserFunction]
    """One entry per state of the REFERENCE regime: `state name -> function`.

    The reference value is interpolated at the resulting coordinates — linear
    on continuous axes, lookup on discrete axes.
    """

    member: str | None = None
    """Which member's value to read from a collective reference regime.

    Required when the reference regime is collective (its value carries a
    member axis); must be `None` when it is a singleton.
    """

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "projection", ensure_containers_are_immutable(self.projection)
        )


@check_fields_first(fields=("utilities", "tie_order"), error=RegimeInitializationError)
@beartype(conf=REGIME_CONF)
@dataclass(frozen=True, kw_only=True)
class CollectiveUtility:
    """A collective regime's members and how their values are traded off.

    Declared as the regime's `functions={"utility": CollectiveUtility(...)}`,
    which is what makes the regime collective: the `utilities` keys ARE its
    members. Their order is named once, in `tie_order`; the order in which the
    `utilities` keys are written means nothing.

    The members take one action together. They maximize `objective`
    over the feasible actions and reads off each member's own action value
    at that common choice.

    The declaration stays in the regime's raw `functions["utility"]` slot.
    Construction derives `members` and `pareto_objective`,
    while the engine reads `Regime.decomposed_functions`. That view emits every
    nondelegated body and any delegated body already supplied; model
    finalization requires one `utility_<s>` entry per member after
    model-level declarations are merged.
    """

    utilities: Mapping[str, UserFunction | Phased | None]
    """One flow-utility per member, keyed by member name.

    `"self"` is not a valid key: it names the single member of a regime
    declared with a plain utility function.

    Three ways to name a member's utility, and the keys are the members
    either way:

    - a function — the ordinary case;
    - a `Phased` — the utility the regime is solved against differs from the
      one simulation realizes;
    - `None` — the body arrives from elsewhere, under the regime's own
      `utility_<s>` entry. That is what lets a model declare a common utility
      at the model level and still name its members here; a member left
      undeclared in both places is an error naming the entry that is missing.
    """

    tie_order: tuple[MemberName, ...] = ()
    """The members in the order that orders the member axis and breaks ties.

    Required with two or more members, and then each member is named exactly
    once. The order fixes:

    - the trailing member axis of the regime's value function and of every
      published array;
    - the tie rule of the members' joint choice: among the maximizers of the
      objective, the actions the first member values most, then the second,
      and so on.

    With one member it may be omitted.
    """

    objective: ParetoObjective | None = None
    """How the members' action values are scalarized into one objective.

    `None` (the default) weights them equally. A `ParetoObjective` declares the
    weights, and declaring them rather than writing the sum as an ordinary
    function is what lets the engine own what a Pareto weight means — one per
    member, finite and non-negative, with a strictly positive total,
    normalized cell by cell, and multiplied in zero-safely.
    """

    def __post_init__(self) -> None:
        if not self.utilities:
            raise RegimeInitializationError(
                "A `CollectiveUtility` declares the members of a regime, so it "
                "needs at least one member: `utilities` may not be empty."
            )
        if "self" in self.utilities:
            raise RegimeInitializationError(
                "A `CollectiveUtility` may not name a member 'self': that name "
                "is reserved for the single member of a regime declared with a "
                "plain utility function. Name the members otherwise."
            )
        object.__setattr__(
            self, "utilities", ensure_containers_are_immutable(self.utilities)
        )
        if not self.tie_order and len(self.utilities) == 1:
            (only_member,) = self.utilities
            object.__setattr__(self, "tie_order", (only_member,))
        _fail_if_tie_order_is_no_permutation(
            tie_order=self.tie_order, members=frozenset(self.utilities)
        )


@beartype(conf=REGIME_CONF)
@dataclass(frozen=True, kw_only=True)
class MemberRoute:
    """Where one source member goes on each branch of a gated transition.

    A route owns four destinations, and simulation carries all four: the open
    branch's regime (the transition's own key) and role
    (`target_member`), and the closed branch's regime and role
    (`fallback.regime` and `fallback.member`). A row landing in a
    singleton regime carries no role.
    """

    fallback: ProjectedRegimeValue | Phased[ProjectedRegimeValue, ProjectedRegimeValue]
    """The gate-closed branch: a reference regime's value in the landing period,
    at a projection from the TARGET regime's grid.

    A bare `ProjectedRegimeValue` is both what the branch is worth and where it
    puts a row. `Phased(solve=..., simulate=...)` separates them, because what
    a member expects from leaving and what a transfer hands it are two
    objects:

    - the SOLVE leg prices the source's decision;
    - the SIMULATE leg supplies the regime, the role and the state coordinates
      a routed row actually lands on.

    Both sides must be `ProjectedRegimeValue`, and each is validated against
    the phase that reads it.

    `solve_fallback` and `simulate_fallback` read either form as the
    `ProjectedRegimeValue` of their phase, so `route.simulate_fallback.regime`
    needs no narrowing. The field itself keeps the union: a route read back
    from `model.graph.laws` or `model.declared_transitions` is looked up by
    regime name, so its type cannot carry which form that one route declared.
    """

    target_member: str | None = None
    """The gate-open branch's role — one of the target's members, or
    `None` for a singleton target."""

    @property
    def solve_fallback(self) -> ProjectedRegimeValue:
        """The reference whose value the gate-closed branch is priced at."""
        return (
            self.fallback.solve if isinstance(self.fallback, Phased) else self.fallback
        )

    @property
    def simulate_fallback(self) -> ProjectedRegimeValue:
        """The reference a routed row's regime, role and states come from."""
        return (
            self.fallback.simulate
            if isinstance(self.fallback, Phased)
            else self.fallback
        )

    @property
    def fallback_is_phased(self) -> bool:
        """Whether the two branches were declared separately."""
        return isinstance(self.fallback, Phased)


@check_fields_first(fields=("routes",), error=RegimeInitializationError)
@beartype(conf=REGIME_CONF)
@dataclass(frozen=True, kw_only=True)
class Gate:
    """A state-dependent branch on the transition into one target.

    Declared in `Transition(gates={target: Gate(...)})`, keyed by the target it
    gates. The `Transition`'s law supplies the probability of reaching that
    target, as for any other destination; the gate decides, once there, whether
    a row stays or takes its route's fallback. One gate holds at every age the
    target is reached, and in both phases.

    **The key is always the GATE-OPEN target** — the regime a row enters when
    the predicate is true; each route's fallback is where the closed branch
    sends that member.

    This is what unlocks mixed singleton/collective topologies — a singleton
    regime reaching a collective one, a collective regime routing per
    member into singleton ones. A raw transition between regimes of
    different member structure stays rejected.

    A gate never reads a value. A decision on the composition that compares
    values is the `CompositionAction` of the regime that decides. Formation is a
    `CompositionAction` with a `Consent` rule on the source. Separation is the
    composition action of the regime with several members.
    """

    predicate: UserFunction
    """Boolean predicate on the TARGET regime's grid, in the target fold's context.

    Reads ordinary target states, the edge's own params, and the target fold's
    `period` / `age`. An argument named `V_target`, `V_target_<s>` or
    `D_target` raises `GateReadsValueError` when the gate is declared. A
    predicate returning anything but a Boolean is rejected when it is evaluated,
    i.e. on the first `solve()` rather than at model build: the branch is
    selected with a strict `where`, in which every nonzero value is true.
    """

    routes: Mapping[str, MemberRoute]
    """One route per SOURCE member, keyed by member name.

    A singleton source declares exactly one route, under any key.
    """

    off_grid: Literal["pointwise", "reject"] = "pointwise"
    """What the gate promises about a landing point between the target's nodes.

    - `"pointwise"` (the default) reads every operand at the landing point and
      applies the predicate there, in both phases. The branch values are
      interpolated, so they carry the ordinary interpolation error of any
      continuation — but each is a value one branch really delivers, and the
      branch the solve priced is the branch simulation routes down.
    - `"reject"` demands that no such point exists: the model refuses to build
      unless the target regime's grid is reached exactly, i.e. it carries no
      continuous state. Declare it where a straddled gate would be an economic
      error rather than an approximation.
    """

    def __post_init__(self) -> None:
        value_operands = sorted(
            name
            for name in inspect.signature(self.predicate).parameters
            if name in {"V_target", "D_target"} or name.startswith("V_target_")
        )
        if value_operands:
            msg = (
                f"The gate predicate reads {value_operands}, a value of its "
                "target regime. A gate routes on the target's states and "
                "parameters only. Declare a decision on the composition that "
                "compares values as a `CompositionAction` of the regime that "
                "decides: formation as "
                "a `CompositionAction` with a `Consent` rule on the source regime, "
                "divorce as the own `CompositionAction` of the regime with several "
                "members."
            )
            raise GateReadsValueError(msg)
        object.__setattr__(self, "routes", ensure_containers_are_immutable(self.routes))


def _fail_if_tie_order_is_no_permutation(
    *, tie_order: tuple[MemberName, ...], members: frozenset[MemberName]
) -> None:
    """Require `tie_order` to name every member of the `utilities` exactly once."""
    if not tie_order:
        raise RegimeInitializationError(
            "A `CollectiveUtility` with several members needs `tie_order`: the "
            "tuple of its members that orders the member axis and breaks ties in "
            f"their joint choice. Name each of {sorted(members)!r} once."
        )
    problems = []
    if missing := sorted(members - set(tie_order)):
        problems.append(f"missing {missing!r}")
    if unknown := sorted(set(tie_order) - members):
        problems.append(f"not a member of the `utilities`: {unknown!r}")
    if repeated := sorted({name for name in tie_order if tie_order.count(name) > 1}):
        problems.append(f"named more than once: {repeated!r}")
    if problems:
        raise RegimeInitializationError(
            f"`CollectiveUtility.tie_order` {tie_order!r} must name each member of "
            f"the `utilities` exactly once; {'; '.join(problems)}."
        )
