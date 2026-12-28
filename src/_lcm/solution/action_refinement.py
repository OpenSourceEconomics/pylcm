"""Improve the continuous actions of a grid search between the grid's points.

The search starts from the action the grid search chose. For each continuous
action it looks between the chosen grid point and its two neighbours; discrete
actions stay as chosen. Every step evaluates the midpoints of the two intervals
around the best point known and keeps the best point with its two neighbours, so
the enclosing interval halves. The number of steps is fixed.

Several continuous actions are nested: the value of an outer action is the best
value over the inner ones. Improving one action at a time would stop where a joint
constraint such as `consumption + investment <= wealth` binds, because there no
action can move alone.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from _lcm.regime_building.collective import ParetoWeights
from _lcm.solution.action_streaming import (
    _decode_action,
    _household_objectives,
    _prepare_action_call,
)
from _lcm.solution.contract import SolverBuildContext
from _lcm.typing import PytreeValue, QAndFArg, QAndFFunction
from lcm.typing import ActionName, BoolND, FloatND, IntND, LoopIndex, ReferenceName
lazy from _lcm.solution.grid_search import GridSearch

# Positions by their distance from the middle. At the end of an action grid two of the
# three points around the winner coincide. If the middle one wins that tie, the
# interval on its other side stays.
_THREE_POINTS = (1, 0, 2)
_FIVE_POINTS = (2, 1, 3, 0, 4)


class RefinedChoice(NamedTuple):
    """The best value and point of a search over some of the continuous actions."""

    objective: FloatND
    """The collective objective there, `-inf` where infeasible or undefined."""

    member_values: FloatND
    """Every member's value there."""

    actions: tuple[FloatND, ...]
    """The continuous actions there, in action order."""


@dataclass(frozen=True, kw_only=True, eq=False)
class ActionRefinement:
    """The search between grid points around the grid's choice, at one state cell."""

    Q_and_F: Callable[..., tuple[FloatND, BoolND]]
    """The regime's action value and feasibility at one action."""

    action_names: tuple[ActionName, ...]
    """Action names in the order of the canonical action product."""

    continuous_action_names: tuple[ActionName, ...]
    """The actions to refine, in action order."""

    n_steps: int
    """How often the interval around the best point is halved."""

    members: tuple[str, ...]
    """Ordered member names of the regime."""

    pareto_weights: ParetoWeights
    """The regime's Pareto weight evaluator."""

    def __call__(
        self,
        *,
        action_id: IntND,
        member_values: FloatND,
        arguments: frozendict[ReferenceName, PytreeValue],
    ) -> tuple[FloatND, tuple[FloatND, ...]]:
        """Return every member's value and the continuous actions after the search.

        The grid's choice stays unless the search finds a feasible action with a
        strictly larger objective. A cell without a feasible grid action
        (`action_id` -1) keeps its values.

        Args:
            action_id: The chosen action's position in the canonical action product.
            member_values: Every member's value there.
            arguments: The cell's states and parameters, and the action grids.

        """
        weights = self.pareto_weights.compute(
            **{name: arguments[name] for name in self.pareto_weights.arg_names}
        )
        accepted = inspect.signature(self.Q_and_F).parameters
        grids, fixed, sizes, _ = _prepare_action_call(
            action_names=self.action_names,
            kwargs=frozendict(
                {name: value for name, value in arguments.items() if name in accepted}
            ),
        )
        chosen = _decode_action(
            global_id=action_id,
            action_names=self.action_names,
            action_grids=grids,
            action_sizes=sizes,
        )
        positions = jnp.unravel_index(jnp.maximum(action_id, 0), sizes)
        brackets = tuple(
            grid[jnp.clip(position + jnp.arange(-1, 2), 0, grid.shape[0] - 1)]
            for name, grid, position in zip(
                self.action_names, grids, positions, strict=True
            )
            if name in self.continuous_action_names
        )
        found = _search(
            evaluate=partial(
                self._evaluate,
                fixed=frozendict(
                    {
                        **fixed,
                        **{
                            name: value
                            for name, value in chosen.items()
                            if name not in self.continuous_action_names
                        },
                    }
                ),
                weights=weights,
            ),
            brackets=brackets,
            outer_actions=(),
            n_steps=self.n_steps,
        )
        grid_objective = _household_objectives(
            member_values=member_values, members=self.members, weights=weights
        )
        improved = (action_id >= 0) & (found.objective > grid_objective)
        return (
            jnp.where(improved, found.member_values, member_values),
            tuple(
                jnp.where(improved, refined, chosen[name])
                for name, refined in zip(
                    self.continuous_action_names, found.actions, strict=True
                )
            ),
        )

    def _evaluate(
        self,
        *,
        actions: tuple[FloatND, ...],
        fixed: frozendict[ReferenceName, QAndFArg],
        weights: frozendict[str, FloatND],
    ) -> RefinedChoice:
        """Evaluate one combination of continuous actions."""
        member_values, feasible = self.Q_and_F(
            **fixed, **dict(zip(self.continuous_action_names, actions, strict=True))
        )
        objective = _household_objectives(
            member_values=member_values, members=self.members, weights=weights
        )
        return RefinedChoice(
            objective=jnp.where(feasible & ~jnp.isnan(objective), objective, -jnp.inf),
            member_values=member_values,
            actions=actions,
        )


def action_refinement(
    *, context: SolverBuildContext, Q_and_F: QAndFFunction
) -> ActionRefinement | None:
    """Return the search between grid points the regime's solver asks for, if any.

    The solve and the simulation both build it here, so they run the same search.
    """
    solver = context.user_regimes[context.regime_name].solver
    if not isinstance(solver, GridSearch) or not solver.action_refinement_steps:
        return None
    return ActionRefinement(
        Q_and_F=Q_and_F,
        action_names=context.state_action_space.action_names,
        continuous_action_names=context.state_action_space.continuous_action_names,
        n_steps=solver.action_refinement_steps,
        members=context.members,
        pareto_weights=context.pareto_weights,
    )


def _search(
    *,
    evaluate: Callable[..., RefinedChoice],
    brackets: tuple[FloatND, ...],
    outer_actions: tuple[FloatND, ...],
    n_steps: int,
) -> RefinedChoice:
    """Search the brackets one inside the other, given the outer actions."""
    if not brackets:
        return evaluate(actions=outer_actions)
    level = len(outer_actions)
    best_given = jax.vmap(
        partial(
            _search_inner,
            evaluate=evaluate,
            brackets=brackets[1:],
            outer_actions=outer_actions,
            n_steps=n_steps,
        )
    )
    enclosing = jax.lax.fori_loop(
        0,
        n_steps,
        partial(_halve_bracket, best_given=best_given, level=level),
        best_given(brackets[0]),
    )
    return _at(
        choices=enclosing,
        index=_best_position(objective=enclosing.objective, order=_THREE_POINTS),
    )


# keyword-only-exempt: library-callback=jax.vmap
def _search_inner(
    action: FloatND,
    *,
    evaluate: Callable[..., RefinedChoice],
    brackets: tuple[FloatND, ...],
    outer_actions: tuple[FloatND, ...],
    n_steps: int,
) -> RefinedChoice:
    """Return the best choice over the inner brackets at one value of an action."""
    return _search(
        evaluate=evaluate,
        brackets=brackets,
        outer_actions=(*outer_actions, action),
        n_steps=n_steps,
    )


# keyword-only-exempt: library-callback=jax.lax.fori_loop
def _halve_bracket(
    _step: LoopIndex,
    enclosing: RefinedChoice,
    *,
    best_given: Callable[[FloatND], RefinedChoice],
    level: int,
) -> RefinedChoice:
    """Add both midpoints to three ordered points; keep the best and its neighbours."""
    points = enclosing.actions[level]
    midpoints = best_given(points[:-1] + (points[1:] - points[:-1]) / 2)
    # Points 0, 2, 4 are the old ones, 1 and 3 the midpoints between them.
    merged = jax.tree.map(
        lambda old, new: jnp.stack((old[0], new[0], old[1], new[1], old[2])),
        enclosing,
        midpoints,
    )
    first = jnp.clip(
        _best_position(objective=merged.objective, order=_FIVE_POINTS) - 1, 0, 2
    )
    return _at(choices=merged, index=first + jnp.arange(3, dtype=jnp.int32))


def _best_position(*, objective: FloatND, order: tuple[int, ...]) -> IntND:
    """Return the position of the largest value; `order` ranks positions in a tie."""
    ranked = jnp.asarray(order, dtype=jnp.int32)
    return ranked[jnp.argmax(objective[ranked])]


def _at(*, choices: RefinedChoice, index: IntND) -> RefinedChoice:
    """Select along the leading axis of every array."""
    return jax.tree.map(lambda leaf: leaf[index], choices)


__all__ = ["ActionRefinement", "action_refinement"]
