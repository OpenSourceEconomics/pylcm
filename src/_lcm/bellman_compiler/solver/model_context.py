"""What the compiler reads of a pylcm regime at build: refusals and the model context.

`unsupported_reason` names the first construct a regime uses that the factored
solver does not lower; `period_signature` says which periods can share a program;
`solver_model_context` builds the front end's `ModelContext` from pylcm's
`SolverBuildContext` and the parameters.
"""

from collections.abc import Hashable, Mapping
from typing import TypeIs

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.bellman_compiler.frontend.context import (
    ModelContext,
    TargetContext,
)
from _lcm.bellman_compiler.frontend.support import unsupported
from _lcm.bellman_compiler.ir.graph import VarName, read_only_grid
from _lcm.bellman_compiler.ir.params import FlatParamsView
from _lcm.bellman_compiler.solver.composition import (
    unsupported_composition,
)
from _lcm.certainty_equivalent import CertaintyEquivalent, MemberCertaintyEquivalents
from _lcm.composition_actions import reached_regimes
from _lcm.grids import Grid
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.regime_building.age_normalization import PeriodizedEconFunction
from _lcm.solution.contract import (
    RegimeToVInterpolationInfo,
    SolverBuildContext,
)
from _lcm.solution.grid_search import GridSearch
from _lcm.transition_plans import TargetTransitionPlan
from _lcm.typing import (
    ConstraintFunctionsMapping,
    EconFunctionsMapping,
    ParamsLeaf,
    QualifiedName,
    ReadOnlyHostArray,
)
from _lcm.utils.containers import in_message_order
from lcm.exceptions import GridInitializationError
from lcm.grids import IrregSpacedGrid
from lcm.shocks import ShockName
from lcm.typing import (
    FunctionName,
    RegimeName,
)

# Every target's state-grid values, None where a grid cannot be materialized.
type TargetGrids = frozendict[RegimeName, frozendict[VarName, ReadOnlyHostArray | None]]


# ------------------------------------------------------------------------- deciding


def _shocks_only_destinations_draw(build: SolverBuildContext) -> tuple[ShockName, ...]:
    """Return the observed shocks that the regime itself does not draw."""
    user = build.user_regimes[build.regime_name]
    if user.composition_action is None:
        return ()
    drawn = {
        name
        for plan in build.current_iid_plans.values()
        if plan is not None
        for group, binding, _ in plan.bindings
        if group in user.shocks
        for name in binding.group.order
    }
    return tuple(name for name in user.composition_action.observes if name not in drawn)


def _unsupported_destination(build: SolverBuildContext) -> str | None:
    """Return why a destination of the regime's composition action is not lowered.

    The composition answers each destination's problem on its own: a current shock it
    shares with the source would be integrated out instead of read at the source's
    draw, and a gate on its edges would be ignored. The composition lowers each
    destination's own problem, so a construct the IR refuses there refuses the source.
    That problem integrates out the shocks only the destination draws, so the rule
    cannot observe them.
    """
    regime = build.regime_name
    own = set(build.user_regimes[regime].shocks)
    observed = _shocks_only_destinations_draw(build)
    if observed:
        return (
            f"a composition action that observes {observed}, which {regime} does not "
            "draw"
        )
    for destination in reached_regimes(regime=regime, user_regimes=build.user_regimes):
        if destination == regime:
            continue  # the root's own shocks are the composition's draw
        reason = unsupported(build.user_regimes[destination])
        if reason:
            # the wording the lowering of the destination gives at the first solve
            return f"{destination}: {reason}"
        shared = own & set(build.user_regimes[destination].shocks)
        if shared:
            return (
                f"a composition action into {destination}, which shares the shock "
                f"group(s) {sorted(shared)} with {regime}"
            )
        law = build.laws.get(destination)
        if law is not None and law.gated_edges:
            return (
                f"a composition action into {destination}, whose edges are gated (a "
                "`Transition` with `gates`)"
            )
    return None


def unsupported_reason(  # noqa: C901, PLR0911, PLR0912 - one refusal per construct
    build: SolverBuildContext,
) -> str | None:
    """Return why FactoredGridSearch cannot solve this regime in pylcm, or None."""
    user = build.user_regimes[build.regime_name]
    reason = unsupported(user)
    if reason:
        return reason
    reason = unsupported_composition(
        regime=build.regime_name, user_regimes=build.user_regimes, ages=build.ages
    )
    if reason:
        return reason
    if user.composition_action is not None:
        reason = _unsupported_destination(build)
        if reason:
            return reason
    if any(build.current_iid_plans.values()) and _has_post_decision_lotteries(build):
        # the IR lowers current-period shocks and post-decision shocks, not both in one
        # regime (pylcm's shock timing is not in the build context, so a lottery that is
        # not a target state's law counts as a post-decision shock)
        return "current-period and post-decision shocks together (not lowered yet)"
    if build.continuation_specs.get(build.regime_name) is not None:
        return "publishes a continuation payload"
    if build.edge_target_regimes:
        return "gated regime edges (a `Transition` with `gates`)"
    if build.sharded_state_names:
        return (
            f"sharded states {sorted(build.sharded_state_names)} "
            "(`ExecutionConfig.sharded_states`)"
        )
    if build.action_partitions > 1:
        return (
            f"action partitions ({build.action_partitions} devices share the action "
            "product; `ExecutionConfig.action_partitions`)"
        )
    # Every reason the targets give is named, so the refusal does not depend on the
    # order in which a target declares its states.
    reasons = set()
    for period in build.regimes_to_active_periods[build.regime_name]:
        infos = target_infos(build=build, period=period + 1)
        for target in targets_of_period(build=build, period=period):
            info = infos.get(target)
            if info is None:
                continue
            grids = frozendict({**info.discrete_states, **info.continuous_states})
            for name in in_message_order(grids):
                grid = grids[name]
                if _runtime_grid(grid):
                    continue  # its points come from the parameters, at run time
                values = grid_values(grid)
                if values is None or not np.all(np.isfinite(values)):
                    reasons.add(
                        f"reads {target}.{name}, whose grid cannot be materialized "
                        "when the model is built"
                    )
            solver = build.user_regimes[target].solver
            if solver is not None and not isinstance(solver, GridSearch):
                reasons.add(f"reads {target}, solved by {type(solver).__name__}")
    return "; ".join(in_message_order(frozenset(reasons))) if reasons else None


def targets_of_period(
    *, build: SolverBuildContext, period: int
) -> tuple[RegimeName, ...]:
    # one solve step per period in the models the IR lowers
    reach = build.solution_reachability
    if period == reach.n_steps - 1:
        return ()
    targets = reach.targets(step=period, source=build.regime_name)
    return tuple(name for name in build.regime_names_by_id if name in targets)


def period_signature(*, build: SolverBuildContext, period: int) -> Hashable:
    """Return what must agree for two periods to share a program, as pylcm resolves it.

    The signature of every age/period-specialized function, the regime's state nodes,
    the targets' grids as this period reads them (period + 1), and the current shocks'
    node banks (resolved per exact age).
    """
    functions = frozendict(
        {
            name: func.signature(period)
            for name, func in {**build.functions, **build.constraints}.items()
            if isinstance(func, PeriodizedEconFunction)
        }
    )
    state_nodes = (
        frozendict()
        if build.period_to_state_nodes is None
        else frozendict(
            {
                name: np.asarray(nodes).tobytes()
                for name, nodes in build.period_to_state_nodes.get(period, {}).items()
            }
        )
    )
    target_nodes = {}
    if build.period_to_regime_v_interp is not None:
        for target, info in target_infos(build=build, period=period + 1).items():
            for name, grid in {
                **info.discrete_states,
                **info.continuous_states,
            }.items():
                values = grid_values(grid)
                target_nodes[target, name] = (
                    None if values is None else values.tobytes()
                )
    sig: list[Hashable] = [functions, state_nodes, frozendict(target_nodes)]
    plan = build.current_iid_plans.get(period)
    if plan is not None:
        leaves = jax.tree.leaves(plan.node_operands)
        sig.append(("shocks", tuple(np.asarray(leaf).tobytes() for leaf in leaves)))
    return tuple(sig)


def target_infos(
    *, build: SolverBuildContext, period: int
) -> RegimeToVInterpolationInfo:
    """Return the targets' value-interpolation info (state names, grids) in `period`.

    pylcm resolves age/period-specialized grids per period; without them every period
    shares `regime_to_v_interpolation_info`.
    """
    per_period = build.period_to_regime_v_interp
    if per_period is None:
        return build.regime_to_v_interpolation_info
    # as pylcm's continuation_grids: a target specialized at `period` takes that
    # period's info, every other target its representative info
    at = per_period.get(period, frozendict({}))
    return frozendict(
        {t: at.get(t, info) for t, info in build.regime_to_v_interpolation_info.items()}
    )


def _has_post_decision_lotteries(build: SolverBuildContext) -> bool:
    """Whether a lottery has weights but is not a target state's law."""
    for target, info in build.regime_to_v_interpolation_info.items():
        states = {f"next_{s}" for s in info.state_names}
        prefix = f"weight_{target}__"
        if any(
            n.startswith(prefix) and n.removeprefix(prefix) not in states
            for n in build.functions
        ):
            return True
    return False


def _resolved[F: (EconFunctionsMapping, ConstraintFunctionsMapping)](
    *, functions: F, period: int
) -> F:
    """Return pylcm's periodized functions resolved to the function of `period`."""
    return frozendict(
        {
            n: f.resolve(period) if isinstance(f, PeriodizedEconFunction) else f
            for n, f in functions.items()
        }
    )


def grid_values(grid: Grid) -> ReadOnlyHostArray | None:
    """Return a grid's points.

    NaN placeholders (of the right size) when the points come from the parameters,
    None when the grid cannot be materialized at all.
    """
    if _runtime_grid(grid):
        return read_only_grid(np.full(grid.n_points, np.nan))
    try:
        return read_only_grid(grid.to_jax())
    except GridInitializationError:
        return None


def _runtime_grid(
    grid: Grid,
) -> TypeIs[IrregSpacedGrid | _ContinuousStochasticProcess]:
    """Return whether the grid's points come from the parameters, at run time.

    An `IrregSpacedGrid` without points, or a process with a distribution parameter
    left to the parameters: pylcm computes its nodes from them when it solves, and
    passes them to the program as the state's grid.
    """
    if isinstance(grid, IrregSpacedGrid):
        return grid.points is None
    return isinstance(grid, _ContinuousStochasticProcess) and bool(
        grid.params_to_pass_at_runtime
    )


# ------------------------------------------------------------- the front end's view


def target_grid_values(*, build: SolverBuildContext, period: int) -> TargetGrids:
    """Return every target's state-grid values for reads in `period`.

    The targets' grids in `period + 1`, materialized at build, outside any trace.
    """
    return frozendict(
        {
            t: frozendict(
                {
                    k: grid_values(g)
                    for k, g in {
                        **info.discrete_states,
                        **info.continuous_states,
                    }.items()
                }
            )
            for t, info in target_infos(build=build, period=period + 1).items()
        }
    )


def solver_model_context(
    *,
    build: SolverBuildContext,
    flat: FlatParamsView,
    fixed: frozendict[QualifiedName, ParamsLeaf],
    target_grids: TargetGrids,
    period: int,
) -> ModelContext:
    """Return the front end's view of one regime and period group.

    `flat`: concrete flat parameters with the traced shapes (values do not enter the
    lowering, only shapes and which keys are runtime parameters). `fixed`: the regime's
    resolved fixed parameters, from `with_fixed_params`. `target_grids`: the targets'
    grid values from `target_grid_values`, computed at build (grids cannot be
    materialized inside pylcm's trace). `period`: the period group's first period;
    pylcm's age/period-specialized functions and grids are resolved to it, and the
    targets are read in `period + 1`.
    """
    name = build.regime_name
    sas = build.state_action_space
    states = dict(sas.states)
    if build.period_to_state_nodes is not None:
        states.update(build.period_to_state_nodes.get(period, {}))
    terminal = build.koopmans_aggregator is None
    infos = target_infos(build=build, period=period + 1)
    targets = {}
    for target in build.regime_names_by_id:
        info = infos.get(target)
        if info is None:  # a stateless target (e.g. `dead`)
            targets[target] = TargetContext(
                state_names=(), grids=frozendict(), grid_objects=frozendict()
            )
            continue
        targets[target] = TargetContext(
            state_names=tuple(info.state_names),
            grids=frozendict(
                {
                    k: v
                    for k, v in target_grids.get(target, frozendict()).items()
                    if v is not None
                }
            ),
            grid_objects=frozendict({**info.discrete_states, **info.continuous_states}),
            members=tuple(build.user_regimes[target].members),
            entries=_entries(plan=build.transition_plans.get(target)),
        )
    return ModelContext(
        regime=name,
        user=build.user_regimes[name],
        functions=_resolved(functions=build.functions, period=period),
        constraints=_resolved(functions=build.constraints, period=period),
        transitions=build.transitions,
        lottery_order=frozendict(
            (name, plan.lottery_order) for name, plan in build.transition_plans.items()
        ),
        regime_transition_probs=None
        if terminal
        else build.compute_regime_transition_probs,
        current_plan=build.current_iid_plans.get(period),
        state_names=tuple(sas.state_names),
        action_names=tuple(sas.action_names),
        grids=frozendict(
            {
                **{k: read_only_grid(v) for k, v in states.items()},
                **{k: read_only_grid(v) for k, v in sas.actions.items()},
            }
        ),
        fixed=fixed,
        terminal=terminal,
        targets=frozendict(targets),
        flat=flat,
        ages=jnp.asarray(np.asarray(build.ages.values)),
        # the regime's effective aggregator (the processed one wraps the user's)
        aggregator=getattr(build.koopmans_aggregator, "__wrapped__", None),
        certainty_equivalent=_one_member(build.certainty_equivalent),
    )


def _entries(*, plan: TargetTransitionPlan | None) -> frozenset[FunctionName]:
    """Return the laws that set a process state to a declared value, not a draw.

    See `TargetContext.entries`.
    """
    if plan is None:
        return frozenset()
    return frozenset(
        law
        for law in (f"next_{state}" for state in plan.outputs)
        if plan.has_interpolation_basis(law)
    )


def _one_member(
    ce: CertaintyEquivalent | MemberCertaintyEquivalents | None,
) -> CertaintyEquivalent | None:
    """Return the certainty equivalent of the regime's one member."""
    if isinstance(ce, Mapping):
        if not ce:
            return None
        (only,) = ce.values()
        return only
    return ce
