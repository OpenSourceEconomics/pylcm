"""FactoredGridSearch as a pylcm solver: `Regime(..., solver=FactoredGridSearch())`.

pylcm builds one regime's period kernels from a `SolverBuildContext` when the `Model` is
constructed, before any parameter exists, and lowers and compiles the kernels' programs
inside `model.solve()`. This module fits the factored solver into that contract:

- At `Model(...)`: check that the IR lowers each regime, and raise
  `UnsupportedModelError` if not (no regime silently runs on another solver). Every
  period group gets one shared `_LazyGroupProgram`, and each period a `CoreProgram` over
  it that declares the targets' values it reads.
- At the first trace of a group's program (pylcm lowering it inside `model.solve()`):
  build the front end's `ModelContext` from the build context, the traced parameters'
  shapes and the fixed parameters, lower and plan the group, compile its candidate
  schedules and admit one by XLA's memory analysis (`admission.compile_group`), then
  trace the admitted program into pylcm's.

Grid values: grids whose points come from parameters are placeholders (NaN) at build.
The regime's own states and actions reach the program as arguments, so they are fine;
a target's state grid is baked into read coordinates, so a regime reading a target
whose state grid is not known at build is not supported.
"""

import contextvars
import dataclasses
import functools
import logging
import os
import threading
from collections.abc import Callable, Hashable, Mapping
from types import MappingProxyType
from typing import Self, TypeIs, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from _lcm.bellman_compiler.backend import codegen
from _lcm.bellman_compiler.backend.planner import BellmanPlan
from _lcm.bellman_compiler.frontend.lower import (
    CURRENT_DRAW,
    ModelContext,
    NotRepresentable,
    TargetContext,
    unsupported,
)
from _lcm.bellman_compiler.ir import params
from _lcm.bellman_compiler.ir.graph import Period, VarName, carries_member_axis
from _lcm.bellman_compiler.ir.params import FlatParamsLevel, FlatParamsView
from _lcm.bellman_compiler.solver.admission import (
    PLAN_RECORD_FIELDS,
    PLAN_RECORD_SIZE,
    CompiledGroup,
    PlanOptions,
    compile_group,
    log_progress,
    plan_record,
    rebuild_plan,
)
from _lcm.bellman_compiler.solver.composition import (
    Built,
    reached_regimes,
    root_weights,
    unsupported_composition,
)
from _lcm.bellman_compiler.solver.composition import build as build_composition
from _lcm.bellman_compiler.solver.composition import (
    expectation as composition_expectation,
)
from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.continuation import ContinuationPayload
from _lcm.engine import StateActionSpace
from _lcm.execution.core_program import (
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    ProgramScope,
    ValueRead,
)
from _lcm.execution.output_layout import OutputRole, StateAxesLeading
from _lcm.execution.value_transfer import (
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
)
from _lcm.grids import Grid
from _lcm.regime_building.age_normalization import PeriodizedEconFunction
from _lcm.solution.contract import (
    RegimeToVInterpolationInfo,
    SolutionKernels,
    SolverBuildContext,
)
from _lcm.solution.grid_search import GridSearch
from _lcm.time import TimeAxis
from _lcm.typing import (
    ConstraintFunctionsMapping,
    EconFunctionsMapping,
    FlatParams,
    HostArray,
    ParamsLeaf,
    PytreeValue,
    QualifiedName,
    ReferenceName,
    ShapeDtypePytree,
)
from lcm.exceptions import GridInitializationError, UnsupportedModelError
from lcm.grids import IrregSpacedGrid
from lcm.solver_api import (
    ActionOutput,
    ArtifactAuthority,
    ArtifactChannel,
    ArtifactDescriptor,
    ArtifactKey,
    AxisAuthority,
    AxisRole,
    KernelOutput,
    LeafAuthority,
    LeafDescriptor,
    PersistencePolicy,
    ReplayInputs,
    ReplayMode,
    ReplayModelContext,
    ReplayRouteIdentity,
    ReplayRouteRequirements,
    ReplayRouteSnapshot,
    SimulationBuildContext,
    SolverIdentity,
)
from lcm.typing import (
    ActionName,
    FloatND,
    IntND,
    RegimeName,
    StateName,
    StateOrActionName,
    ValueND,
)

CORE = "main"
REPLAY = "replay"

# Simulation decides with the solve's own plan (`FactoredReplayRoute`). Each period
# retains the plan its group admitted, as integers (`admission.plan_record`): a loaded
# solution, or one simulated under another memory budget, decides with the plan that
# produced its values, rebuilt without admission.
DECISION_KEY = ArtifactKey(
    type_id="bellman_compiler.factored_decision", schema_version=2
)
_RECORD_DTYPE = jnp.int32
_RECORD_AXES = ("plan_record",)
_RECORD_AXIS = AxisAuthority(
    name=_RECORD_AXES[0],
    length=PLAN_RECORD_SIZE,
    role=AxisRole.OTHER,
    coordinates=PLAN_RECORD_FIELDS,
)
ROUTE_IDENTITY = ReplayRouteIdentity(
    route_id="bellman_compiler.factored_decision", route_version=1
)

# The flat parameters as shape and dtype descriptors.
type FlatParamsShapes = Mapping[RegimeName, ShapeDtypePytree]

# Every target's state-grid values, None where a grid cannot be materialized.
type TargetGrids = Mapping[RegimeName, Mapping[VarName, HostArray | None]]


# ------------------------------------------------------------------------- deciding


def unsupported_reason(  # noqa: C901, PLR0911 - one refusal per unsupported construct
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
    if any(build.current_iid_plans.values()) and _post_decision_lotteries(build):
        # the IR lowers current-period shocks and post-decision shocks, not both in one
        # regime (pylcm's shock timing is not in the build context, so a lottery that is
        # not a target state's law counts as a post-decision shock)
        return "current-period and post-decision shocks together (not lowered yet)"
    if build.continuation_specs.get(build.regime_name) is not None:
        return "publishes a continuation payload"
    for period in build.regimes_to_active_periods[build.regime_name]:
        infos = _target_infos(build=build, period=period + 1)
        for target in _targets(build=build, period=period):
            info = infos.get(target)
            if info is None:
                continue
            for name, grid in {
                **info.discrete_states,
                **info.continuous_states,
            }.items():
                if _runtime_points_grid(grid):
                    continue  # read with its points from the parameters, at run time
                values = _grid_values(grid)
                if values is None or not np.all(np.isfinite(values)):
                    return (
                        f"reads {target}.{name}, whose grid cannot be materialized "
                        "when the model is built"
                    )
            solver = build.user_regimes[target].solver
            if solver is not None and not isinstance(solver, GridSearch):
                return f"reads {target}, solved by {type(solver).__name__}"
    return None


def _targets(*, build: SolverBuildContext, period: int) -> tuple[RegimeName, ...]:
    # one solve step per period in the models the IR lowers
    reach = build.solution_reachability
    if period == reach.n_steps - 1:
        return ()
    return tuple(reach.targets(step=period, source=build.regime_name))


def _target_infos(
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
    at = per_period.get(period, MappingProxyType({}))
    return MappingProxyType(
        {t: at.get(t, info) for t, info in build.regime_to_v_interpolation_info.items()}
    )


def _post_decision_lotteries(build: SolverBuildContext) -> list[QualifiedName]:
    """Return the weight functions of lotteries that are not a target state's law."""
    out = []
    for target, info in build.regime_to_v_interpolation_info.items():
        states = {f"next_{s}" for s in info.state_names}
        prefix = f"weight_{target}__"
        out += [
            n
            for n in build.functions
            if n.startswith(prefix) and n.removeprefix(prefix) not in states
        ]
    return out


def _resolved[F: (EconFunctionsMapping, ConstraintFunctionsMapping)](
    *, functions: F, period: int
) -> F:
    """Return pylcm's periodized functions resolved to the function of `period`."""
    return MappingProxyType(
        {
            n: f.resolve(period) if isinstance(f, PeriodizedEconFunction) else f
            for n, f in functions.items()
        }
    )


def _grid_values(grid: Grid) -> HostArray | None:
    """Return a grid's points.

    NaN placeholders (of the right size) when the points come from the parameters,
    None when the grid cannot be materialized at all.
    """
    if _runtime_points_grid(grid):
        return np.full(grid.n_points, np.nan)
    try:
        return np.asarray(grid.to_jax())
    except GridInitializationError:
        return None


def _runtime_points_grid(grid: Grid) -> TypeIs[IrregSpacedGrid]:
    """Return whether the grid is an `IrregSpacedGrid` whose points come at run time."""
    return isinstance(grid, IrregSpacedGrid) and grid.points is None


# ------------------------------------------------------------- the front end's view


def target_grid_values(*, build: SolverBuildContext, period: int) -> TargetGrids:
    """Return every target's state-grid values for reads in `period`.

    The targets' grids in `period + 1`, materialized at build, outside any trace.
    """
    return {
        t: {
            k: _grid_values(g)
            for k, g in {**info.discrete_states, **info.continuous_states}.items()
        }
        for t, info in _target_infos(build=build, period=period + 1).items()
    }


def solver_model_context(
    *,
    build: SolverBuildContext,
    flat: FlatParamsView,
    fixed: Mapping[QualifiedName, ParamsLeaf],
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
    infos = _target_infos(build=build, period=period + 1)
    targets = {}
    for target in build.regimes_to_active_periods:
        info = infos.get(target)
        if info is None:  # a stateless target (e.g. `dead`)
            targets[target] = TargetContext(state_names=(), grids={}, grid_objects={})
            continue
        targets[target] = TargetContext(
            state_names=tuple(info.state_names),
            grids={
                k: v for k, v in target_grids.get(target, {}).items() if v is not None
            },
            grid_objects={**info.discrete_states, **info.continuous_states},
            members=tuple(build.user_regimes[target].members),
        )
    return ModelContext(
        regime=name,
        user=build.user_regimes[name],
        functions=_resolved(functions=build.functions, period=period),
        constraints=_resolved(functions=build.constraints, period=period),
        transitions=build.transitions,
        regime_transition_probs=None
        if terminal
        else build.compute_regime_transition_probs,
        current_plan=build.current_iid_plans.get(period),
        state_names=tuple(sas.state_names),
        action_names=tuple(sas.action_names),
        grids={
            **{k: np.asarray(v) for k, v in states.items()},
            **{k: np.asarray(v) for k, v in sas.actions.items()},
        },
        fixed=fixed,
        terminal=terminal,
        targets=targets,
        flat=flat,
        ages=jnp.asarray(np.asarray(build.ages.values)),
        # the regime's effective aggregator (the processed one wraps the user's)
        aggregator=getattr(build.koopmans_aggregator, "__wrapped__", None),
        certainty_equivalent=_one_member(build.certainty_equivalent),
    )


def _one_member(
    ce: CertaintyEquivalent | Mapping[str, CertaintyEquivalent] | None,
) -> CertaintyEquivalent | None:
    """Return the certainty equivalent of the regime's one member."""
    if isinstance(ce, Mapping):
        return next(iter(ce.values()), None)
    return ce


# ----------------------------------------------------------------- the lazy program


def _over_budget(*, regime: RegimeName, error: MemoryError) -> UnsupportedModelError:
    first = str(error).splitlines()[0]
    return UnsupportedModelError(
        regime=regime,
        reason=f"no factored plan fits the memory budget ({first})",
        hint=(
            "Raise `ExecutionConfig.device_memory_bytes`, or declare this regime with "
            "`solver=GridSearch()`."
        ),
    )


# The plan budget when `ExecutionConfig` budgets nothing on an accelerator: the
# first schedule fits.
_UNBUDGETED = 2**62

# The share of the host's physical memory a plan may take on CPU, where pylcm
# budgets nothing: a plan that does not fit is refused instead of exhausting the
# host's memory.
_HOST_MEMORY_FRACTION = 0.5


def _default_budget() -> int:
    """Return the plan budget when `ExecutionConfig` budgets nothing."""
    if jax.default_backend() != "cpu":
        return _UNBUDGETED
    try:
        host = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except AttributeError, ValueError, OSError:  # no POSIX sysconf
        return _UNBUDGETED
    return int(host * _HOST_MEMORY_FRACTION)


def _shapes(flat_params: FlatParamsView) -> FlatParamsShapes:
    """Return the parameters as shape and dtype descriptors, readable on any thread."""
    return jax.tree.map(
        lambda x: (
            jax.ShapeDtypeStruct(np.shape(x), jnp.asarray(x).dtype)
            if hasattr(x, "dtype") or np.isscalar(x)
            else x
        ),
        dict(flat_params),
    )


class _LazyGroupProgram:
    """One period group's program: lowered, planned and admitted at its first trace.

    pylcm requires the periods it groups under one key to reach one callable object,
    so every period of the group shares this instance.
    """

    def __init__(
        self,
        *,
        build: SolverBuildContext,
        periods: tuple[int, ...],
        targets: tuple[RegimeName, ...],
        verbose: bool,
    ) -> None:
        self.build = build
        self.periods = periods
        self.targets = targets
        budget = build.device_memory_bytes
        self.memory_budget = _default_budget() if budget is None else budget
        self.verbose = verbose
        self.collective = carries_member_axis(
            build.user_regimes[build.regime_name].members
        )
        """Whether the regime has several members: its value keeps their axis."""
        self.fixed: Mapping[QualifiedName, ParamsLeaf] = {}
        # the targets' grids as this group reads them, at build (outside any trace)
        self.target_grids = target_grid_values(build=build, period=periods[0])
        self.group: CompiledGroup | None = None
        self.program: codegen.Program | None = None
        self.v_rank: dict[RegimeName, int] = {}
        self.record: tuple[int, ...] | None = None
        """The admitted plan as integers (`admission.plan_record`)."""
        self._decisions: dict[tuple[int, ...], codegen.DecisionProgram] = {}
        self.contexts: Mapping[RegimeName, SolverBuildContext] | None = None
        """Every regime's build context, for a regime with a composition action."""
        self.composition: Built | None = None
        self.__name__ = f"factored_{build.regime_name}_{periods[0]}_{periods[-1]}"

    @property
    def composes(self) -> bool:
        """Whether the regime declares a composition action (solved by its rule)."""
        return (
            self.build.user_regimes[self.build.regime_name].composition_action
            is not None
        )

    def read_targets(
        self, contexts: Mapping[RegimeName, SolverBuildContext]
    ) -> tuple[RegimeName, ...]:
        """Attach every regime's context; return the targets the group reads.

        A composition action's rule solves its destinations' problems, which read
        their own targets' next-period values.
        """
        self.contexts = contexts
        reads = dict.fromkeys(self.targets)
        for regime in reached_regimes(
            regime=self.build.regime_name, user_regimes=self.build.user_regimes
        ):
            for period in self.periods:
                reads.update(
                    dict.fromkeys(_targets(build=contexts[regime], period=period))
                )
        return tuple(reads)

    def _context(self, flat_params: FlatParamsShapes) -> ModelContext:
        """Return the front end's view of the group, from the parameters' shapes."""
        # only shapes and dtypes enter the lowering; the values stay pylcm's inputs
        flat = jax.tree.map(
            lambda x: (
                jnp.zeros(x.shape, x.dtype)
                if isinstance(x, jax.ShapeDtypeStruct)
                else x
            ),
            flat_params,
            is_leaf=lambda x: isinstance(x, jax.ShapeDtypeStruct),
        )
        return solver_model_context(
            build=self.build,
            flat=flat,
            fixed=self.fixed,
            target_grids=self.target_grids,
            period=self.periods[0],
        )

    def _read_ranks(self, ctx: ModelContext) -> None:
        """Record V' as the programs read it: the target's states, one axis each."""
        self.v_rank = {
            t: len(spec.shape)
            for t, spec in codegen.v_specs(ctx=ctx, targets=self.targets).items()
        }

    def compile(self, flat_params: FlatParamsShapes) -> None:
        """Lower, plan and admit the group from the parameters' shapes."""
        ctx = self._context(flat_params)
        log = log_progress if self.verbose else None
        regime = self.build.regime_name
        if log:
            log(
                f"FactoredGridSearch: {regime} periods "
                f"{self.periods[0]}..{self.periods[-1]}"
            )
        if self.composes:
            if self.contexts is None:
                msg = (
                    f"{regime}: a composition action, but pylcm handed the kernel no "
                    "other regime's context"
                )
                raise RuntimeError(msg)
            try:
                self.composition = build_composition(
                    root_ctx=ctx,
                    contexts=self.contexts,
                    periods=self.periods,
                    targets=self.targets,
                    budget=self.memory_budget,
                )
            except NotRepresentable as e:
                raise UnsupportedModelError(regime=regime, reason=str(e)) from e
            except MemoryError as e:
                raise _over_budget(regime=regime, error=e) from e
            # the stay problem's plan: pylcm simulates the composition action with
            # its own queries, which read only the values
            self.record = self.composition.root.record
            self.program = self.composition.root.program
            self._read_ranks(ctx)
            return
        try:
            group = compile_group(
                ctx=ctx,
                regime=regime,
                periods=self.periods,
                targets=self.targets,
                opts=PlanOptions(memory_budget=self.memory_budget),
                log=log,
            )
        except NotRepresentable as e:
            raise UnsupportedModelError(regime=regime, reason=str(e)) from e
        except MemoryError as e:
            raise _over_budget(regime=regime, error=e) from e
        self.group = group
        self.record = plan_record(group)
        self.program = codegen.emit(group.plan)
        self._read_ranks(ctx)
        if log:
            log(f"  admitted {group.plan.schedule.describe()}, {group.plan.admission}")

    def ensure_compiled(self, flat_params: FlatParamsView) -> None:
        """Compile the group once, outside any trace, from the parameters' shapes.

        pylcm calls the program while tracing its own, where every JAX operation (even
        `jnp.zeros`) is staged. Lowering and admission need concrete values and compile
        programs of their own, so they run on a thread of their own: JAX's trace state
        is per thread. Only shapes cross over.
        """
        if self.group is None:
            _run_outside_trace(
                functools.partial(self.compile, flat_params=_shapes(flat_params))
            )

    def _restore(
        self, *, record: tuple[int, ...], flat_params: FlatParamsShapes
    ) -> None:
        """Build the decision program of a recorded plan: no admission, no compile."""
        ctx = self._context(flat_params)
        plan = rebuild_plan(
            ctx=ctx,
            regime=self.build.regime_name,
            periods=self.periods,
            targets=self.targets,
            opts=PlanOptions(memory_budget=self.memory_budget),
            record=record,
        )
        self._read_ranks(ctx)
        self._decisions[record] = self._decision_program(plan)

    def _composed(
        self,
        *,
        period: Period,
        next_regime_to_V_arr: Mapping[RegimeName, FloatND],
        flat_params: FlatParamsView,
    ) -> FloatND:
        return _composed_value(
            built=cast("Built", self.composition),
            period=period,
            next_regime_to_V_arr=next_regime_to_V_arr,
            flat_params=flat_params,
        )

    def _decision_program(self, plan: BellmanPlan) -> codegen.DecisionProgram:
        return codegen.decision_program(plan=plan)

    def decisions(
        self, *, record: tuple[int, ...], flat_params: FlatParamsView
    ) -> codegen.DecisionProgram:
        """Return the decision program of the plan the solve recorded.

        The plan the solve admitted when it is the recorded one; otherwise (a loaded
        solution, solved under another budget or on another device) the recorded plan
        rebuilt from the candidates, outside any trace, as `ensure_compiled` runs.
        """
        if record not in self._decisions:
            if self.group is not None and record == self.record:
                self._decisions[record] = self._decision_program(self.group.plan)
            else:
                _run_outside_trace(
                    functools.partial(
                        self._restore, record=record, flat_params=_shapes(flat_params)
                    )
                )
        return self._decisions[record]

    def __call__(
        self,
        *,
        period: Period,
        age: ValueND,
        next_regime_to_V_arr: Mapping[RegimeName, FloatND],
        flat_params: FlatParamsView,
        **grids: ValueND,
    ) -> FloatND:
        self.ensure_compiled(flat_params)
        if self.program is None:
            msg = f"{self.__name__}: no admitted program"
            raise RuntimeError(msg)
        if self.composition is not None:
            value = self._composed(
                period=period,
                next_regime_to_V_arr=next_regime_to_V_arr,
                flat_params=flat_params,
            )
            return value if self.collective else value[..., None]
        v_next = {
            t: codegen.without_members_axis(v=v, rank=self.v_rank[t], target=t)
            for t, v in next_regime_to_V_arr.items()
        }
        value = self.program(
            period=period,
            age=age,
            next_regime_to_V_arr=v_next,
            flat_params=flat_params,
            **grids,
        )
        # a regime's value carries a trailing axis of its members: the program's
        # own with several, added for one
        return value if self.collective else value[..., None]


def _composed_value(
    *,
    built: Built,
    period: Period,
    next_regime_to_V_arr: Mapping[RegimeName, FloatND],
    flat_params: FlatParamsView,
) -> FloatND:
    """Return the root's value under its composition action's rule."""
    values, defined = built.answer(
        period=period, v_next=next_regime_to_V_arr, flat_params=flat_params
    )
    ir = built.root.ir
    if CURRENT_DRAW in ir.keep:
        with params.runtime(flat_params):
            weights = root_weights(root=built.root, period=period)
        value = composition_expectation(
            values=values,
            defined=defined,
            weights=weights,
            n_states=len(ir.states),
        )
    else:
        value = jnp.where(defined[..., None], values, -jnp.inf)
    return value if ir.collective else value[..., 0]


def _run_outside_trace(fn: Callable[[], None]) -> None:
    """Run `fn()` on a fresh thread (no JAX trace active there), re-raising."""
    errors: list[BaseException] = []
    ctx = contextvars.copy_context()

    def target() -> None:
        try:
            ctx.run(fn)
        except BaseException as e:  # noqa: BLE001 - re-raised on the calling thread
            errors.append(e)

    thread = threading.Thread(target=target, name="factored-grid-search-lowering")
    thread.start()
    thread.join()
    if errors:
        raise errors[0]


@dataclasses.dataclass(frozen=True)
class _Arguments:
    """The program's inputs, as pylcm hands them to every core (CoreProgram layout)."""

    targets: tuple[RegimeName, ...]

    def __call__(
        self, context: CoreBuildContext
    ) -> Mapping[ReferenceName, PytreeValue | ShapeDtypePytree]:
        # pylcm hands every core a solve context: its state space and ages are set
        sas = cast("StateActionSpace", context.state_action_space)
        ages = cast("TimeAxis", context.ages)
        arguments = MappingProxyType(
            {
                **dict(sas.states),
                **dict(sas.actions),
                "next_regime_to_V_arr": MappingProxyType(
                    {t: context.next_regime_to_V_arr[t] for t in self.targets}
                ),
                "flat_params": context.flat_params,
                "period": jnp.int32(context.period),
                "age": jnp.asarray(ages.values[context.period]),
            }
        )
        return cast("Mapping[ReferenceName, PytreeValue | ShapeDtypePytree]", arguments)


@dataclasses.dataclass(frozen=True)
class _Kernel:
    """A period kernel dispatching the group's factored program."""

    programs: MappingProxyType[str, CoreProgram]
    lazy: _LazyGroupProgram

    def core_programs(self) -> MappingProxyType[str, CoreProgram]:
        """Return the kernel's programs: values only, and values and plan record."""
        return self.programs

    def with_fixed_params(self, *, fixed_flat_params: FlatParams) -> Self:
        """Bind the regime's fixed params, and its edges', into the group's program.

        The group's periods share one program object, so they share one binding.
        pylcm hands the regime's fixed params and its edges' fixed params apart; the
        front end reads them together, as the engine's resolved fixed params.
        """
        name = self.lazy.build.regime_name
        own = cast("FlatParamsLevel", fixed_flat_params.get(name, {}))
        edges = cast(
            "Mapping[RegimeName, FlatParamsLevel]", fixed_flat_params.get("edges", {})
        )
        self.lazy.fixed = cast(
            "Mapping[QualifiedName, ParamsLeaf]", {**own, **edges.get(name, {})}
        )
        return self

    def with_composition_contexts(
        self, *, contexts: Mapping[RegimeName, SolverBuildContext], period: int
    ) -> Self:
        """Solve the regime's composition action here, from every regime's context.

        pylcm calls this, instead of installing its own composition queries, for a
        regime that declares a composition action. The kernel then reads the
        next-period values of its destinations' targets as well.
        """
        reads = self.lazy.read_targets(contexts)
        regime = self.lazy.build.regime_name
        programs = {
            name: dataclasses.replace(
                program,
                argument_builder=_Arguments(targets=reads),
                requirements=dataclasses.replace(
                    program.requirements,
                    value_reads=_value_reads(
                        regime=regime, period=period, targets=reads
                    ),
                ),
            )
            for name, program in self.programs.items()
        }
        return dataclasses.replace(self, programs=MappingProxyType(programs))

    def __call__(
        self,
        *,
        compiled_cores: Mapping[str, Callable[..., PytreeValue]],
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: Mapping[RegimeName, FloatND],
        next_regime_to_continuation: Mapping[RegimeName, ContinuationPayload],
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,  # noqa: ARG002
        edge_regime_to_V_arr: Mapping[RegimeName, FloatND] | None = None,
    ) -> KernelOutput:
        if edge_regime_to_V_arr is not None:
            raise UnsupportedModelError(
                regime=self.lazy.build.regime_name, reason="gated regime edges"
            )
        context = CoreBuildContext(
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=flat_params,
            period=period,
            ages=ages,
        )
        if REPLAY in compiled_cores:
            # simulation will replay this period: the value and the plan record
            arguments = self.programs[REPLAY].argument_builder(context)
            value, record = cast(
                "tuple[FloatND, IntND]", compiled_cores[REPLAY](**arguments)
            )
            return KernelOutput(value=value, replay={DECISION_KEY: record})
        arguments = self.programs[CORE].argument_builder(context)
        return KernelOutput(value=cast("FloatND", compiled_cores[CORE](**arguments)))


class _WithRecord:
    """The group's program, also returning its plan record (the replay program)."""

    def __init__(self, lazy: _LazyGroupProgram) -> None:
        self.lazy = lazy
        self.__name__ = f"{lazy.__name__}_replay"

    def __call__(
        self,
        *,
        period: Period,
        age: ValueND,
        next_regime_to_V_arr: Mapping[RegimeName, FloatND],
        flat_params: FlatParamsView,
        **grids: ValueND,
    ) -> tuple[FloatND, IntND]:
        value = self.lazy(
            period=period,
            age=age,
            next_regime_to_V_arr=next_regime_to_V_arr,
            flat_params=flat_params,
            **grids,
        )
        return value, jnp.asarray(self.lazy.record, dtype=_RECORD_DTYPE)


def _record_authority(record: IntND) -> ArtifactAuthority:
    """Return the plan record's authority: its layout, checkable alone."""
    dtype = str(record.dtype)
    shape = (PLAN_RECORD_SIZE,)
    return ArtifactAuthority(
        descriptor=ArtifactDescriptor(
            key=DECISION_KEY,
            channel=ArtifactChannel.REPLAY,
            persistence=PersistencePolicy.MODEL_VERIFIABLE,
            payload_type_id="jax.Array",
            named_axes=(_RECORD_AXIS.descriptor,),
            leaf_descriptors=(
                LeafDescriptor(
                    path=(), shape=shape, dtype=dtype, axis_names=_RECORD_AXES
                ),
            ),
            required_for=frozenset({ROUTE_IDENTITY}),
            required=True,
        ),
        payload_runtime_type=jax.Array,
        template=record,
        axes=(_RECORD_AXIS,),
        leaves={
            (): LeafAuthority(
                path=(),
                runtime_type=jax.Array,
                shape=shape,
                dtype=dtype,
                axis_names=_RECORD_AXES,
            )
        },
        consumer_route=ROUTE_IDENTITY,
        required=True,
    )


@dataclasses.dataclass(frozen=True, eq=False)
class FactoredReplayRoute:
    """Simulation decides with the solve's plan: the actions attaining its V.

    pylcm hands the reader the stored next-period values and the parameters
    (`ReplayInputs`); the reader runs the period's decision program
    (`codegen.decision_program`) at the agents' states. On the grid its V is the
    solve's, so the action is the solve's argmax there, ties included.
    """

    plugin: SolverIdentity
    lazies: dict[int, _LazyGroupProgram]
    """Each period's group program."""

    reads_replay_inputs = True

    @property
    def identity(self) -> ReplayRouteIdentity:
        """Return the route's durable identity."""
        return ROUTE_IDENTITY

    @property
    def plugin_identity(self) -> SolverIdentity:
        """Return the solver implementing the route."""
        return self.plugin

    @property
    def replay_mode(self) -> ReplayMode:
        """Return how the decision is obtained: exactly as the solve decided."""
        return ReplayMode.EXACT_REPLAY

    @property
    def payload_type(self) -> type[jax.Array]:
        """Return the retained payload's class: the plan record."""
        return jax.Array

    @property
    def policy_applicable(self) -> bool:
        """Return whether the route publishes a replay payload: it does."""
        return True

    @property
    def policy_required(self) -> bool:
        """Return whether every solve must retain the payload: it must."""
        return True

    @property
    def consumer_route(self) -> str:
        """Return the reader consuming the payload."""
        return ROUTE_IDENTITY.route_id

    def requirements(self, *, context: ReplayModelContext) -> ReplayRouteRequirements:
        """Return the artifacts the route reads: the plan record."""
        del context
        return ReplayRouteRequirements(required_artifacts=frozenset({DECISION_KEY}))

    def validate(
        self, *, snapshot: ReplayRouteSnapshot, context: SimulationBuildContext
    ) -> None:
        """Check that the stored plan record has the record's layout."""
        record = snapshot.artifacts[DECISION_KEY]
        if not isinstance(record, jax.Array) or record.shape != (PLAN_RECORD_SIZE,):
            msg = f"plan record of {context.regime_name} has the wrong layout"
            raise ValueError(msg)

    def build_reader(
        self, *, snapshot: ReplayRouteSnapshot, context: SimulationBuildContext
    ) -> _DecisionReader:
        """Return the reader deciding with the plan of the context's period."""
        record = snapshot.artifacts[DECISION_KEY]
        if isinstance(record, Tracer):
            msg = "the factored replay reader needs the concrete plan record"
            raise TypeError(msg)
        return _DecisionReader(
            lazy=self.lazies[context.step],
            record=tuple(int(x) for x in np.asarray(record)),
            nodes=MappingProxyType(
                {**dict(context.state_nodes), **dict(context.action_nodes)}
            ),
        )


@dataclasses.dataclass(frozen=True, eq=False)
class _DecisionReader:
    """One period's decisions: the group's plan at the agents' states."""

    lazy: _LazyGroupProgram
    record: tuple[int, ...]
    """The plan the solve admitted for this period (`admission.plan_record`)."""

    nodes: MappingProxyType[StateOrActionName, FloatND | IntND]

    def __call__(
        self,
        *,
        states: Mapping[StateName, FloatND | IntND],
        fallback_actions: Mapping[ActionName, ValueND],
        inputs: ReplayInputs | None = None,
    ) -> ActionOutput:
        if inputs is None:
            msg = "the factored replay reader needs pylcm's ReplayInputs"
            raise TypeError(msg)
        if not fallback_actions:
            return ActionOutput(actions={})  # no action to choose
        lazy = self.lazy
        flat_params = cast("FlatParamsView", inputs.flat_params)
        # the recorded plan: the one this solve admitted, or for a loaded solution the
        # one its solve admitted, rebuilt without admission
        decisions = lazy.decisions(record=self.record, flat_params=flat_params)
        v_next = {
            t: codegen.without_members_axis(v=v, rank=lazy.v_rank[t], target=t)
            for t, v in inputs.next_regime_to_V_arr.items()
            if t in lazy.v_rank
        }
        n = int(jnp.shape(next(iter(fallback_actions.values())))[0])
        actions, _ = decisions(
            states=states,
            nodes=self.nodes,
            next_regime_to_V_arr=v_next,
            flat_params=flat_params,
            period=inputs.period,
            n_agents=n,
            taste_shock_noise=inputs.taste_shock_noise,
            current_shocks=inputs.current_shocks,
        )
        return ActionOutput(actions=actions)


def _value_reads(
    *, regime: RegimeName, period: int, targets: tuple[RegimeName, ...]
) -> tuple[ValueRead, ...]:
    return tuple(
        ValueRead(
            target=ValueArtifactAddress(
                kind=ValueArtifactKind.REGIME_VALUE, period=period + 1, regime=t
            ),
            source=ValueConsumerAddress(
                source_period=period,
                source_regime=regime,
                core_key=CORE,
                channel=ValueInputChannel.NEXT_REGIME_VALUE,
                path=(t,),
            ),
        )
        for t in targets
    )


def build_factored_kernels(
    *,
    build: SolverBuildContext,
    verbose: bool,
    identity: SolverIdentity,
) -> SolutionKernels:
    """Return the factored kernels for this regime.

    Raises:
        UnsupportedModelError: If the regime uses a construct the compiler does not
            support.
    """
    regime = build.regime_name
    reason = unsupported_reason(build)
    if reason is not None:
        raise UnsupportedModelError(regime=regime, reason=reason)
    # simulation decides with this regime's plan: pylcm hands the reader the stored
    # values, the parameters, the taste noise and the realised current shocks
    route = FactoredReplayRoute(plugin=identity, lazies={})
    record = jnp.zeros((PLAN_RECORD_SIZE,), dtype=_RECORD_DTYPE)
    groups: dict[tuple[tuple[RegimeName, ...], Hashable], list[int]] = {}
    for period in build.regimes_to_active_periods[regime]:
        targets = _targets(build=build, period=period)
        key = (targets, _period_signature(build=build, period=period))
        groups.setdefault(key, []).append(period)
    kernels: dict[int, _Kernel] = {}
    keys: dict[int, Hashable] = {}
    for (targets, _signature), periods in groups.items():
        lazy = _LazyGroupProgram(
            build=build,
            periods=tuple(periods),
            targets=targets,
            verbose=verbose,
        )
        with_record = _WithRecord(lazy)  # one callable for the group, as `lazy`
        for period in periods:
            # the values-only program, replaced by the replay one when the solve is
            # to be simulated
            program = CoreProgram(
                name=CORE,
                function=lazy,
                argument_builder=_Arguments(targets=targets),
                requirements=CoreExecutionRequirements(
                    value_reads=_value_reads(
                        regime=regime, period=period, targets=targets
                    )
                ),
                output_roles=OutputRole.VALUE,
                disposition=CoreExecutionDisposition.DENSE,
                disposition_reason="factored_plan_owns_its_loops",
                scope=ProgramScope.VALUES_ONLY,
            )
            replay = dataclasses.replace(
                program,
                name=REPLAY,
                function=with_record,
                output_roles=(
                    OutputRole.VALUE,
                    StateAxesLeading(
                        state_names=(), dtype=record.dtype, shape=record.shape
                    ),
                ),
                scope=ProgramScope.REPLAY,
                retained_artifact_keys=(DECISION_KEY,),
                retained_artifact_payload_types={DECISION_KEY: jax.Array},
                replaces_program=CORE,
            )
            route.lazies[period] = lazy
            kernels[period] = _Kernel(
                programs=MappingProxyType({CORE: program, REPLAY: replay}), lazy=lazy
            )
            keys[period] = ("factored_grid_search", regime, tuple(periods))
    return SolutionKernels(
        period_kernels=MappingProxyType(kernels),
        period_group_keys=MappingProxyType(keys),
        replay_route=route,
        artifact_authorities=MappingProxyType(
            {DECISION_KEY: _record_authority(record)}
        ),
    )


def _period_signature(*, build: SolverBuildContext, period: int) -> Hashable:
    """Return what must agree for two periods to share a program, as pylcm resolves it.

    The signature of every age/period-specialized function, the regime's state nodes,
    the targets' grids as this period reads them (period + 1), and the current shocks'
    node banks (resolved per exact age).
    """
    sig: list[Hashable] = []
    for name, f in {**build.functions, **build.constraints}.items():
        if isinstance(f, PeriodizedEconFunction):
            sig.append((name, f.signature(period)))
    if build.period_to_state_nodes is not None:
        for name, nodes in sorted(build.period_to_state_nodes.get(period, {}).items()):
            sig.append((name, np.asarray(nodes).tobytes()))
    if build.period_to_regime_v_interp is not None:
        infos = _target_infos(build=build, period=period + 1)
        for target, info in sorted(infos.items()):
            for name, grid in sorted(
                {**info.discrete_states, **info.continuous_states}.items()
            ):
                values = _grid_values(grid)
                sig.append((target, name, None if values is None else values.tobytes()))
    plan = build.current_iid_plans.get(period)
    if plan is not None:
        leaves = jax.tree.leaves(plan.node_operands)
        sig.append(("shocks", tuple(np.asarray(leaf).tobytes() for leaf in leaves)))
    return tuple(sig)
