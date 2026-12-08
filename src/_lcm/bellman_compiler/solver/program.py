"""One period group's program: lowered, planned and admitted at its first trace.

pylcm lowers a regime's programs inside `model.solve()`, with traced parameters. The
group's `LazyGroupProgram` builds the front end's `ModelContext` then, lowers and
plans the group, admits a schedule by XLA's memory report (`admission.compile_group`)
and traces the admitted program into pylcm's.
"""

import contextvars
import functools
import os
import threading
from collections.abc import Callable, Mapping
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.bellman_compiler.backend import codegen
from _lcm.bellman_compiler.backend.planner import BellmanPlan
from _lcm.bellman_compiler.frontend.context import (
    CURRENT_DRAW,
    ModelContext,
    NotRepresentable,
)
from _lcm.bellman_compiler.ir import params
from _lcm.bellman_compiler.ir.graph import Period, carries_member_axis
from _lcm.bellman_compiler.ir.params import FlatParamsView
from _lcm.bellman_compiler.solver.admission import (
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
)
from _lcm.bellman_compiler.solver.composition import build as build_composition
from _lcm.bellman_compiler.solver.composition import (
    expectation as composition_expectation,
)
from _lcm.bellman_compiler.solver.model_context import (
    solver_model_context,
    target_grid_values,
    targets_of_period,
)
from _lcm.solution.contract import (
    SolverBuildContext,
)
from _lcm.typing import (
    ParamsLeaf,
    QualifiedName,
    ShapeDtypePytree,
)
from lcm.exceptions import UnsupportedModelError
from lcm.typing import (
    FloatND,
    RegimeName,
    ValueND,
)

CORE = "main"
REPLAY = "replay"

# The flat parameters as shape and dtype descriptors.
type FlatParamsShapes = Mapping[RegimeName, ShapeDtypePytree]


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


class LazyGroupProgram:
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
                    dict.fromkeys(
                        targets_of_period(build=contexts[regime], period=period)
                    )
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
