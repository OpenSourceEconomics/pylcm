"""One period group's program: lowered, planned and admitted at its first trace.

pylcm lowers a regime's programs inside `model.solve()`, with traced parameters. The
group's `LazyGroupProgram` builds the front end's `ModelContext` then, lowers and
plans the group, admits a schedule by XLA's memory report (`admission.compile_group`)
and traces the admitted program into pylcm's.
"""

import contextvars
import functools
import threading
from collections.abc import Callable, Hashable
from typing import Self, cast

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.bellman_compiler.backend import codegen
from _lcm.bellman_compiler.frontend.context import (
    CURRENT_DRAW,
    ModelContext,
    NotRepresentable,
)
from _lcm.bellman_compiler.frontend.functions import current_group_params
from _lcm.bellman_compiler.ir import params
from _lcm.bellman_compiler.ir.graph import Period, VarName, carries_member_axis
from _lcm.bellman_compiler.ir.params import FlatParamsLevel, FlatParamsView
from _lcm.bellman_compiler.solver.admission import (
    CompiledGroup,
    PlanOptions,
    compile_group,
    log_progress,
)
from _lcm.bellman_compiler.solver.composition import (
    Built,
    reached_regimes,
    root_weights,
    solving_on,
)
from _lcm.bellman_compiler.solver.composition import build as build_composition
from _lcm.bellman_compiler.solver.composition import (
    expectation as composition_expectation,
)
from _lcm.bellman_compiler.solver.model_context import (
    period_signature,
    solver_model_context,
    target_grid_values,
    targets_of_period,
)
from _lcm.solution.contract import (
    SolverBuildContext,
)
from _lcm.typing import (
    FlatEdgeParams,
    FlatParams,
    FlatRegimeParams,
    ParamsLeaf,
    QualifiedName,
    ShapeDtypePytree,
)
from lcm.exceptions import UnsupportedModelError
from lcm.typing import (
    FloatND,
    RegimeName,
    ScalarBool,
    ValueND,
)

CORE = "main"

# The flat parameters as shape and dtype descriptors.
type FlatParamsShapes = frozendict[RegimeName, ShapeDtypePytree]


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


# The plan budget when `ExecutionConfig` budgets nothing, on any device: the
# first schedule fits, as pylcm itself budgets nothing then.
_UNBUDGETED = 2**62


def _shapes(flat_params: FlatParamsView) -> FlatParamsShapes:
    """Return the parameters as shape and dtype descriptors, readable on any thread."""
    return jax.tree.map(
        lambda x: (
            jax.ShapeDtypeStruct(np.shape(x), jnp.asarray(x).dtype)
            if hasattr(x, "dtype") or isinstance(x, (bool, int, float, np.number))
            else x
        ),
        flat_params,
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
        self.memory_budget = _UNBUDGETED if budget is None else budget
        self.verbose = verbose
        self.collective = carries_member_axis(
            build.user_regimes[build.regime_name].members
        )
        """Whether the regime has several members: its value keeps their axis."""
        self.fixed_flat_params: FlatParams = frozendict({})
        """The model's fixed flat parameters, by regime and under `edges` by regime."""
        # the targets' grids as this group reads them, at build (outside any trace)
        self.target_grids = target_grid_values(build=build, period=periods[0])
        self.group: CompiledGroup | None = None
        self.ctx: ModelContext | None = None
        """The front end's view of the group, once compiled."""
        self.program: codegen.Program | None = None
        self.v_rank: frozendict[RegimeName, int] = frozendict()
        self.contexts: frozendict[RegimeName, SolverBuildContext] | None = None
        """Every regime's build context, for a regime with a composition action."""
        self.composition: Built | None = None
        self.by_period: frozendict[int, LazyGroupProgram] | None = None
        """Per period, the program of the periods whose composition problems agree."""
        self.__name__ = f"factored_{build.regime_name}_{periods[0]}_{periods[-1]}"

    @property
    def composes(self) -> bool:
        """Whether the regime declares a composition action (solved by its rule)."""
        return (
            self.build.user_regimes[self.build.regime_name].composition_action
            is not None
        )

    def fixed_for(self, *, regime: RegimeName) -> frozendict[QualifiedName, ParamsLeaf]:
        """Return a regime's fixed parameters and its edges', as one mapping.

        pylcm hands the regimes' fixed params and their edges' fixed params apart; the
        front end reads them together, as the engine's resolved fixed params.
        """
        own = cast("FlatRegimeParams", self.fixed_flat_params.get(regime, frozendict()))
        edges = cast(
            "FlatEdgeParams", self.fixed_flat_params.get("edges", frozendict())
        )
        return frozendict({**own, **edges.get(regime, frozendict())})

    def __getstate__(self) -> dict[str, object]:  # noqa: PAN001, IMM001 - the instance's own attributes, of every type; pickle's protocol takes a dict
        """Pickle the group's declaration; its lowered program is rebuilt on demand.

        A solve snapshot pickles the model. The lowered program holds traced jaxprs,
        which do not pickle, and is a cache the first call rebuilds from shapes.
        """
        state = dict(self.__dict__)
        state.update(
            group=None, ctx=None, program=None, composition=None, v_rank=frozendict()
        )
        return state

    def with_fixed(self, flat_params: FlatParamsView) -> FlatParamsView:
        """Return the parameters the program reads: the model's fixed ones included.

        pylcm binds a fixed parameter into the functions, so a function reads it as it
        reads a supplied one. The program reads every parameter from one mapping, so a
        fixed one is laid under the supplied ones, regime by regime and edge by edge.
        """
        fixed = self.fixed_flat_params
        if not fixed:
            return flat_params
        out: dict[RegimeName, FlatParamsLevel] = {}
        # Regimes in the order the fixed, then the supplied params name them; a
        # regime both name keeps its first slot.
        for r in (*fixed, *flat_params):
            if r == "edges":
                continue
            out[r] = frozendict(
                {
                    **cast("FlatParamsLevel", fixed.get(r, frozendict())),
                    **flat_params.get(r, frozendict()),
                }
            )
        fixed_edges = cast("FlatParamsView", fixed.get("edges", frozendict()))
        edges = cast("FlatParamsView", flat_params.get("edges", frozendict()))
        if fixed_edges or edges:
            out["edges"] = cast(
                "FlatParamsLevel",
                frozendict(
                    {
                        r: frozendict(
                            {
                                **fixed_edges.get(r, frozendict()),
                                **edges.get(r, frozendict()),
                            }
                        )
                        for r in (*fixed_edges, *edges)
                    }
                ),
            )
        return frozendict(out)

    def for_period(
        self, *, contexts: frozendict[RegimeName, SolverBuildContext], period: int
    ) -> Self:
        """Return the program of the group's periods whose composition problems agree.

        A composition action solves its destinations' problems in every period of the
        group, so the periods share one program only where those problems agree: the
        same targets, age-specialized functions, state nodes, target grids and current
        shocks. Periods that differ in any of these get a program of their own.
        """
        if self.by_period is None:
            groups: dict[Hashable, list[int]] = {}
            for p in self.periods:
                key = self._composition_signature(contexts=contexts, period=p)
                groups.setdefault(key, []).append(p)
            if len(groups) == 1:
                self.by_period = frozendict.fromkeys(self.periods, self)
            else:
                by_period: dict[int, LazyGroupProgram] = {}
                for periods in groups.values():
                    split = type(self)(
                        build=self.build,
                        periods=tuple(periods),
                        targets=self.targets,
                        verbose=self.verbose,
                    )
                    split.fixed_flat_params = self.fixed_flat_params
                    by_period.update(dict.fromkeys(periods, split))
                self.by_period = frozendict(by_period)
        return cast("Self", self.by_period[period])

    def _composition_signature(
        self, *, contexts: frozendict[RegimeName, SolverBuildContext], period: int
    ) -> Hashable:
        """Return what the composition problems of `period` depend on."""
        return tuple(
            (
                regime,
                targets_of_period(build=contexts[regime], period=period),
                period_signature(build=contexts[regime], period=period),
            )
            for regime in reached_regimes(
                regime=self.build.regime_name, user_regimes=self.build.user_regimes
            )
        )

    def read_targets(
        self, contexts: frozendict[RegimeName, SolverBuildContext]
    ) -> tuple[RegimeName, ...]:
        """Attach every regime's context; return the targets the group reads.

        A composition action's rule solves its destinations' problems, which read
        their own targets' next-period values.
        """
        self.contexts = contexts
        reads = set(self.targets)
        for regime in reached_regimes(
            regime=self.build.regime_name, user_regimes=self.build.user_regimes
        ):
            for period in self.periods:
                reads.update(targets_of_period(build=contexts[regime], period=period))
        return tuple(name for name in self.build.regime_names_by_id if name in reads)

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
            fixed=self.fixed_for(regime=self.build.regime_name),
            target_grids=self.target_grids,
            period=self.periods[0],
        )

    def _read_ranks(self, ctx: ModelContext) -> None:
        """Record V' as the programs read it: the target's states, one axis each."""
        self.v_rank = frozendict(
            {
                t: len(spec.shape)
                for t, spec in codegen.v_specs(ctx=ctx, targets=self.targets).items()
            }
        )

    def _law_invalid(
        self,
        *,
        period: Period,
        age: ValueND,
        flat_params: FlatParamsView,
        states: frozendict[VarName, ValueND],
    ) -> ScalarBool:
        """Whether the current shocks' law is invalid at some state, as GridSearch asks.

        pylcm's current-IID law reports a law it cannot realise (a negative standard
        deviation, probabilities off the simplex) as invalid; `GridSearch` refuses the
        solve then, and so does this kernel. Traced inside the group's program, so the
        flag leaves the device with the value.
        """
        ctx = self.ctx
        plan = ctx.current_plan if ctx is not None else None
        if ctx is None or plan is None:
            return jnp.zeros((), dtype=bool)
        names = tuple(sorted(n for n in plan.state_inputs if n in states))
        with params.runtime(flat_params):
            group_params = current_group_params(ctx=ctx, plan=plan)

        def valid_at(point: frozendict[VarName, ValueND]) -> ValueND:
            _, _, valid = plan.realise_nodes(
                arguments=frozendict({**point, "period": period, "age": age}),
                group_params=group_params,
                node_operands=plan.node_operands,
                indices=plan.indices,
            )
            return jnp.all(valid)

        if not names:
            return ~valid_at(frozendict())
        mesh = jnp.meshgrid(*(jnp.asarray(states[n]) for n in names), indexing="ij")
        points = frozendict(
            {n: m.reshape(-1) for n, m in zip(names, mesh, strict=True)}
        )
        return ~jnp.all(jax.vmap(valid_at)(points))

    def compile(self, flat_params: FlatParamsShapes) -> None:
        """Lower, plan and admit the group from the parameters' shapes."""
        ctx = self._context(flat_params)
        self.ctx = ctx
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
                    fixed=frozendict(
                        {r: self.fixed_for(regime=r) for r in self.contexts}
                    ),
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
        if self.program is None:
            # a construct the lowering does not represent raises `NotRepresentable`
            # where it is recognised, which `compile` reports as a refusal; any other
            # error is a bug and propagates as it is
            _run_outside_trace(
                functools.partial(
                    self.compile, flat_params=_shapes(self.with_fixed(flat_params))
                )
            )

    def _composed(
        self,
        *,
        period: Period,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        flat_params: FlatParamsView,
        grids: frozendict[VarName, ValueND],
    ) -> FloatND:
        with solving_on(regime=self.build.regime_name, grids=grids):
            return _composed_value(
                built=cast("Built", self.composition),
                period=period,
                next_regime_to_V_arr=next_regime_to_V_arr,
                flat_params=flat_params,
            )

    def __call__(
        self,
        *,
        period: Period,
        age: ValueND,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        flat_params: FlatParamsView,
        **grids: ValueND,
    ) -> tuple[FloatND, ScalarBool]:
        """Return the group's value and whether the current shocks' law is invalid."""
        self.ensure_compiled(flat_params)
        flat_params = self.with_fixed(flat_params)
        if self.program is None:
            msg = f"{self.__name__}: no admitted program"
            raise RuntimeError(msg)
        invalid = self._law_invalid(
            period=period, age=age, flat_params=flat_params, states=frozendict(grids)
        )
        if self.composition is not None:
            value = self._composed(
                period=period,
                next_regime_to_V_arr=next_regime_to_V_arr,
                flat_params=flat_params,
                grids=frozendict(grids),
            )
            return (value if self.collective else value[..., None]), invalid
        v_next = frozendict(
            {
                t: codegen.without_members_axis(v=v, rank=self.v_rank[t], target=t)
                for t, v in next_regime_to_V_arr.items()
            }
        )
        value = self.program(
            period=period,
            age=age,
            next_regime_to_V_arr=v_next,
            flat_params=flat_params,
            **grids,
        )
        # a regime's value carries a trailing axis of its members: the program's
        # own with several, added for one
        return (value if self.collective else value[..., None]), invalid


def _composed_value(
    *,
    built: Built,
    period: Period,
    next_regime_to_V_arr: frozendict[RegimeName, FloatND],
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
