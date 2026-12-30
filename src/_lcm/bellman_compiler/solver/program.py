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
from dataclasses import dataclass, replace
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
from _lcm.bellman_compiler.ir.graph import (
    Period,
    VarName,
    carries_member_axis,
    read_only_grid,
)
from _lcm.bellman_compiler.ir.params import FlatParamsLevel, FlatParamsView, Params
from _lcm.bellman_compiler.solver.admission import (
    CompiledGroup,
    PlanOptions,
    compile_group,
    log_progress,
)
from _lcm.bellman_compiler.solver.composition import (
    Built,
    SolveGrids,
    observed_expectation,
    root_weights,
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
from _lcm.composition_actions import reached_regimes
from _lcm.solution.contract import (
    SolverBuildContext,
)
from _lcm.typing import (
    FlatEdgeParams,
    FlatParams,
    FlatRegimeParams,
    ParamsLeaf,
    QualifiedName,
    ReadOnlyHostArray,
    ShapeDtypePytree,
    StateName,
)
from lcm._solver_api.shared_cache import SharedCache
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


@dataclass(frozen=True, kw_only=True, eq=False)
class _CompiledGroup:
    """What compiling a group yields: its front-end view and its admitted program."""

    ctx: ModelContext
    """The front end's view of the group."""

    program: codegen.Program
    """The admitted program; the root's program for a composition action."""

    group: CompiledGroup | None
    """The admitted plan, for a group without a composition action."""

    composition: Built | None
    """The composition action's problems, for a regime that declares one."""

    v_rank: frozendict[RegimeName, int]
    """Per target, the rank of V' as the programs read it."""


class LazyGroupProgram:
    """One period group's program: lowered, planned and admitted at its first trace.

    pylcm requires the periods it groups under one key to reach one callable object,
    so every period of the group shares this instance. Binding fixed parameters or
    every regime's context returns another instance, built once per binding and
    shared by every period that asks for it. The compiled program is built once per
    instance, at its first trace, and held in a cache.
    """

    def __init__(
        self,
        *,
        build: SolverBuildContext,
        periods: tuple[int, ...],
        targets: tuple[RegimeName, ...],
        verbose: bool,
        fixed_flat_params: FlatParams = frozendict({}),
        contexts: frozendict[RegimeName, SolverBuildContext] | None = None,
        component_state: StateName | None = None,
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
        self.fixed_flat_params = fixed_flat_params
        """The model's fixed flat parameters, by regime and under `edges` by regime."""
        # the targets' grids as this group reads them, at build (outside any trace)
        self.target_grids = target_grid_values(build=build, period=periods[0])
        self.component_state = component_state
        """The state the solve holds one code of at a time; None if it holds all."""
        self.contexts = contexts
        """Every regime's build context, for a regime with a composition action."""
        self._compiled: SharedCache[tuple[()], _CompiledGroup] = SharedCache()
        """The compiled group, built at the first trace; a copy or pickle drops it."""
        self._with_fixed: SharedCache[int, tuple[FlatParams, LazyGroupProgram]] = (
            SharedCache()
        )
        """Per bound parameters object, the instance binding it."""
        self._by_component: SharedCache[StateName, LazyGroupProgram] = SharedCache()
        """Per state solved one code at a time, the program of one code."""
        self._by_period: SharedCache[
            int,
            tuple[
                frozendict[RegimeName, SolverBuildContext],
                frozendict[int, LazyGroupProgram],
            ],
        ] = SharedCache()
        """Per contexts object, the program of each period's agreeing periods."""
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

    def _derived(
        self,
        *,
        periods: tuple[int, ...],
        fixed_flat_params: FlatParams,
        contexts: frozendict[RegimeName, SolverBuildContext] | None,
    ) -> LazyGroupProgram:
        """Return a fresh instance of this group's declaration with other bindings."""
        return type(self)(
            build=self.build,
            periods=periods,
            targets=self.targets,
            verbose=self.verbose,
            fixed_flat_params=fixed_flat_params,
            contexts=contexts,
            component_state=self.component_state,
        )

    def for_component(self, *, state_name: StateName) -> LazyGroupProgram:
        """Return the program that solves one code of `state_name`, shared by all codes.

        The code itself is an input of the program; the plan depends on the number of
        codes only.
        """
        return self._by_component.get_or_build(
            key=state_name,
            build=lambda: LazyGroupProgram(
                build=self.build,
                periods=self.periods,
                targets=self.targets,
                verbose=self.verbose,
                fixed_flat_params=self.fixed_flat_params,
                contexts=self.contexts,
                component_state=state_name,
            ),
        )

    def with_fixed_params(self, *, fixed_flat_params: FlatParams) -> LazyGroupProgram:
        """Return the instance that binds `fixed_flat_params`, one per bound object.

        Every period of the group asks with the same parameters object, so every
        period reaches the same instance.
        """
        _, bound = self._with_fixed.get_or_build(
            key=id(fixed_flat_params),
            build=lambda: (
                fixed_flat_params,
                self._derived(
                    periods=self.periods,
                    fixed_flat_params=fixed_flat_params,
                    contexts=self.contexts,
                ),
            ),
            accept=lambda entry: entry[0] is fixed_flat_params,
        )
        return bound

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
        _, by_period = self._by_period.get_or_build(
            key=id(contexts),
            build=lambda: (contexts, self._split(contexts=contexts)),
            accept=lambda entry: entry[0] is contexts,
        )
        return cast("Self", by_period[period])

    def _split(
        self, *, contexts: frozendict[RegimeName, SolverBuildContext]
    ) -> frozendict[int, LazyGroupProgram]:
        """Return, per period, one instance for the periods whose problems agree."""
        groups: dict[Hashable, list[int]] = {}
        for p in self.periods:
            key = self._composition_signature(contexts=contexts, period=p)
            groups.setdefault(key, []).append(p)
        by_period: dict[int, LazyGroupProgram] = {}
        for periods in groups.values():
            split = self._derived(
                periods=tuple(periods),
                fixed_flat_params=self.fixed_flat_params,
                contexts=contexts,
            )
            by_period.update(dict.fromkeys(periods, split))
        return frozendict(by_period)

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
        """Return the targets the group reads, under every regime's context.

        A composition action's rule solves its destinations' problems, which read
        their own targets' next-period values.
        """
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
        ctx = solver_model_context(
            build=self.build,
            flat=flat,
            fixed=self.fixed_for(regime=self.build.regime_name),
            target_grids=self.target_grids,
            period=self.periods[0],
        )
        if self.component_state is None:
            return ctx
        return _one_code(ctx=ctx, state_name=self.component_state)

    def _read_ranks(self, ctx: ModelContext) -> frozendict[RegimeName, int]:
        """Return V' as the programs read it: the target's states, one axis each."""
        return frozendict(
            {
                t: len(spec.shape)
                for t, spec in codegen.v_specs(ctx=ctx, targets=self.targets).items()
            }
        )

    def _law_invalid(
        self,
        *,
        ctx: ModelContext,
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
        plan = ctx.current_plan
        if plan is None:
            return jnp.zeros((), dtype=bool)
        names = tuple(sorted(n for n in plan.state_inputs if n in states))
        group_params = current_group_params(
            ctx=ctx, plan=plan, params=Params(flat=flat_params)
        )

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

    def compile(self, flat_params: FlatParamsShapes) -> _CompiledGroup:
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
                composition = build_composition(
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
            return _CompiledGroup(
                ctx=ctx,
                program=composition.root.program,
                group=None,
                composition=composition,
                v_rank=self._read_ranks(ctx),
            )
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
        compiled = _CompiledGroup(
            ctx=ctx,
            program=codegen.emit(group.plan),
            group=group,
            composition=None,
            v_rank=self._read_ranks(ctx),
        )
        if log:
            log(f"  admitted {group.plan.schedule.describe()}, {group.plan.admission}")
        return compiled

    def ensure_compiled(self, flat_params: FlatParamsView) -> _CompiledGroup:
        """Compile the group once, outside any trace, from the parameters' shapes.

        pylcm calls the program while tracing its own, where every JAX operation (even
        `jnp.zeros`) is staged. Lowering and admission need concrete values and compile
        programs of their own, so they run on a thread of their own: JAX's trace state
        is per thread. Only shapes cross over.
        """
        # a construct the lowering does not represent raises `NotRepresentable`
        # where it is recognised, which `compile` reports as a refusal; any other
        # error is a bug and propagates as it is
        return self._compiled.get_or_build(
            key=(),
            build=functools.partial(
                _run_outside_trace,
                functools.partial(
                    self.compile, flat_params=_shapes(self.with_fixed(flat_params))
                ),
            ),
        )

    @property
    def compiled(self) -> _CompiledGroup | None:
        """The compiled group, or `None` before the group's first trace."""
        return self._compiled.get(())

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
        compiled = self.ensure_compiled(flat_params)
        flat_params = self.with_fixed(flat_params)
        invalid = self._law_invalid(
            ctx=compiled.ctx,
            period=period,
            age=age,
            flat_params=flat_params,
            states=frozendict(grids),
        )
        if compiled.composition is not None:
            for destination in compiled.composition.destinations:
                invalid |= self._law_invalid(
                    ctx=destination,
                    period=period,
                    age=age,
                    flat_params=flat_params,
                    states=frozendict(),
                )
            value = _composed_value(
                built=compiled.composition,
                period=period,
                next_regime_to_V_arr=next_regime_to_V_arr,
                flat_params=flat_params,
                solve_grids=SolveGrids(
                    regime=self.build.regime_name,
                    grids=frozendict(grids),
                    params=Params(flat=flat_params),
                ),
            )
            return (value if self.collective else value[..., None]), invalid
        v_next = frozendict(
            {
                t: codegen.without_members_axis(v=v, rank=compiled.v_rank[t], target=t)
                for t, v in next_regime_to_V_arr.items()
            }
        )
        value = compiled.program(
            period=period,
            age=age,
            next_regime_to_V_arr=v_next,
            flat_params=flat_params,
            **grids,
        )
        # a regime's value carries a trailing axis of its members: the program's
        # own with several, added for one
        return (value if self.collective else value[..., None]), invalid


def _one_code(*, ctx: ModelContext, state_name: StateName) -> ModelContext:
    """Return `ctx` with one code of `state_name`, here and in every target.

    The first code stands for every code: the grids reach the program as inputs, and
    a value that holds a single code is read at its only position.
    """

    def narrowed(
        grids: frozendict[VarName, ReadOnlyHostArray],
    ) -> frozendict[VarName, ReadOnlyHostArray]:
        if state_name not in grids:
            return grids
        return grids | {state_name: read_only_grid(grids[state_name][:1])}

    return replace(
        ctx,
        grids=narrowed(ctx.grids),
        targets=frozendict(
            {
                name: replace(target, grids=narrowed(target.grids))
                for name, target in ctx.targets.items()
            }
        ),
    )


def _composed_value(
    *,
    built: Built,
    period: Period,
    next_regime_to_V_arr: frozendict[RegimeName, FloatND],
    flat_params: FlatParamsView,
    solve_grids: SolveGrids,
) -> FloatND:
    """Return the root's value under its composition action's rule."""
    params = Params(flat=flat_params)
    values, defined = observed_expectation(
        answer=built.answer(
            period=period,
            v_next=next_regime_to_V_arr,
            flat_params=flat_params,
            solve_grids=solve_grids,
        ),
        period=period,
        params=params,
    )
    ir = built.root.ir
    if CURRENT_DRAW in ir.keep:
        weights = root_weights(
            root=built.root,
            period=period,
            solve_grids=solve_grids,
            params=params,
        )
        value = composition_expectation(
            values=values,
            defined=defined,
            weights=weights,
            axis=len(ir.states),
        )
    else:
        value = jnp.where(defined[..., None], values, -jnp.inf)
    return value if ir.collective else value[..., 0]


def _run_outside_trace[T](fn: Callable[[], T]) -> T:
    """Run `fn()` on a fresh thread (no JAX trace active there); return or re-raise."""
    outcome: list[tuple[T] | BaseException] = []
    ctx = contextvars.copy_context()

    def target() -> None:
        try:
            outcome.append((ctx.run(fn),))
        except BaseException as e:  # noqa: BLE001 - re-raised on the calling thread
            outcome.append(e)

    thread = threading.Thread(target=target, name="factored-grid-search-lowering")
    thread.start()
    thread.join()
    (result,) = outcome
    if isinstance(result, BaseException):
        raise result
    return result[0]
