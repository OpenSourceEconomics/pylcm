"""FactoredGridSearch as a pylcm solver: `Regime(..., solver=FactoredGridSearch())`.

pylcm builds one regime's period kernels from a `SolverBuildContext` when the `Model` is
constructed, before any parameter exists, and lowers and compiles the kernels' programs
inside `model.solve()`. This module fits the factored solver into that contract:

- At `Model(...)`: decide per regime whether the IR lowers it. If not, the regime gets
  GridSearch's own kernels (`FactoredGridSearch` is a `GridSearch` subclass, so pylcm
  treats it as shipped and replays its decisions like GridSearch's). If it does, every
  period group gets one shared `_LazyGroupProgram`, and each period a `CoreProgram` over
  it that declares the targets' values it reads.
- At the first trace of a group's program (pylcm lowering it inside `model.solve()`):
  build the front end's `ModelContext` from the build context, the traced parameters'
  shapes and the fixed parameters, lower and plan the group, compile its candidate
  schedules and admit one by XLA's memory analysis (`solver.compile_group`), then trace
  the admitted program into pylcm's.

Grid values: grids whose points come from parameters are placeholders (NaN) at build.
The regime's own states and actions reach the program as arguments, so they are fine;
a target's state grid is baked into read coordinates, so a regime reading a target
whose state grid is not known at build falls back to GridSearch.
"""

from __future__ import annotations

import dataclasses
from types import MappingProxyType, SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from lcm.solvers import (
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    KernelOutput,
    OutputRole,
    SolutionKernels,
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
    ValueRead,
)

from . import codegen
from .frontend import (
    ModelContext,
    RegimeContext,
    _regime_transition_functions,
    unsupported,
)

CORE = "main"


# --------------------------------------------------------------------------- deciding


def fallback_reason(build) -> str | None:
    """Why this regime runs GridSearch's own kernels in pylcm, or None."""
    user = build.user_regimes[build.regime_name]
    reason = unsupported(user)
    if reason:
        return reason
    if getattr(user, "shocks", None):
        return "declares shocks (shock timing is not exposed to solvers yet)"
    periodized = sorted(
        n
        for n, f in {**build.functions, **build.constraints}.items()
        if type(f).__name__ == "PeriodizedEconFunction"
    )
    if (
        periodized
        or build.period_to_state_nodes is not None
        or build.period_to_regime_v_interp is not None
    ):
        # pylcm resolves age/period-specialized declarations itself (one function per
        # signature, grids per period); the front end reads the user's wrappers instead
        return (
            "age/period-specialized functions or grids (pylcm's resolved form is "
            "not read yet)" + (f": {', '.join(periodized)}" if periodized else "")
        )
    if build.continuation_specs.get(build.regime_name) is not None:
        return "publishes a continuation payload"
    for period in build.regimes_to_active_periods[build.regime_name]:
        for target in _targets(build, period):
            info = build.regime_to_v_interpolation_info.get(target)
            if info is None:
                continue
            for name, grid in {
                **info.discrete_states,
                **info.continuous_states,
            }.items():
                values = _grid_values(grid)
                if values is None or not np.all(np.isfinite(values)):
                    return (
                        f"reads {target}.{name}, whose grid points come from the "
                        "parameters (not known when the model is built)"
                    )
            if build.user_regimes[target].solver is not None and type(
                build.user_regimes[target].solver
            ).__name__ not in ("GridSearch", "FactoredGridSearch"):
                return f"reads {target}, solved by {type(build.user_regimes[target].solver).__name__}"
    return None


def _targets(build, period: int) -> tuple[str, ...]:
    if period == build.solution_reachability.n_periods - 1:
        return ()
    return tuple(
        build.solution_reachability.targets(period=period, source=build.regime_name)
    )


def _grid_values(grid):
    try:
        return np.asarray(grid.to_jax())
    except Exception:
        return None


# --------------------------------------------------------------------------- the front end's view


def target_grid_values(build) -> dict:
    """Every target's state-grid values, materialized at build (outside any trace)."""
    return {
        t: {
            k: _grid_values(g)
            for k, g in {**info.discrete_states, **info.continuous_states}.items()
        }
        for t, info in build.regime_to_v_interpolation_info.items()
    }


def solver_model_context(build, flat, fixed, target_grids=None) -> ModelContext:
    """The front end's `ModelContext` for one regime, from pylcm's build context.

    `flat`: concrete flat parameters with the traced shapes (values do not enter the
    lowering, only shapes and which keys are runtime parameters). `fixed`: the regime's
    resolved fixed parameters, from `with_fixed_params`. `target_grids`: the targets'
    grid values from `target_grid_values`, computed at build (grids cannot be
    materialized inside pylcm's trace).
    """
    target_grids = (
        target_grids if target_grids is not None else target_grid_values(build)
    )
    name = build.regime_name
    sas = build.state_action_space
    state_names = tuple(sas.state_names)
    action_names = tuple(sas.action_names)
    grids = {
        **{k: np.asarray(v) for k, v in sas.states.items()},
        **{k: np.asarray(v) for k, v in sas.actions.items()},
    }
    terminal = build.koopmans_aggregator is None
    solution = SimpleNamespace(
        functions=build.functions,
        constraints=build.constraints,
        transitions=build.transitions,
        compute_regime_transition_probs=build.compute_regime_transition_probs,
        grids=build.grids,
        continuation_spec=None,
        current_iid_plans=build.current_iid_plans,
        _variables=SimpleNamespace(state_names=state_names, action_names=action_names),
        state_action_space=lambda regime_params=None: sas,
    )
    internal = SimpleNamespace(
        solution=solution,
        terminal=terminal,
        active_periods=build.regimes_to_active_periods[name],
        resolved_fixed_params=MappingProxyType(dict(fixed)),
    )
    regimes = {
        name: RegimeContext(
            name=name,
            user=build.user_regimes[name],
            internal=internal,
            params=dict(flat.get(name, {})),
            fixed=dict(fixed),
            state_names=state_names,
            action_names=action_names,
            grids=grids,
            active_periods=tuple(build.regimes_to_active_periods[name]),
            terminal=terminal,
        )
    }
    # targets: what the IR reads of them (state names, grids, active periods)
    for target, info in build.regime_to_v_interpolation_info.items():
        if target == name:
            continue
        objects = {**info.discrete_states, **info.continuous_states}
        t_solution = SimpleNamespace(
            grids=MappingProxyType(objects), continuation_spec=None, transitions={}
        )
        regimes[target] = RegimeContext(
            name=target,
            user=build.user_regimes[target],
            internal=SimpleNamespace(
                solution=t_solution,
                terminal=False,
                active_periods=build.regimes_to_active_periods[target],
                resolved_fixed_params=MappingProxyType({}),
            ),
            params=dict(flat.get(target, {})),
            fixed={},
            state_names=tuple(info.state_names),
            action_names=(),
            grids=dict(target_grids[target]),
            active_periods=tuple(build.regimes_to_active_periods[target]),
            terminal=False,
        )
    for target in build.regimes_to_active_periods:
        if target not in regimes:  # a stateless target (e.g. `dead`)
            regimes[target] = RegimeContext(
                name=target,
                user=build.user_regimes[target],
                internal=SimpleNamespace(
                    solution=SimpleNamespace(
                        grids={}, continuation_spec=None, transitions={}
                    ),
                    terminal=True,
                    active_periods=build.regimes_to_active_periods[target],
                    resolved_fixed_params=MappingProxyType({}),
                ),
                params={},
                fixed={},
                state_names=(),
                action_names=(),
                grids={},
                active_periods=tuple(build.regimes_to_active_periods[target]),
                terminal=True,
            )
    transitions = {}
    if not terminal and build.compute_regime_transition_probs is not None:
        from . import params as P

        edges = dict(flat.get("edges", {}).get(name, {}))
        with P.runtime(flat):
            transitions[name] = _regime_transition_functions(
                internal, edges, grids, name
            )
    ctx = ModelContext(
        regimes=regimes,
        n_periods=build.solution_reachability.n_periods,
        transitions=transitions,
        ages=jnp.asarray(np.asarray(build.ages.values)),
        model=SimpleNamespace(_time=build.ages, _shock_timing={}),
        flat=flat,
    )
    ctx.targets = lambda regime, period: _targets(build, period)  # pylcm's reachability
    return ctx


# --------------------------------------------------------------------------- the lazy program


class _LazyGroupProgram:
    """One period group's program: lowered, planned and admitted at its first trace.

    pylcm requires the periods it groups under one key to reach one callable object,
    so every period of the group shares this instance.
    """

    def __init__(self, *, solver, build, periods, targets):
        self.solver, self.build = solver, build
        self.periods, self.targets = tuple(periods), tuple(targets)
        self.fixed: dict = {}
        self.target_grids = target_grid_values(build)  # at build, outside any trace
        self.group = None  # solver.CompiledGroup, after the first trace
        self.__name__ = (
            f"factored_{build.regime_name}_{self.periods[0]}_{self.periods[-1]}"
        )

    def _compile(self, flat_params):
        from .solver import _log, compile_group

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
        ctx = solver_model_context(self.build, flat, self.fixed, self.target_grids)
        log = _log if self.solver.verbose else None
        if log:
            log(
                f"FactoredGridSearch: {self.build.regime_name} periods "
                f"{self.periods[0]}..{self.periods[-1]}"
            )
        self.group = compile_group(
            ctx,
            self.build.regime_name,
            self.periods,
            self.targets,
            self.solver,
            log=log,
        )
        self.emitted = codegen.emit(self.group.plan)
        if log:
            log(
                f"  admitted {self.group.plan.schedule.describe()}, "
                f"{self.group.plan.admission}"
            )

    def __call__(self, **kwargs):
        if self.group is None:
            # pylcm calls this while tracing its program, where every JAX operation
            # (even jnp.zeros) is staged. Lowering and admission need concrete values
            # and compile programs of their own, so they run on a thread of their own:
            # JAX's trace state is per thread. Only shapes cross over.
            shapes = jax.tree.map(
                lambda x: (
                    jax.ShapeDtypeStruct(np.shape(x), x.dtype)
                    if hasattr(x, "dtype")
                    else x
                ),
                kwargs["flat_params"],
            )
            _run_outside_trace(self._compile, shapes)
        return self.emitted(**kwargs)


def _run_outside_trace(fn, *args):
    """Run `fn(*args)` on a fresh thread (no JAX trace active there), re-raising."""
    import contextvars
    import threading

    result: dict = {}
    ctx = contextvars.copy_context()

    def target():
        try:
            result["value"] = ctx.run(fn, *args)
        except BaseException as e:
            result["error"] = e

    thread = threading.Thread(target=target, name="factored-grid-search-lowering")
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


@dataclasses.dataclass(frozen=True)
class _Arguments:
    """The program's inputs, as pylcm hands them to every core (CoreProgram layout)."""

    regime_name: str
    targets: tuple[str, ...]

    def __call__(self, context: CoreBuildContext):
        sas = context.state_action_space
        return MappingProxyType(
            {
                **dict(sas.states),
                **dict(sas.actions),
                "next_regime_to_V_arr": MappingProxyType(
                    {t: context.next_regime_to_V_arr[t] for t in self.targets}
                ),
                "flat_params": context.flat_params,
                "period": jnp.int32(context.period),
                "age": jnp.asarray(context.ages.values[context.period]),
            }
        )


@dataclasses.dataclass(frozen=True)
class _Kernel:
    """A period kernel dispatching the group's factored program."""

    programs: MappingProxyType
    lazy: _LazyGroupProgram

    def core_programs(self):
        return self.programs

    def with_fixed_params(self, *, fixed_flat_params):
        # the group's periods share one program object, so they share one binding
        # pylcm hands the regime's fixed params and its edges' fixed params apart; the
        # front end reads them together, as the engine's resolved_fixed_params
        name = self.lazy.build.regime_name
        self.lazy.fixed = {
            **dict(fixed_flat_params.get(name, {})),
            **dict(fixed_flat_params.get("edges", {}).get(name, {})),
        }
        return self

    def __call__(
        self,
        *,
        compiled_cores,
        state_action_space,
        next_regime_to_V_arr,
        next_regime_to_continuation,
        flat_params,
        period,
        ages,
        **_unused,
    ):
        context = CoreBuildContext(
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=flat_params,
            period=period,
            ages=ages,
        )
        arguments = self.programs[CORE].argument_builder(context)
        return KernelOutput(value=compiled_cores[CORE](**arguments))


def _value_reads(regime: str, period: int, targets) -> tuple:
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


def build_factored_kernels(solver, build) -> SolutionKernels | None:
    """The factored kernels for this regime, or None to use GridSearch's."""
    regime = build.regime_name
    reason = fallback_reason(build)
    if reason is not None:
        if solver.verbose:
            print(
                f"FactoredGridSearch: {regime} uses GridSearch's kernels: {reason}",
                flush=True,
            )
        return None
    groups: dict = {}
    for period in build.regimes_to_active_periods[regime]:
        targets = _targets(build, period)
        groups.setdefault((targets, _period_signature(build, period)), []).append(
            period
        )
    kernels, keys = {}, {}
    for (targets, _sig), periods in groups.items():
        lazy = _LazyGroupProgram(
            solver=solver, build=build, periods=periods, targets=targets
        )
        for period in periods:
            program = CoreProgram(
                name=CORE,
                function=lazy,
                argument_builder=_Arguments(regime_name=regime, targets=targets),
                requirements=CoreExecutionRequirements(
                    value_reads=_value_reads(regime, period, targets)
                ),
                output_roles=OutputRole.VALUE,
                disposition=CoreExecutionDisposition.DENSE,
                disposition_reason="factored_plan_owns_its_loops",
            )
            kernels[period] = _Kernel(
                programs=MappingProxyType({CORE: program}), lazy=lazy
            )
            keys[period] = ("factored_grid_search", regime, tuple(periods))
    return SolutionKernels(
        period_kernels=MappingProxyType(kernels),
        period_group_keys=MappingProxyType(keys),
    )


def _period_signature(build, period: int):
    """What must agree for two periods to share a program: specializations and grids."""
    from .frontend import specialized_functions, specialized_grids

    user = build.user_regimes[build.regime_name]
    sig = []
    coordinate = lambda w: (
        period
        if type(w).__name__.startswith("Period")
        else build.ages.exact_values[period]
    )
    for name, w in specialized_functions(user).items():
        sig.append(
            (
                name,
                w.signature(coordinate(w))
                if w.signature is not None
                else ("period", period),
            )
        )
    for name, w in specialized_grids(user).items():
        sig.append((name, tuple(np.asarray(w.build(coordinate(w)).to_jax()).tolist())))
    plan = build.current_iid_plans.get(period)
    if plan is not None:
        sig.append(("shocks", period))
    return tuple(sig)
