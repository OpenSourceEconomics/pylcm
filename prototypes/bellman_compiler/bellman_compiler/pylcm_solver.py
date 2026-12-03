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

from lcm.solver_api import (
    ActionOutput,
    ArtifactAuthority,
    ArtifactChannel,
    ArtifactDescriptor,
    ArtifactKey,
    LeafAuthority,
    LeafDescriptor,
    PersistencePolicy,
    ReplayMode,
    ReplayRouteIdentity,
    ReplayRouteRequirements,
)
from lcm.solvers import (
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    KernelOutput,
    OutputRole,
    ProgramScope,
    SolutionKernels,
    StateAxesLeading,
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
REPLAY = "replay"

# Simulation decides with the solve's own plan (`FactoredReplayRoute`). pylcm wants a
# replay route to read at least one artifact the solve retains: a 0-d marker, whose
# authority another process can check, so a saved solution replays too.
DECISION_KEY = ArtifactKey(
    type_id="bellman_compiler.factored_decision", schema_version=1
)
ROUTE_IDENTITY = ReplayRouteIdentity(
    route_id="bellman_compiler.factored_decision", route_version=1
)


# --------------------------------------------------------------------------- deciding


def fallback_reason(build) -> str | None:
    """Why this regime runs GridSearch's own kernels in pylcm, or None."""
    user = build.user_regimes[build.regime_name]
    reason = unsupported(user)
    if reason:
        return reason
    if any(build.current_iid_plans.values()) and _post_decision_lotteries(build):
        # the IR lowers current-period shocks and post-decision shocks, not both in one
        # regime (pylcm's shock timing is not in the build context, so a lottery that is
        # not a target state's law counts as a post-decision shock)
        return "current-period and post-decision shocks together (not lowered yet)"
    if len(_members(build)) > 1:
        return f"several members {_members(build)} (one value per member)"
    if build.continuation_specs.get(build.regime_name) is not None:
        return "publishes a continuation payload"
    for period in build.regimes_to_active_periods[build.regime_name]:
        infos = _target_infos(build, period + 1)
        for target in _targets(build, period):
            info = infos.get(target)
            if info is None:
                continue
            for name, grid in {
                **info.discrete_states,
                **info.continuous_states,
            }.items():
                values = _grid_values(grid)
                if _runtime_points_grid(grid):
                    continue  # read with its points from the parameters, at run time
                if values is None or not np.all(np.isfinite(values)):
                    return (
                        f"reads {target}.{name}, whose grid cannot be materialized "
                        "when the model is built"
                    )
            if build.user_regimes[target].solver is not None and type(
                build.user_regimes[target].solver
            ).__name__ not in ("GridSearch", "FactoredGridSearch"):
                return f"reads {target}, solved by {type(build.user_regimes[target].solver).__name__}"
    return None


def _targets(build, period: int) -> tuple[str, ...]:
    # one solve step per period in the models the IR lowers
    reach = build.solution_reachability
    if period == reach.n_steps - 1:
        return ()
    return tuple(reach.targets(step=period, source=build.regime_name))


def _target_infos(build, period: int):
    """The targets' value-interpolation info (state names, grid objects) in `period`.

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


def _post_decision_lotteries(build) -> list[str]:
    """Weight functions of lotteries that are not a target state's law of motion."""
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


def _resolved(functions, period: int):
    """pylcm's periodized functions resolved to the function of `period`."""
    return MappingProxyType(
        {
            n: f.resolve(period) if type(f).__name__ == "PeriodizedEconFunction" else f
            for n, f in functions.items()
        }
    )


def _grid_values(grid):
    """A grid's points; NaN placeholders (of the right size) when the points come from
    the parameters, None when the grid cannot be materialized at all."""
    try:
        return np.asarray(grid.to_jax())
    except Exception:
        if _runtime_points_grid(grid):
            return np.full(grid.n_points, np.nan)
        return None


def _runtime_points_grid(grid) -> bool:
    """An `IrregSpacedGrid(n_points=...)` whose points are supplied at run time."""
    return type(grid).__name__ == "IrregSpacedGrid" and grid.points is None


# --------------------------------------------------------------------------- the front end's view


def target_grid_values(build, period: int | None = None) -> dict:
    """Every target's state-grid values for reads in `period` (the targets' grids in
    `period + 1`), materialized at build, outside any trace."""
    infos = (
        build.regime_to_v_interpolation_info
        if period is None
        else _target_infos(build, period + 1)
    )
    return {
        t: {
            k: _grid_values(g)
            for k, g in {**info.discrete_states, **info.continuous_states}.items()
        }
        for t, info in infos.items()
    }


def solver_model_context(
    build, flat, fixed, target_grids=None, period: int | None = None
) -> ModelContext:
    """The front end's `ModelContext` for one regime, from pylcm's build context.

    `flat`: concrete flat parameters with the traced shapes (values do not enter the
    lowering, only shapes and which keys are runtime parameters). `fixed`: the regime's
    resolved fixed parameters, from `with_fixed_params`. `target_grids`: the targets'
    grid values from `target_grid_values`, computed at build (grids cannot be
    materialized inside pylcm's trace). `period`: the period group's first period;
    pylcm's age/period-specialized functions and grids are resolved to it.
    """
    target_grids = (
        target_grids if target_grids is not None else target_grid_values(build, period)
    )
    functions, constraints = build.functions, build.constraints
    if period is not None:
        functions, constraints = (
            _resolved(functions, period),
            _resolved(constraints, period),
        )
    name = build.regime_name
    sas = build.state_action_space
    state_names = tuple(sas.state_names)
    action_names = tuple(sas.action_names)
    states = dict(sas.states)
    if period is not None and build.period_to_state_nodes is not None:
        states.update(build.period_to_state_nodes.get(period, {}))
    grids = {
        **{k: np.asarray(v) for k, v in states.items()},
        **{k: np.asarray(v) for k, v in sas.actions.items()},
    }
    terminal = build.koopmans_aggregator is None
    solution = SimpleNamespace(
        functions=functions,
        constraints=constraints,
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
    infos = (
        build.regime_to_v_interpolation_info
        if period is None
        else _target_infos(build, period + 1)
    )
    for target, info in infos.items():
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
        n_periods=build.solution_reachability.n_steps,
        transitions=transitions,
        ages=jnp.asarray(np.asarray(build.ages.values)),
        model=SimpleNamespace(
            _time=build.ages,
            _shock_timing={},
            # the regime's effective aggregator (the processed one wraps the user's)
            koopmans_aggregator=getattr(build.koopmans_aggregator, "__wrapped__", None),
            certainty_equivalent=build.certainty_equivalent,
        ),
        flat=flat,
    )
    ctx.targets = lambda regime, period: _targets(build, period)  # pylcm's reachability
    if period is not None:
        # A regime can be its own target: as the source it is read at `period`, as a
        # target at `period + 1`, on that period's grid (age-specialized grids differ).
        # The view's RegimeContext holds one set of grids, so answer per (regime,
        # period): targets at `period + 1` from pylcm's info, the source at `period`.
        objects_next = {
            t: {**info.discrete_states, **info.continuous_states}
            for t, info in infos.items()
        }
        source_grids = dict(grids)

        def grids_at(regime: str, at: int) -> dict:
            if at == period + 1 and regime in target_grids:
                return dict(target_grids[regime])
            if regime == name:
                return dict(source_grids)
            return dict(regimes[regime].grids)

        def grid_object_at(regime: str, state: str, at: int):
            if at == period + 1 and state in objects_next.get(regime, {}):
                return objects_next[regime][state]
            return regimes[regime].internal.solution.grids[state]

        ctx.grids_at = grids_at
        ctx.grid_object_at = grid_object_at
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
        # the targets' grids as this group reads them, at build (outside any trace)
        self.target_grids = target_grid_values(build, self.periods[0])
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
        ctx = solver_model_context(
            self.build, flat, self.fixed, self.target_grids, period=self.periods[0]
        )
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
        # V' as the program reads it: the target's states, one axis each
        self.v_rank = {
            t: len(spec.shape) for t, spec in codegen.v_specs(ctx, self.targets).items()
        }
        if log:
            log(
                f"  admitted {self.group.plan.schedule.describe()}, "
                f"{self.group.plan.admission}"
            )

    def decisions(self):
        """The group's decision program (built once, after the group is admitted)."""
        if getattr(self, "_decisions", None) is None:
            self._decisions = codegen.decision_program(
                self.group.plan, memory_budget=self.solver.memory_budget // 4
            )
        return self._decisions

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
        V_next = {
            t: codegen.without_members_axis(v, self.v_rank[t], t)
            for t, v in kwargs["next_regime_to_V_arr"].items()
        }
        value = self.emitted(**{**kwargs, "next_regime_to_V_arr": V_next})
        # a regime's value carries a trailing axis of its members (one, here)
        return value[..., None]


def _members(build) -> tuple:
    """The regime's members: the trailing axis of every value it publishes."""
    return tuple(build.members)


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
        if REPLAY in compiled_cores:
            # simulation will replay this period: the value and the decision marker
            arguments = self.programs[REPLAY].argument_builder(context)
            value, marker = compiled_cores[REPLAY](**arguments)
            return KernelOutput(value=value, replay={DECISION_KEY: marker})
        arguments = self.programs[CORE].argument_builder(context)
        return KernelOutput(value=compiled_cores[CORE](**arguments))


class _WithMarker:
    """The group's program, also returning the decision marker (the replay program)."""

    def __init__(self, lazy):
        self.lazy = lazy
        self.__name__ = f"{lazy.__name__}_replay"

    def __call__(self, **kwargs):
        value = self.lazy(**kwargs)
        return value, jnp.zeros((), dtype=value.dtype)


def _marker_authority(marker) -> ArtifactAuthority:
    """The 0-d decision marker: its exact layout, checkable without the solve."""
    dtype = str(marker.dtype)
    return ArtifactAuthority(
        descriptor=ArtifactDescriptor(
            key=DECISION_KEY,
            channel=ArtifactChannel.REPLAY,
            persistence=PersistencePolicy.MODEL_VERIFIABLE,
            payload_type_id="jax.Array",
            leaf_descriptors=(
                LeafDescriptor(path=(), shape=(), dtype=dtype, axis_names=()),
            ),
            required_for=frozenset({ROUTE_IDENTITY}),
            required=True,
        ),
        payload_runtime_type=jax.Array,
        template=marker,
        leaves={
            (): LeafAuthority(
                path=(), runtime_type=jax.Array, shape=(), dtype=dtype, axis_names=()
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

    plugin: object  # the solver's SolverIdentity
    lazies: dict  # period -> _LazyGroupProgram of the period's group

    reads_replay_inputs = True

    @property
    def identity(self):
        return ROUTE_IDENTITY

    @property
    def plugin_identity(self):
        return self.plugin

    @property
    def replay_mode(self):
        return ReplayMode.EXACT_REPLAY

    @property
    def payload_type(self):
        return jax.Array

    @property
    def policy_applicable(self) -> bool:
        return True

    @property
    def policy_required(self) -> bool:
        return True

    @property
    def consumer_route(self) -> str:
        return ROUTE_IDENTITY.route_id

    def requirements(self, *, context):
        del context
        return ReplayRouteRequirements(required_artifacts=frozenset({DECISION_KEY}))

    def validate(self, *, snapshot, context):
        marker = snapshot.artifacts[DECISION_KEY]
        if np.shape(marker) != ():
            msg = f"decision marker of {context.regime_name} is not a scalar"
            raise ValueError(msg)

    def build_reader(self, *, snapshot, context):
        del snapshot
        return _DecisionReader(
            lazy=self.lazies[context.step],
            nodes=MappingProxyType(
                {**dict(context.state_nodes), **dict(context.action_nodes)}
            ),
        )


@dataclasses.dataclass(frozen=True, eq=False)
class _DecisionReader:
    """One period's decisions: the group's plan at the agents' states."""

    lazy: object
    nodes: MappingProxyType

    def __call__(self, *, states, fallback_actions, inputs=None):
        if inputs is None:
            msg = "the factored replay reader needs pylcm's ReplayInputs"
            raise TypeError(msg)
        if not fallback_actions:
            return ActionOutput(actions={})  # no action to choose
        lazy = self.lazy
        if lazy.group is None:
            # a solution loaded without solving here: lower and admit the group as
            # the solve did, from the parameters' shapes
            shapes = jax.tree.map(
                lambda x: (
                    jax.ShapeDtypeStruct(np.shape(x), jnp.asarray(x).dtype)
                    if hasattr(x, "dtype") or np.isscalar(x)
                    else x
                ),
                dict(inputs.flat_params),
            )
            _run_outside_trace(lazy._compile, shapes)
        program = lazy.decisions()
        V_next = {
            t: codegen.without_members_axis(v, lazy.v_rank[t], t)
            for t, v in inputs.next_regime_to_V_arr.items()
            if t in lazy.v_rank
        }
        n = int(np.shape(next(iter(fallback_actions.values())))[0])
        actions, _ = program(
            states=states,
            nodes=self.nodes,
            next_regime_to_V_arr=V_next,
            flat_params=inputs.flat_params,
            period=inputs.period,
            n_agents=n,
            taste_shock_noise=inputs.taste_shock_noise,
        )
        return ActionOutput(actions=actions)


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
    # simulation decides with this regime's plan (taste shocks: pylcm hands the reader
    # its noise); current shocks are realised by pylcm and not handed over yet, so a
    # regime with them keeps GridSearch's replay
    route = (
        None
        if any(build.current_iid_plans.values())
        else FactoredReplayRoute(plugin=solver.identity, lazies={})
    )
    marker = jnp.zeros((), dtype=jnp.zeros(()).dtype)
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
        with_marker = _WithMarker(lazy)  # one callable for the group, as `lazy`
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
            programs = {CORE: program}
            if route is not None:
                # the values-only program, replaced by the replay one when the solve
                # is to be simulated
                program = dataclasses.replace(program, scope=ProgramScope.VALUES_ONLY)
                programs[CORE] = program
                programs[REPLAY] = dataclasses.replace(
                    program,
                    name=REPLAY,
                    function=with_marker,
                    output_roles=(
                        OutputRole.VALUE,
                        StateAxesLeading(state_names=(), dtype=marker.dtype, shape=()),
                    ),
                    scope=ProgramScope.REPLAY,
                    retained_artifact_keys=(DECISION_KEY,),
                    retained_artifact_payload_types={DECISION_KEY: jax.Array},
                    replaces_program=CORE,
                )
                route.lazies[period] = lazy
            kernels[period] = _Kernel(programs=MappingProxyType(programs), lazy=lazy)
            keys[period] = ("factored_grid_search", regime, tuple(periods))
    if route is None:
        return SolutionKernels(
            period_kernels=MappingProxyType(kernels),
            period_group_keys=MappingProxyType(keys),
        )
    return SolutionKernels(
        period_kernels=MappingProxyType(kernels),
        period_group_keys=MappingProxyType(keys),
        replay_route=route,
        artifact_authorities=MappingProxyType(
            {DECISION_KEY: _marker_authority(marker)}
        ),
    )


def _period_signature(build, period: int):
    """What must agree for two periods to share a program, in pylcm's resolved form.

    The signature of every age/period-specialized function, the regime's state nodes,
    the targets' grids as this period reads them (period + 1), and the current shocks'
    node banks (resolved per exact age).
    """
    sig = []
    for name, f in {**build.functions, **build.constraints}.items():
        if type(f).__name__ == "PeriodizedEconFunction":
            sig.append((name, f.signature(period)))
    if build.period_to_state_nodes is not None:
        for name, nodes in sorted(build.period_to_state_nodes.get(period, {}).items()):
            sig.append((name, np.asarray(nodes).tobytes()))
    if build.period_to_regime_v_interp is not None:
        for target, info in sorted(_target_infos(build, period + 1).items()):
            for name, grid in sorted(
                {**info.discrete_states, **info.continuous_states}.items()
            ):
                values = _grid_values(grid)
                sig.append((target, name, None if values is None else values.tobytes()))
    plan = build.current_iid_plans.get(period)
    if plan is not None:
        sig.append(
            (
                "shocks",
                tuple(
                    np.asarray(leaf).tobytes()
                    for leaf in jax.tree.leaves(plan.node_operands)
                ),
            )
        )
    return tuple(sig)
