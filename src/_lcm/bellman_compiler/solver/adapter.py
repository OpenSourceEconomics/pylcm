"""FactoredGridSearch as a pylcm solver: `Regime(..., solver=FactoredGridSearch())`.

pylcm builds one regime's period kernels from a `SolverBuildContext` when the `Model` is
constructed, before any parameter exists, and lowers and compiles the kernels' programs
inside `model.solve()`. This module fits the factored solver into that contract:

- At `Model(...)`: check that the IR lowers each regime, and raise
  `UnsupportedModelError` if not (no regime silently runs on another solver). Every
  period group gets one shared `program.LazyGroupProgram`, and each period a
  `CoreProgram` over it that declares the targets' values it reads, and a replay
  program simulation decides with (`replay`).
- At the first trace of a group's program (pylcm lowering it inside `model.solve()`):
  build the front end's `ModelContext` from the build context, the traced parameters'
  shapes and the fixed parameters (`model_context`), lower and plan the group, compile
  its candidate schedules and admit one by XLA's memory analysis
  (`admission.compile_group`), then trace the admitted program into pylcm's
  (`program`).

Grid values: grids whose points come from parameters are placeholders (NaN) at build.
The regime's own states and actions reach the program as arguments, so they are fine;
a target's state grid is baked into read coordinates, so a regime reading a target
whose state grid is not known at build is not supported.
"""

import dataclasses
import logging
from collections.abc import Callable, Hashable, Mapping
from types import MappingProxyType
from typing import Self, cast

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.bellman_compiler.ir.graph import Period
from _lcm.bellman_compiler.ir.params import FlatParamsLevel, FlatParamsView
from _lcm.bellman_compiler.solver.admission import (
    PLAN_RECORD_SIZE,
)
from _lcm.bellman_compiler.solver.model_context import (
    grid_values,
    target_infos,
    targets_of_period,
    unsupported_reason,
)
from _lcm.bellman_compiler.solver.program import (
    CORE,
    REPLAY,
    LazyGroupProgram,
)
from _lcm.bellman_compiler.solver.replay import (
    DECISION_KEY,
    RECORD_DTYPE,
    FactoredReplayRoute,
    record_authority,
    value_reads,
)
from _lcm.continuation import ContinuationPayload
from _lcm.engine import StateActionSpace
from _lcm.execution.core_program import (
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    ProgramScope,
)
from _lcm.execution.output_layout import OutputRole, StateAxesLeading
from _lcm.regime_building.age_normalization import PeriodizedEconFunction
from _lcm.solution.contract import (
    SolutionKernels,
    SolverBuildContext,
)
from _lcm.time import TimeAxis
from _lcm.typing import (
    FlatParams,
    ParamsLeaf,
    PytreeValue,
    QualifiedName,
    ReferenceName,
    ShapeDtypePytree,
)
from lcm.exceptions import UnsupportedModelError
from lcm.solver_api import (
    KernelOutput,
    SolverIdentity,
)
from lcm.typing import (
    FloatND,
    IntND,
    RegimeName,
    ValueND,
)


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
    lazy: LazyGroupProgram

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
                    value_reads=value_reads(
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

    def __init__(self, lazy: LazyGroupProgram) -> None:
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
        return value, jnp.asarray(self.lazy.record, dtype=RECORD_DTYPE)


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
    record = jnp.zeros((PLAN_RECORD_SIZE,), dtype=RECORD_DTYPE)
    groups: dict[tuple[tuple[RegimeName, ...], Hashable], list[int]] = {}
    for period in build.regimes_to_active_periods[regime]:
        targets = targets_of_period(build=build, period=period)
        key = (targets, _period_signature(build=build, period=period))
        groups.setdefault(key, []).append(period)
    kernels: dict[int, _Kernel] = {}
    keys: dict[int, Hashable] = {}
    for (targets, _signature), periods in groups.items():
        lazy = LazyGroupProgram(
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
                    value_reads=value_reads(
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
        artifact_authorities=MappingProxyType({DECISION_KEY: record_authority(record)}),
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
        infos = target_infos(build=build, period=period + 1)
        for target, info in sorted(infos.items()):
            for name, grid in sorted(
                {**info.discrete_states, **info.continuous_states}.items()
            ):
                values = grid_values(grid)
                sig.append((target, name, None if values is None else values.tobytes()))
    plan = build.current_iid_plans.get(period)
    if plan is not None:
        leaves = jax.tree.leaves(plan.node_operands)
        sig.append(("shocks", tuple(np.asarray(leaf).tobytes() for leaf in leaves)))
    return tuple(sig)
