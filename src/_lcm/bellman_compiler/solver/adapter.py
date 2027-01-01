"""FactoredGridSearch as a pylcm solver: `Regime(..., solver=FactoredGridSearch())`.

pylcm builds one regime's period kernels from a `SolverBuildContext` when the `Model` is
constructed, before any parameter exists, and lowers and compiles the kernels' programs
inside `model.solve()`. This module fits the factored solver into that contract:

- At `Model(...)`: check that the IR lowers each regime, and raise
  `UnsupportedModelError` if not (no regime silently runs on another solver). Every
  period group gets one shared `program.LazyGroupProgram`, and each period a
  `CoreProgram` over it that declares the targets' values it reads. A group of a
  regime with a composition action is split further, once pylcm hands the kernel
  every regime's context, where its destinations' problems differ between periods
  (`LazyGroupProgram.for_period`). Simulation recomputes each agent's choice from the
  stored values (grid recomputation).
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
from collections.abc import Callable, Hashable
from typing import Self

import jax
import jax.numpy as jnp

from _lcm.bellman_compiler.solver.model_context import (
    period_signature,
    targets_of_period,
    unsupported_reason,
)
from _lcm.bellman_compiler.solver.program import (
    CORE,
    LazyGroupProgram,
)
from _lcm.continuation import ContinuationPayload
from _lcm.engine import StateActionSpace
from _lcm.execution.core_program import (
    CoreArguments,
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    ProgramScope,
    SolveBuildContext,
    ValueRead,
    solve_context,
)
from _lcm.execution.output_layout import OutputRole, StateAxesLeading
from _lcm.execution.value_transfer import (
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
)
from _lcm.solution.contract import (
    SolutionKernels,
    SolverBuildContext,
)
from _lcm.time import TimeAxis, period_of_step
from _lcm.typing import (
    FlatParams,
    PytreeValue,
    StateName,
)
from lcm.composition_actions import PCOnWeight
from lcm.exceptions import (
    ExecutionPlanningError,
    ShockDeclarationError,
    UnsupportedModelError,
)
from lcm.solver_api import (
    DeclaredReplay,
    KernelOutput,
)
from lcm.typing import (
    FloatND,
    RegimeName,
)


@dataclasses.dataclass(frozen=True)
class _Arguments:
    """The program's inputs, as pylcm hands them to every core (CoreProgram layout)."""

    targets: tuple[RegimeName, ...]

    def __call__(self, context: CoreBuildContext) -> CoreArguments:
        # pylcm hands every core a solve context: its state space and ages are set
        context = solve_context(context)
        sas = context.state_action_space
        ages = context.ages
        arguments: CoreArguments = frozendict(
            {
                **dict(sas.states),
                **dict(sas.actions),
                "next_regime_to_V_arr": frozendict(
                    {t: context.next_regime_to_V_arr[t] for t in self.targets}
                ),
                "flat_params": context.flat_params,
                "period": jnp.int32(context.period),
                "age": jnp.asarray(ages.values[context.period]),
            }
        )
        return arguments


@dataclasses.dataclass(frozen=True)
class _Kernel:
    """A period kernel dispatching the group's factored program."""

    programs: frozendict[str, CoreProgram]
    lazy: LazyGroupProgram

    period_group_key: Hashable
    """The key pylcm groups this period's program under: one per program object."""

    def core_programs(self) -> frozendict[str, CoreProgram]:
        """Return the kernel's program: the values."""
        return self.programs

    def with_fixed_params(self, *, fixed_flat_params: FlatParams) -> Self:
        """Bind the model's fixed params into the group's program.

        The group's periods share one program object, and binding it returns one
        program object per bound parameters object, so they share the binding. The
        program reads the regime's own fixed params and, for a composition action,
        those of every regime whose problem it solves.
        """
        lazy = self.lazy.with_fixed_params(fixed_flat_params=fixed_flat_params)
        return dataclasses.replace(
            self,
            programs=frozendict(
                {
                    name: dataclasses.replace(program, function=lazy)
                    for name, program in self.programs.items()
                }
            ),
            lazy=lazy,
        )

    def for_component(self, *, state_name: StateName) -> Self:
        """Return the kernel that solves one code of `state_name` at a time.

        A composition action's kernel is returned as it is: its destinations'
        problems are planned for every code.

        Raises:
            ExecutionPlanningError: The regime's composition action moves its Pareto
                weight over the codes of `state_name`.

        """
        if self.lazy.composes:
            regime = self.lazy.build.regime_name
            action = self.lazy.build.user_regimes[regime].composition_action
            if (
                action is not None
                and isinstance(action.rule, PCOnWeight)
                and action.rule.state == state_name
            ):
                msg = (
                    f"Regime {regime!r} moves its Pareto weight {state_name!r} "
                    "(`PCOnWeight`), which needs the couple's values at every code, "
                    "but InvariantBlockSchedule.BLOCK_MAJOR solves one code at a time. "
                    "Keep the default InvariantBlockSchedule.PERIOD_MAJOR, or remove "
                    "the state from ExecutionConfig.invariant_block_widths."
                )
                raise ExecutionPlanningError(msg)
            return self
        lazy = self.lazy.for_component(state_name=state_name)
        return dataclasses.replace(
            self,
            programs=frozendict(
                {
                    name: dataclasses.replace(program, function=lazy)
                    for name, program in self.programs.items()
                }
            ),
            lazy=lazy,
        )

    def with_composition_contexts(
        self, *, contexts: frozendict[RegimeName, SolverBuildContext], period: int
    ) -> Self:
        """Solve the regime's composition action here, from every regime's context.

        pylcm calls this, instead of installing its own composition queries, for a
        regime that declares a composition action. The kernel then reads the
        next-period values of its destinations' targets as well.
        """
        lazy = self.lazy.for_period(contexts=contexts, period=period)
        reads = lazy.read_targets(contexts)
        regime = lazy.build.regime_name
        programs = {
            name: dataclasses.replace(
                program,
                function=lazy,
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
        return dataclasses.replace(
            self,
            programs=frozendict(programs),
            lazy=lazy,
            period_group_key=_group_key(regime=regime, periods=lazy.periods),
        )

    def __call__(
        self,
        *,
        compiled_cores: frozendict[str, Callable[..., PytreeValue]],
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,  # noqa: ARG002
        # the kernel signature: `Model` refuses a regime with gated edges, so pylcm
        # passes none here
        edge_regime_to_V_arr: frozendict[RegimeName, FloatND] | None = None,  # noqa: ARG002
    ) -> KernelOutput:
        context = SolveBuildContext(
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=flat_params,
            period=period,
            ages=ages,
        )
        arguments = self.programs[CORE].argument_builder(context)
        match compiled_cores[CORE](**arguments):
            case (jax.Array() as value, jax.Array() as invalid):
                pass
            case _:
                msg = "The factored core must return its value and the law's flag."
                raise TypeError(msg)
        # the program returns the law's flag with the value, so reading it waits for
        # the period's work once, as `GridSearch`'s flag does
        if bool(invalid):
            msg = (
                "Current-IID law is invalid or unresolved in "
                f"{self.lazy.build.regime_name!r}, period "
                f"{period_of_step(ages=ages, step=period)}."
            )
            raise ShockDeclarationError(msg)
        return KernelOutput(value=value)


def build_factored_kernels(
    *,
    build: SolverBuildContext,
    verbose: bool,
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
    groups: dict[tuple[tuple[RegimeName, ...], Hashable], list[int]] = {}
    for period in build.regimes_to_active_periods[regime]:
        targets = targets_of_period(build=build, period=period)
        key = (targets, period_signature(build=build, period=period))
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
        for period in periods:
            program = CoreProgram(
                name=CORE,
                function=lazy,
                argument_builder=_Arguments(targets=targets),
                requirements=CoreExecutionRequirements(
                    value_reads=value_reads(
                        regime=regime, period=period, targets=targets
                    )
                ),
                # the value, then whether the current shocks' law is invalid
                output_roles=(
                    OutputRole.VALUE,
                    StateAxesLeading(state_names=(), dtype=jnp.bool_, shape=()),
                ),
                disposition=CoreExecutionDisposition.DENSE,
                disposition_reason="factored_plan_owns_its_loops",
                scope=ProgramScope.VALUES_ONLY,
            )
            kernels[period] = _Kernel(
                programs=frozendict({CORE: program}),
                lazy=lazy,
                period_group_key=_group_key(regime=regime, periods=tuple(periods)),
            )
            keys[period] = kernels[period].period_group_key
    return SolutionKernels(
        period_kernels=frozendict(kernels),
        period_group_keys=frozendict(keys),
        # simulation recomputes each agent's argmax over the action grids from the
        # stored values, as for GridSearch: memory per agent stays at its actions
        # times its next-period outcomes. The solve's factored order rounds
        # differently, so a near-tie can resolve otherwise than the solve would.
        replay_route=DeclaredReplay.GRID_RECOMPUTATION,
    )


def _group_key(*, regime: RegimeName, periods: tuple[int, ...]) -> Hashable:
    """Return the key pylcm groups the periods of one program object under."""
    return ("factored_grid_search", regime, periods)


def value_reads(
    *, regime: RegimeName, period: int, targets: tuple[RegimeName, ...]
) -> tuple[ValueRead, ...]:
    """Return the next-period values of `targets` a period's program reads."""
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
