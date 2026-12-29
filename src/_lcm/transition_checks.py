"""Pre-flight numerical checks on user-supplied transition functions.

Called from `Model.solve()` and `Model.simulate()` before backward induction
runs. Two families:

- **Regime transition probability check** keyed on
  `validate_regime_transition_probs_all_periods`. Iterates active non-terminal
  regimes across periods, evaluates the regime transition function on the
  Cartesian product of its accepted grid variables, and verifies finiteness,
  [0, 1] range, sum-to-1, and no probability mass to inactive regimes.
  The construction-time graph supplies the allowed target set; state-law
  coverage of retained targets is validated at model build.
- **State transition probability check** keyed on
  `validate_state_transitions_all_periods`. Sweeps every `StochasticTransition`
  state transition (incl. per-target dict entries), evaluates the user
  function on the Cartesian product of the grid variables it reads, directly
  or through the phase's regime functions, and verifies outcome-axis size,
  [0, 1] range, and sum-to-1. Each law is evaluated in every phase that uses
  it — a phase-invariant law in both — with that phase's targets, functions
  and grids, at each period's own nodes of an age-specialized state. A
  simulate-phase evaluation reads each carried state on its simulate grid.

Both checks read the explicit runtime policy carried by the logger. Enabled
checks raise on the first failure, independently of console output.

These are runtime checks: they need a fully-built `Regime` plus user
`flat_params` and evaluate the transition functions numerically. The
construction-time regime-spec validators (`Regime.__post_init__`, which
inspect grids, signatures, and Python source) are a separate concern.

"""

import inspect
import logging
import struct
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field, fields, replace
from functools import partial
from math import prod
from typing import Literal, cast, no_type_check

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from beartype.roar import BeartypeException
from dags import concatenate_functions
from dags.tree import tree_path_from_qname

from _lcm.current_iid import (
    CURRENT_IID_ARGUMENT,
    CURRENT_IID_NODES_ARGUMENT,
    CURRENT_IID_ROWS_ARGUMENT,
    AdmittedGroupParams,
    CurrentIIDPlan,
    NodeOperands,
)
from _lcm.dtypes import as_canonical_float, name_of
from _lcm.engine import (
    Regime,
    SimulationPhase,
    SolutionPhase,
    StateActionSpace,
    _StochasticStateTransition,
)
from _lcm.grids import ContinuousGrid, Grid
from _lcm.off_grid import count_off_grid, off_grid_message, report_off_grid
from _lcm.params.edges import regime_kernel_params
from _lcm.params.mapping_leaf import MappingLeaf
from _lcm.params.sequence_leaf import SequenceLeaf
from _lcm.post_decision_bound import PostDecisionBoundSpec
from _lcm.probability import is_live, is_represented_zero
from _lcm.processes import _ContinuousStochasticProcess
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.reachability import PhaseReachability
from _lcm.regime_building.next_state import (
    get_next_state_function_for_solution,
    get_next_stochastic_weights_function,
)
from _lcm.regime_building.Q_and_F import (
    _get_feasibility,
    _get_interpolator_resolving_draws,
    _publish_signature,
)
from _lcm.regime_building.schedules import Side
from _lcm.shock_registry import ShockBinding
from _lcm.simulation.host_operations import (
    ProfiledSimulationOperations,
    StaticArgument,
    _BuilderInput,
)
from _lcm.simulation.memory import SimulationMemory, run_simulation_operation
from _lcm.simulation.operand_placement import place_simulation_arguments
from _lcm.simulation.residency import (
    measure_buffer_footprint,
    resident_bytes_by_device,
    union_buffer_footprints,
)
from _lcm.simulation.value_placement import simulation_value_sharding
from _lcm.solution.feasibility import (
    BoundedResult,
    merge_bound_input_status,
    reduce_bound_input_status,
    validate_runtime_bound_status,
)
from _lcm.time import (
    TimeAxis,
    describe_step,
    format_age,
    landing_step,
    period_of_step,
    stage_of_step,
    step_count,
)
from _lcm.transition_plans import (
    LotteryLifetime,
    TargetTransitionPlans,
    TransitionLotteryInfo,
    declared_law_over_codes,
)
from _lcm.typing import (
    ArrayTree,
    ConstraintFunction,
    ConstraintFunctionsMapping,
    EconFunction,
    EconFunctionArg,
    EconFunctionKwargs,
    EconFunctionsMapping,
    FlatParams,
    FlatRegimeParams,
    HostArray,
    PytreeChild,
    PytreeValue,
    RegimeName,
    RegimeTransitionFunction,
    StateName,
    StateOrActionName,
    TransitionFunction,
    TransitionFunctionName,
    frozen_host_array,
)
from _lcm.utils.containers import (
    by_position,
    in_message_order,
    unique_in_order,
    values_in_order,
)
from _lcm.utils.counts import COUNT_CAPACITY, add_counts, sum_counts
from _lcm.utils.dispatchers import productmap
from _lcm.utils.logging import raise_or_warn, validation_enabled
from _lcm.utils.namespace import ParamsQnameDepth
from lcm.exceptions import (
    ExecutionPlanningError,
    InvalidRegimeTransitionProbabilitiesError,
    InvalidStateTransitionError,
    InvalidStateTransitionProbabilitiesError,
    OffGridStateError,
    RegimeInitializationError,
    ShockDeclarationError,
)
from lcm.grids import DiscreteGrid
from lcm.shocks import ShockGroupName
from lcm.typing import (
    Bool1D,
    BoolND,
    Float1D,
    FloatND,
    FunctionName,
    IntND,
    ReferenceName,
    ScalarFloat,
    ScalarInt,
    ValueND,
)

# Rows of the state-action product one step of an off-grid count or of a
# probability check evaluates at once: the unbudgeted block and the narrowest a
# budgeted call retries down to.
_OFF_GRID_BLOCK_ROWS = 1 << 14

# The widest block a budgeted call tries first; it halves from here until the
# budget admits it.
# ponytail: fixed starting width, derive it from a compiled per-row reservation
# if large budgets ever need wider blocks.
_OFF_GRID_MAX_BLOCK_ROWS = 1 << 22

_NO_EXTRA_GRIDS: frozendict[StateOrActionName, FloatND | IntND] = frozendict({})
_NO_FUNCTIONS: EconFunctionsMapping = frozendict({})
_NO_FUNCTION_PARAMS: FlatRegimeParams = frozendict({})
_CURRENT_IID_ROW = "__off_grid_current_row"
_CURRENT_IID_SUPPORT = "__off_grid_current_support"


@dataclass(frozen=True, kw_only=True, eq=False)
class _CurrentIIDOffGridCounts:
    """Keep current-law integrity separate from landings and bound integrity."""

    counts: IntND | BoundedResult[IntND]
    """Saturating landing counts beside any canonical bound-integrity status."""
    invalid_law: BoolND
    """Mandatory producing-law invalidity, before or after mapped reduction."""


def _flatten_current_iid_off_grid_counts(
    result: _CurrentIIDOffGridCounts,
) -> tuple[tuple[PytreeValue | PytreeChild, ...], None]:
    return (result.counts, result.invalid_law), None


def _flatten_current_iid_off_grid_counts_with_keys(
    result: _CurrentIIDOffGridCounts,
) -> tuple[
    tuple[tuple[jax.tree_util.GetAttrKey, PytreeValue | PytreeChild], ...], None
]:
    return (
        (
            (jax.tree_util.GetAttrKey("counts"), result.counts),
            (jax.tree_util.GetAttrKey("invalid_law"), result.invalid_law),
        ),
        None,
    )


# keyword-only-exempt: library-callback=jax.tree_util.register_pytree_with_keys
def _unflatten_current_iid_off_grid_counts(
    _aux: None,
    children: Iterable[PytreeValue | PytreeChild],  # noqa: IMM001 - JAX passes the children of a pytree node as any iterable
) -> _CurrentIIDOffGridCounts:
    """Restore JAX transport leaves without widening checked numeric construction."""
    counts, invalid_law = children
    result = object.__new__(_CurrentIIDOffGridCounts)
    object.__setattr__(result, "counts", counts)
    object.__setattr__(result, "invalid_law", invalid_law)
    return result


jax.tree_util.register_pytree_with_keys(
    _CurrentIIDOffGridCounts,
    _flatten_current_iid_off_grid_counts_with_keys,
    _unflatten_current_iid_off_grid_counts,
    _flatten_current_iid_off_grid_counts,
)


type _OffGridOutput = IntND | BoundedResult[IntND] | _CurrentIIDOffGridCounts
type _OffGridGrid = frozendict[StateOrActionName, FloatND | IntND | HostArray]
type _OffGridArguments = frozendict[ReferenceName, PytreeValue]


@dataclass(frozen=True, kw_only=True)
class _OffGridCellInputs:
    """Named model-owned inputs of the off-grid cell builder."""

    functions: EconFunctionsMapping
    constraints: ConstraintFunctionsMapping
    constraint_order: tuple[str, ...]
    bundle: frozendict[TransitionFunctionName, TransitionFunction]
    transition_plans: TargetTransitionPlans
    target: RegimeName
    law: RegimeTransitionFunction
    states: tuple[StateName, ...]
    bound_specs: tuple[PostDecisionBoundSpec, ...] = ()
    bound_periods: tuple[int, ...] = ()
    current_iid_plan: CurrentIIDPlan | None = None
    current_iid_bindings: frozendict[ShockGroupName, ShockBinding] | None = None

    def build_cell(self) -> Callable[..., _OffGridOutput]:
        """Build the off-grid cell outside any producer cache."""
        return _build_off_grid_cell(
            functions=self.functions,
            constraints=self.constraints,
            constraint_order=self.constraint_order,
            bundle=self.bundle,
            transition_plans=self.transition_plans,
            target=self.target,
            law=self.law,
            states=self.states,
            bound_specs=self.bound_specs,
            bound_periods=self.bound_periods,
            current_iid_plan=self.current_iid_plan,
            current_iid_bindings=self.current_iid_bindings,
        )

    def keywords(self) -> frozendict[str, _BuilderInput]:
        """The builder's keyword arguments, without the optional ones left unset.

        Leaving them out keeps the producer cache's key what the builder is
        called with.
        """
        unset = frozenset(
            (() if self.bound_specs else ("bound_specs", "bound_periods"))
            + (
                ("current_iid_plan", "current_iid_bindings")
                if self.current_iid_plan is None
                else ()
            )
        )
        return frozendict(
            {
                item.name: getattr(self, item.name)
                for item in fields(self)
                if item.name not in unset
            }
        )


type _RegimeProbabilityOutput = tuple[
    frozendict[RegimeName, FloatND], frozendict[StateOrActionName, FloatND | IntND]
]
# What a law evaluated on feasible rows returns, by name: a regime law's target
# probabilities, or the codes deterministic laws of discrete states land on.
type _FeasibleRowsLawOutput = frozendict[str, ValueND]
type _FeasibleRowsOutput = tuple[
    _FeasibleRowsLawOutput, BoolND, frozendict[StateOrActionName, FloatND | IntND]
]
type _SupportSchema = tuple[
    str, int, jax.tree_util.PyTreeDef, tuple[tuple[tuple[int, ...], str], ...]
]
# Each joint support's first schema, by regime, target and kernel.
type _SupportSchemas = frozendict[tuple[RegimeName, RegimeName, str], _SupportSchema]
# One input a state-probability check binds: the period, the age, a grid or a
# parameter leaf.
type _BoundInput = int | float | ValueND | MappingLeaf | SequenceLeaf
# Identifies one bound input exactly: an array by identity, an integer by value,
# a float by its bits.
type _BindingToken = (
    tuple[type[jax.Array], int] | tuple[type[int], int] | tuple[type[float], bytes]
)
# What a cached state probability is keyed by: the law's regime, state, target,
# phase and function identity, and its exact bound inputs.
type _SpaceKey = tuple[RegimeName, frozenset[tuple[str, int]]]
type _StateProbabilityKey = tuple[
    RegimeName,
    StateName,
    RegimeName | None,
    Literal["solve", "simulate"] | None,
    int,
    tuple[tuple[str, _BindingToken], ...],
]
# What one phase feeds a state law: the identities of the functions it reads and
# the names of the carried grids it reads.
type _ConsumedContext = tuple[frozenset[tuple[FunctionName, int]], frozenset[str]]
# The law and the inputs a cached state probability was computed from.
type _BoundInputs = tuple[Callable[..., FloatND] | _BoundInput, ...]
# One leaf of a placed producer operand: an array, or a host array or scalar.
type _OperandLeaf = ValueND | HostArray | np.generic | bool | int | float


class _SerialValidationRequired(Exception):  # noqa: N818
    """Select the original diagnostic route before publishing any warning."""


@dataclass(frozen=True, kw_only=True)
class _StateProbabilitySummary:
    """A call-owned reduced result; never retain the probability grid itself."""

    shape: tuple[int, ...]
    flag: jax.Array
    bound_inputs: _BoundInputs = field(repr=False)
    """Keep identity-keyed immutable operands alive until the summary closes."""


@dataclass(kw_only=True)  # noqa: IMM004 - validator's summary of the checks it reports once
class _ValidationSummary:
    """Call-owned flags and bindings, never validity retained across calls.

    The summary holds no simulation memory: each method that charges one takes
    the memory as it stands and returns the next memory.
    """

    producers: ProfiledSimulationOperations | None = None
    """Model-owned owner of unbudgeted off-grid counts; `None` keeps them per call."""
    process_grid_resolver: ProcessGridResolver | None = None
    _flags: tuple[jax.Array, ...] = ()
    _spaces: frozendict[_SpaceKey, StateActionSpace] = field(
        default=frozendict(), repr=False
    )
    _probabilities: frozendict[_StateProbabilityKey, _StateProbabilitySummary] = field(
        default=frozendict(), repr=False
    )

    def state_action_space(
        self,
        *,
        regime: Regime,
        params: FlatRegimeParams,
        memory: SimulationMemory | None,
    ) -> tuple[StateActionSpace, SimulationMemory | None]:
        """Reuse one concrete space only within this call and exact binding.

        Returns:
            The space, with the memory holding a space built by this call.

        """
        key = (
            regime.name,
            frozenset((name, id(value)) for name, value in params.items()),
        )
        if key not in self._spaces:
            space = regime.solution.state_action_space(
                regime_params=params, process_grid_resolver=self.process_grid_resolver
            )
            self._spaces = self._spaces | {key: space}  # noqa: IMM007 - validator's summary of the checks it reports once
            if memory is not None:
                memory = memory.with_held(tree=(space.states, space.actions))
        return self._spaces[key], memory

    def append(
        self,
        *,
        function: Callable[..., jax.Array],
        arguments: frozendict[str, ArrayTree],
        memory: SimulationMemory | None,
        static_arguments: frozendict[str, StaticArgument] = frozendict({}),
    ) -> SimulationMemory | None:
        """Admit and retain only one check's reduced output.

        Returns:
            The memory holding the reduced output.

        """
        flag, memory = run_simulation_operation(
            memory=memory,
            function=function,
            arguments=arguments,
            static_arguments=static_arguments,
        )
        self._flags = (*self._flags, flag)  # noqa: IMM007 - validator's summary of the checks it reports once
        return memory

    def reuse_state_probability(
        self, key: _StateProbabilityKey
    ) -> _StateProbabilitySummary | None:
        """Append the flag of a retained reduction for `key` and return it."""
        cached = self._probabilities.get(key)
        if cached is not None:
            self._flags = (*self._flags, cached.flag)  # noqa: IMM007 - validator's summary of the checks it reports once
        return cached

    def remember_state_probability(
        self,
        *,
        key: _StateProbabilityKey,
        shape: tuple[int, ...],
        bound_inputs: _BoundInputs,
    ) -> None:
        """Retain the latest flag as the reduction of `key`, not its probabilities."""
        self._probabilities = self._probabilities | {  # noqa: IMM007 - validator's summary of the checks it reports once
            key: _StateProbabilitySummary(
                shape=shape, flag=self._flags[-1], bound_inputs=bound_inputs
            )
        }

    def valid(
        self, *, memory: SimulationMemory | None
    ) -> tuple[bool, SimulationMemory | None]:
        """Read the packed reduced flags once on the valid numerical path.

        Returns:
            Whether every flag is clear, with the memory holding the packed flags.

        """
        if not self._flags:
            return True, memory
        packed, memory = run_simulation_operation(
            memory=memory,
            function=_pack_validation_flags,
            arguments=frozendict({"flags": self._flags}),
        )
        return not np.asarray(packed).any(), memory

    def close(self) -> None:
        """Release all concrete temporary roots after validation completes.

        The memory that charged them closes its unit separately, on the
        normal path, with `SimulationMemory.with_unit_closed`.
        """
        jax.block_until_ready(self._flags)
        self._flags = ()  # noqa: IMM007 - validator's summary of the checks it reports once
        self._spaces = frozendict()  # noqa: IMM007 - validator's summary of the checks it reports once
        self._probabilities = frozendict()  # noqa: IMM007 - validator's summary of the checks it reports once


def _base_state_action_space(
    *,
    regime: Regime,
    params: FlatRegimeParams,
    summary: _ValidationSummary | None,
    process_grid_resolver: ProcessGridResolver | None,
    memory: SimulationMemory | None,
) -> tuple[StateActionSpace, SimulationMemory | None]:
    """Build the regime's space, reusing the summary's within one call.

    Returns:
        The space, with the memory holding a space the summary built.

    """
    if summary is None:
        return regime.solution.state_action_space(
            regime_params=params, process_grid_resolver=process_grid_resolver
        ), memory
    return summary.state_action_space(regime=regime, params=params, memory=memory)


@jax.jit
def _pack_validation_flags(*, flags: tuple[jax.Array, ...]) -> jax.Array:
    """Concatenate reduced flags in legacy diagnostic order."""
    return jnp.concatenate([jnp.atleast_1d(flag).astype(jnp.int32) for flag in flags])


@partial(jax.jit, static_argnames=("inactive_indices",))
def regime_probability_flags(
    *,
    probabilities: tuple[jax.Array, ...],
    inactive_indices: tuple[int, ...],
    rows: jax.Array | None = None,
) -> jax.Array:
    """Use exactly the regime validator's existing numerical predicates.

    `rows` restricts every predicate to the rows it marks — the agents an
    actual law is evaluated for; `None` checks every row.
    """
    if rows is None:
        all_probs = jnp.stack(probabilities)
        counted = jnp.ones(all_probs.shape[1:], dtype=bool)
    else:
        # A law constant across agents yields scalars; spread it over the rows.
        *spread, counted = jnp.broadcast_arrays(*probabilities, rows)
        all_probs = jnp.stack(spread)
    return jnp.stack(
        (
            jnp.any(~jnp.isfinite(all_probs) & counted),
            jnp.any(((all_probs < 0) | (all_probs > 1)) & counted),
            jnp.any(_unit_mass_violations(jnp.sum(all_probs, axis=0)) & counted),
            *(jnp.any((all_probs[index] > 0) & counted) for index in inactive_indices),
        )
    )


def regime_probability_inactive_indices(
    *,
    names: tuple[RegimeName, ...],
    active_regimes_next_period: tuple[RegimeName, ...],
) -> tuple[int, ...]:
    """Return the positions of the law outputs outside the declared targets.

    Ascending, so the static argument of `regime_probability_flags` and hence
    its compiled executable are the same wherever the law is checked.
    """
    return tuple(
        index
        for index, name in enumerate(names)
        if name not in active_regimes_next_period
    )


@jax.jit
def _state_probability_flags(
    *, probabilities: jax.Array, outside_group: jax.Array | None = None
) -> jax.Array:
    """Keep the separate state-law mass rule, including its existing rtol.

    With a fixed-component mask, a third flag reports any positive mass on a
    target outside the source code's group.
    """
    flags = (
        jnp.any((probabilities < 0) | (probabilities > 1)),
        ~jnp.allclose(jnp.sum(probabilities, axis=-1), 1.0, atol=1e-6),
    )
    if outside_group is not None:
        flags = (*flags, jnp.any(outside_group & (probabilities > 0)))
    return jnp.stack(flags)


@jax.jit
def _joint_probability_flags(*, probabilities: jax.Array) -> jax.Array:
    """Reduce joint numerical failures without retaining the probability grid."""
    return jnp.stack(
        (
            jnp.any(~jnp.isfinite(probabilities)),
            jnp.any((probabilities < 0) | (probabilities > 1)),
            jnp.any(_unit_mass_violations(jnp.sum(probabilities, axis=-1))),
        )
    )


@jax.jit
def _support_finiteness_flags(*, leaves: tuple[jax.Array, ...]) -> jax.Array:
    """Report each concrete support leaf without reading its payload on the host."""
    return jnp.stack([~jnp.all(jnp.isfinite(leaf)) for leaf in leaves])


def validate_transitions(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    ages: TimeAxis,
    logger: logging.Logger,
    summary: _ValidationSummary | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    memory: SimulationMemory | None = None,
    producers: ProfiledSimulationOperations | None = None,
) -> SimulationMemory | None:
    """Validate regime and state transition probabilities before solve / simulate.

    Runs the regime-transition check then the state-transition check, both
    gated on the logger's explicit runtime policy. Off-grid landings on a grid
    declared `off_grid="raise"` are checked regardless; landings on other grids
    are counted only when that policy is on and the logger reports warnings.

    Args:
        regimes: Immutable mapping of regime names to regimes.
        flat_params: Immutable mapping of regime names to flat parameter mappings.
        ages: Age grid for the model.
        logger: Logger carrying the runtime-validation policy.
        memory: Budgeted owner that admits every off-grid count producer before
            dispatch, or `None` for an unbudgeted call.
        producers: Model-owned owner that keeps an unbudgeted call's off-grid
            counts compiled across calls, or `None` to keep them for this call.

    Returns:
        The next memory, `None` for an unbudgeted call.

    """
    if not validation_enabled(logger):
        return _validate_off_grid_under(
            memory=memory,
            producers=producers,
            regimes=regimes,
            flat_params=flat_params,
            ages=ages,
            logger=logger,
            process_grid_resolver=process_grid_resolver,
        )
    if summary is not None:
        return _validate_transition_sequence(
            regimes=regimes,
            flat_params=flat_params,
            ages=ages,
            logger=logger,
            summary=summary,
            process_grid_resolver=process_grid_resolver,
            simulation_memory=memory,
            simulation_producers=producers,
        )
    pending = _ValidationSummary(
        producers=producers, process_grid_resolver=process_grid_resolver
    )
    speculative_error: Exception | None = None
    try:
        try:
            memory = _validate_transition_sequence(
                regimes=regimes,
                flat_params=flat_params,
                ages=ages,
                logger=logger,
                summary=pending,
                process_grid_resolver=process_grid_resolver,
                simulation_memory=memory,
            )
            accepted, memory = pending.valid(memory=memory)
        except ExecutionPlanningError, MemoryError, jax.errors.JaxRuntimeError:
            raise
        # Speculation publishes nothing; the serial retry preserves the first
        # user-law diagnostic while resource failures and hint violations
        # propagate directly. A failure the retry does not reproduce is raised
        # as it was.
        except BeartypeException:
            raise
        # The summary declined a check it cannot run reduced: the serial
        # route runs it, and nothing failed.
        except _SerialValidationRequired:
            accepted = False
        except Exception as error:  # noqa: BLE001 - raised after the serial pass
            speculative_error = error
            accepted = False
    finally:
        pending.close()
    if memory is not None:
        memory = memory.with_unit_closed()
    if not accepted:
        # The speculative error's traceback holds this frame, so the name is
        # cleared on every exit: a reference cycle would keep the pass's
        # arrays alive until the cyclic collector runs.
        try:
            memory = _validate_transition_sequence(
                regimes=regimes,
                flat_params=flat_params,
                ages=ages,
                logger=logger,
                summary=None,
                process_grid_resolver=process_grid_resolver,
                simulation_memory=memory,
                simulation_producers=producers,
            )
            if speculative_error is not None:
                raise speculative_error
        finally:
            speculative_error = None
    return _validate_off_grid_under(
        memory=memory,
        producers=producers,
        regimes=regimes,
        flat_params=flat_params,
        ages=ages,
        logger=logger,
        process_grid_resolver=process_grid_resolver,
    )


def _validate_off_grid_under(
    *,
    memory: SimulationMemory | None,
    producers: ProfiledSimulationOperations | None,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    ages: TimeAxis,
    logger: logging.Logger,
    process_grid_resolver: ProcessGridResolver | None,
) -> SimulationMemory | None:
    """Run every off-grid count through one call-owned summary of `memory`.

    Returns:
        The next memory, its unit closed.

    """
    summary = _ValidationSummary(
        producers=producers,
        process_grid_resolver=process_grid_resolver,
    )
    try:
        memory = validate_off_grid_transitions(
            regimes=regimes,
            flat_params=flat_params,
            ages=ages,
            logger=logger,
            summary=summary,
            process_grid_resolver=process_grid_resolver,
            memory=memory,
        )
    finally:
        summary.close()
    return None if memory is None else memory.with_unit_closed()


def validate_off_grid_transitions(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    ages: TimeAxis,
    logger: logging.Logger,
    mandatory_only: bool = False,
    summary: _ValidationSummary | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    memory: SimulationMemory | None = None,
) -> SimulationMemory | None:
    """Enforce `off_grid="raise"` grids, and count every grid at `"debug"`.

    A `"raise"` grid is always counted and refuses an exterior landing. The
    count-only diagnostics for the other rules run only when the call's
    `log_level` is `"debug"`, runtime checks are enabled and `mandatory_only`
    is false, since each count can expand a full phase Cartesian grid.

    A regime whose solve kernels count its landings is left out: its gated
    edges decide which landings are reached only once values are known. Its
    realized landings are counted as simulation advances.

    Returns:
        The next memory, `None` for an unbudgeted call.
    """
    checked = (
        validation_enabled(logger)
        and not mandatory_only
        and logger.isEnabledFor(logging.DEBUG)
    )
    for step in range(step_count(ages) - 1):
        for name in by_position(
            items=regimes, position=lambda key: regimes[key].regime_id
        ):
            regime = regimes[name]
            if regime.solution.counts_raise_landings:
                continue
            for law, reachability, realized in _regime_laws_at_period(
                regime=regime, regime_name=name, period=step
            ):
                phase = regime.simulation if realized else regime.solution
                for target in reachability.targets(step=step, source=name):
                    target_phase = (
                        regimes[target].simulation
                        if realized
                        else regimes[target].solution
                    )
                    grids = {
                        state: grid
                        for state, grid in target_phase.grids.items()
                        if state in target_phase.state_names
                        and isinstance(grid, ContinuousGrid)
                        and not isinstance(grid, _ContinuousStochasticProcess)
                        and (checked or grid.off_grid == "raise")
                    }
                    if not grids:
                        continue
                    plan = phase.transition_plans[target]
                    grids = {
                        state: grid
                        for state, grid in grids.items()
                        if state in plan.outputs
                    }
                    if not grids:
                        continue
                    base = regimes[target].solution.state_action_space(
                        regime_params=regime_kernel_params(
                            flat_params=flat_params, regime_name=target
                        ),
                        process_grid_resolver=process_grid_resolver,
                    )
                    axes = frozendict(
                        {
                            **base.states,
                            **landing_state_axes(
                                regime=regimes[target], ages=ages, step=step
                            ),
                        }
                    )
                    points = frozendict(
                        {
                            state: axes[state] if state in axes else grid.to_jax()
                            for state, grid in grids.items()
                        }
                    )
                    states = tuple(
                        name for name in target_phase.state_names if name in points
                    )
                    counts, memory = _off_grid_target_counts(
                        regime=regime,
                        phase=phase,
                        target=target,
                        law=law,
                        points=points,
                        states=states,
                        target_axes=axes,
                        period=step,
                        flat_params=flat_params,
                        ages=ages,
                        summary=summary,
                        process_grid_resolver=process_grid_resolver,
                        memory=memory,
                    )
                    counts = _validate_off_grid_bound_status(
                        counts=counts,
                        phase=phase,
                        regime_name=name,
                        period=step,
                        ages=ages,
                    )
                    for index, state in enumerate(states):
                        grid = grids[state]
                        if grid.off_grid == "raise" and int(counts[index, 1]):
                            raise OffGridStateError(
                                off_grid_message(
                                    count=int(counts[index, 1]),
                                    regime=name,
                                    target=target,
                                    period=period_of_step(ages=ages, step=step),
                                    state=state,
                                    stage=stage_of_step(ages=ages, step=step),
                                    phase="simulate" if realized else "solve",
                                )
                            )
                        report_off_grid(
                            count=int(counts[index, 0]),
                            rule=grid.off_grid,
                            regime=name,
                            target=target,
                            period=period_of_step(ages=ages, step=step),
                            state=state,
                            phase="simulate" if realized else "solve",
                            logger=logger,
                            stage=stage_of_step(ages=ages, step=step),
                        )
    return memory


def _validate_off_grid_bound_status(
    *,
    counts: _OffGridOutput,
    phase: SolutionPhase | SimulationPhase,
    regime_name: RegimeName,
    period: int,
    ages: TimeAxis,
) -> IntND:
    """Validate canonical bound integrity before interpreting reached landings."""
    if isinstance(counts, _CurrentIIDOffGridCounts):
        if bool(counts.invalid_law):
            raise ShockDeclarationError(
                f"Invalid current IID law in regime {regime_name!r}, "
                f"{describe_step(ages=ages, step=period)}."
            )
        counts = counts.counts
    if isinstance(counts, BoundedResult):
        validate_runtime_bound_status(
            statuses=counts.bound_status,
            bound_specs=tuple(
                bound for bound in phase.post_decision_bounds if bound.kind == "dag"
            ),
            regime_name=regime_name,
            period=period,
        )
        counts = counts.output
    return cast("IntND", counts)


def _off_grid_target_counts(
    *,
    regime: Regime,
    phase: SolutionPhase | SimulationPhase,
    target: RegimeName,
    law: RegimeTransitionFunction,
    states: tuple[StateName, ...],
    points: frozendict[StateName, Float1D],
    target_axes: frozendict[StateName, FloatND | IntND],
    period: int,
    flat_params: FlatParams,
    ages: TimeAxis,
    summary: _ValidationSummary | None,
    process_grid_resolver: ProcessGridResolver | None,
    memory: SimulationMemory | None,
) -> tuple[_OffGridOutput, SimulationMemory | None]:
    """Reuse canonical DAG/node resolution and admitted Cartesian-law execution.

    Returns:
        The counts, with the memory holding the summary's space.

    """
    params = regime_kernel_params(flat_params=flat_params, regime_name=regime.name)
    base, memory = _base_state_action_space(
        regime=regime,
        params=params,
        summary=summary,
        process_grid_resolver=process_grid_resolver,
        memory=memory,
    )
    space = _state_action_space_for_period(regime=regime, base=base, period=period)
    functions, constraints = phase.feasibility_pools_by_period[period]
    plan = phase.transition_plans[target]
    bundle = phase.transitions[target]
    current_plan = regime.solution.current_iid_plans.get(period)
    dag_bounds = tuple(
        bound for bound in phase.post_decision_bounds if bound.kind == "dag"
    )
    cell_inputs = _OffGridCellInputs(
        functions=functions,
        constraints=constraints,
        constraint_order=phase.constraint_order,
        bundle=bundle,
        transition_plans=phase.transition_plans,
        target=target,
        law=law,
        states=states,
        bound_specs=dag_bounds,
        bound_periods=(period,) if dag_bounds else (),
        current_iid_plan=current_plan,
        current_iid_bindings=None
        if current_plan is None
        else _off_grid_current_bindings(regime=regime, phase=phase),
    )
    owned_inputs = cell_inputs.keywords()
    available: dict[StateOrActionName, FloatND | IntND | HostArray] = {
        **space.states,
        **space.actions,
    }
    if phase is regime.simulation:
        available |= dict(_phase_extra_grids(regime=regime, phase="simulate"))
    if current_plan is not None:
        available[_CURRENT_IID_ROW] = frozen_host_array(
            np.arange(current_plan.indices.shape[0], dtype=np.int32)
        )
    grid_names = (
        *phase.state_names,
        *space.action_names,
        *((_CURRENT_IID_ROW,) if current_plan is not None else ()),
    )
    scalar_inputs: dict[ReferenceName, PytreeValue] = {
        **regime.resolved_fixed_params,
        **params,
        "age": ages.values[period],  # noqa: PD011
        "period": jnp.int32(period),
        **{f"__off_grid_points_{state}": nodes for state, nodes in points.items()},
        **{
            f"__off_grid_nodes_{name}": target_axes[name.removeprefix("next_")]
            for name, lottery in plan.lotteries.items()
            if lottery.support_provider_name is None
        },
    }
    if current_plan is not None:
        scalar_inputs.update(
            {
                CURRENT_IID_ARGUMENT: frozendict(
                    {
                        name: flat_params.get(name, frozendict({}))
                        for name, _, _ in current_plan.bindings
                    }
                ),
                CURRENT_IID_NODES_ARGUMENT: current_plan.node_operands,
                CURRENT_IID_ROWS_ARGUMENT: current_plan.indices,
            }
        )
    scalar_kwargs = frozendict(scalar_inputs)
    if memory is None:
        owner = None if summary is None else summary.producers
        n_rows = prod(jnp.shape(axis)[0] for axis in available.values())
        # A single block runs op by op. A count over several blocks compiles its
        # loop on every eager call, so a model-owned owner caches the compilation.
        if owner is not None and n_rows > _OFF_GRID_BLOCK_ROWS:
            count = owner.built(
                builder=_build_unbudgeted_off_grid_count,
                grid_names=grid_names,
                **owned_inputs,
            )
            return count(
                grid_args=frozendict(available), scalar_kwargs=scalar_kwargs
            ), memory
        return _off_grid_counts_law(
            grid_args=frozendict(available),
            scalar_kwargs=scalar_kwargs,
            grid_names=grid_names,
            func=(
                cell_inputs.build_cell()
                if owner is None
                else owner.built(builder=_build_off_grid_cell, **owned_inputs)
            ),
            largest_count=1,
        ), memory
    point_call = memory.producers.built(
        builder=_build_off_grid_cell,
        **owned_inputs,
    )
    consumed = _off_grid_consumed_names(func=point_call)
    multiplicity = 1
    if consumed is not None and all(
        jnp.shape(axis)[0] > 0 for axis in available.values()
    ):
        grid_names = tuple(name for name in grid_names if name in consumed)
        multiplicity = min(
            prod(
                jnp.shape(axis)[0]
                for name, axis in available.items()
                if name not in consumed
            ),
            COUNT_CAPACITY,
        )
    arguments = frozendict(
        {"grid_args": frozendict(available), "scalar_kwargs": scalar_kwargs}
    )

    def admitted_count(block_rows: int) -> _OffGridOutput:
        return _evaluate_admitted_transition_producer(
            function=partial(
                _off_grid_counts_law,
                grid_names=grid_names,
                func=point_call,
                block_rows=block_rows,
                largest_count=1,
                multiplicity=multiplicity,
            ),
            arguments=arguments,
            memory=memory,
        )

    *wider, narrowest = _off_grid_block_candidates(
        n_rows=prod(jnp.shape(axis)[0] for axis in available.values())
    )
    for block_rows in wider:
        with suppress(ExecutionPlanningError):
            return admitted_count(block_rows), memory
    return admitted_count(narrowest), memory


def _off_grid_current_bindings(
    *, regime: Regime, phase: SolutionPhase | SimulationPhase
) -> frozendict[ShockGroupName, ShockBinding] | None:
    """Use actual simulation laws on the model's exact-age solve support."""
    if phase is not regime.simulation:
        return None
    draw_plan = regime.simulation.current_iid_draw_plan
    if draw_plan is None:
        raise ShockDeclarationError("Current IID simulation bindings are missing.")
    return draw_plan.bindings


def _off_grid_block_candidates(*, n_rows: int) -> tuple[int, ...]:
    """Return the block widths a budgeted call tries, widest first.

    The first covers the whole product when it is narrower than
    `_OFF_GRID_MAX_BLOCK_ROWS`; each next halves the previous; the last is
    `_OFF_GRID_BLOCK_ROWS`.
    """
    rows = min(n_rows, _OFF_GRID_MAX_BLOCK_ROWS)
    candidates = []
    while rows > _OFF_GRID_BLOCK_ROWS:
        candidates.append(rows)
        rows //= 2
    return (*candidates, _OFF_GRID_BLOCK_ROWS)


def _n_looped_axes(*, sizes: tuple[int, ...], block_rows: int) -> int:
    """Count the leading axes a loop walks; the others together fit one block."""
    split = len(sizes)
    block = 1
    while split and block * sizes[split - 1] <= block_rows:
        split -= 1
        block *= sizes[split]
    return split


def _grid_block(
    *,
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    grid_names: tuple[StateOrActionName, ...],
    block_rows: int,
    index: ScalarInt | int,
) -> frozendict[StateOrActionName, FloatND | IntND]:
    """Return one block's grid: a node of each looped axis, all of the others."""
    sizes = tuple(grid_args[name].shape[0] for name in grid_names)
    split = _n_looped_axes(sizes=sizes, block_rows=block_rows)
    if not split:
        return grid_args
    positions = jnp.unravel_index(jnp.int32(index), sizes[:split])
    return grid_args | {
        name: jax.lax.dynamic_slice_in_dim(grid_args[name], position, 1)
        for name, position in zip(grid_names[:split], positions, strict=True)
    }


def _first_failing_blocks(
    *,
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    grid_names: tuple[StateOrActionName, ...],
    block_rows: int,
    block_flags: Callable[..., jax.Array],
    **law_inputs: _BuilderInput,
) -> jax.Array:
    """Return, per check, the number of the first failing block, zero if none does.

    `block_flags` evaluates the law on one block's grid and reduces it to one
    boolean per check before the next block, inside one producer. The loop bound
    passes through a barrier for the reason given in `_off_grid_counts_law`.
    """
    sizes = tuple(grid_args[name].shape[0] for name in grid_names)
    split = _n_looped_axes(sizes=sizes, block_rows=block_rows)
    n_blocks = prod(sizes[:split])
    if n_blocks > np.iinfo(np.int32).max:
        raise ExecutionPlanningError(
            f"The check of a transition law needs {n_blocks} blocks, more than one "
            "int32 loop can address."
        )

    def flags_of_block(index: ScalarInt | int) -> jax.Array:
        return block_flags(
            grid_args=_grid_block(
                grid_args=grid_args,
                grid_names=grid_names,
                block_rows=block_rows,
                index=index,
            ),
            scalar_kwargs=scalar_kwargs,
            grid_names=grid_names,
            **law_inputs,
        )

    # keyword-only-exempt: library-callback=jax.lax.fori_loop
    def step(index: ScalarInt | int, first: jax.Array) -> jax.Array:
        return jnp.where((first == 0) & flags_of_block(index), index + 1, first)

    return jax.lax.fori_loop(
        jnp.int32(0),
        jax.lax.optimization_barrier(jnp.int32(n_blocks)),
        step,
        jnp.zeros(jax.eval_shape(flags_of_block, jnp.int32(0)).shape, dtype=jnp.int32),
    )


def _jit_first_failing_blocks(**inputs: _BuilderInput) -> Callable[..., jax.Array]:
    """Compile one law's loop over blocks, reused while its owner keeps it."""
    return jax.jit(partial(_first_failing_blocks, **inputs))


def _evaluate_first_failing_blocks(
    *,
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    widths: tuple[int, ...],
    memory: SimulationMemory | None,
    producers: ProfiledSimulationOperations | None,
    **inputs: _BuilderInput,
) -> tuple[jax.Array, int]:
    """Run one law's loop at the first of `widths` the budget admits."""
    arguments = frozendict({"grid_args": grid_args, "scalar_kwargs": scalar_kwargs})

    def evaluate(width: int) -> jax.Array:
        if memory is not None:
            return _evaluate_admitted_transition_producer(
                function=partial(_first_failing_blocks, block_rows=width, **inputs),
                arguments=arguments,
                memory=memory,
            )
        if producers is None:
            return _jit_first_failing_blocks(block_rows=width, **inputs)(**arguments)
        return producers.built(
            builder=_jit_first_failing_blocks, block_rows=width, **inputs
        )(**arguments)

    # Only planning refusals retry, before an executable is dispatched.
    for width in widths[:-1]:
        with suppress(ExecutionPlanningError):
            return evaluate(width), width
    return evaluate(widths[-1]), widths[-1]


def _narrow_to_one_block(
    *,
    grid_names: tuple[StateOrActionName, ...],
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    summary: _ValidationSummary | None,
    memory: SimulationMemory | None,
    producers: ProfiledSimulationOperations | None,
    **inputs: _BuilderInput,
) -> tuple[
    frozendict[StateOrActionName, FloatND | IntND],
    SimulationMemory | None,
]:
    """Return the one block of a law's grid whose probabilities the caller checks.

    A grid of at most `_OFF_GRID_BLOCK_ROWS` rows is that block. A larger one is
    first reduced to flags block by block. `summary` retains these flags;
    without it, the block returned is the one that violates the first violated
    check, so checking it raises that violation. A grid without a known
    violation returns its first block.
    """
    n_rows = _n_rows(grid_args)
    widths = (
        (_OFF_GRID_BLOCK_ROWS,)
        if memory is None
        else _off_grid_block_candidates(n_rows=n_rows)
    )
    while _n_rows(grid_args) > _OFF_GRID_BLOCK_ROWS:
        first, width = _evaluate_first_failing_blocks(
            grid_args=grid_args,
            scalar_kwargs=scalar_kwargs,
            widths=widths,
            memory=memory,
            producers=producers,
            grid_names=grid_names,
            **inputs,
        )
        failing = 0
        if summary is None:
            failing = next((n for n in np.asarray(first).tolist() if n), 0)
        else:
            memory = summary.append(
                function=_pack_validation_flags,
                arguments=frozendict({"flags": (first,)}),
                memory=memory,
            )
        grid_args = _grid_block(
            grid_args=grid_args,
            grid_names=grid_names,
            block_rows=width if failing else _OFF_GRID_BLOCK_ROWS,
            index=max(failing - 1, 0),
        )
        # A failing block of a wide loop is narrowed once more.
        widths = (_OFF_GRID_BLOCK_ROWS,)
    return grid_args, memory


def _n_rows(grid_args: frozendict[StateOrActionName, FloatND | IntND]) -> int:
    """The rows of the Cartesian product of the grids."""
    return prod(axis.shape[0] for axis in grid_args.values())


def _regime_block_flags(
    *,
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    grid_names: tuple[StateOrActionName, ...],
    law: Callable[..., frozendict[RegimeName, FloatND]],
    feasibility: Callable[..., BoolND],
    regime_order: tuple[RegimeName, ...],
    active_regimes_next_period: tuple[RegimeName, ...],
) -> jax.Array:
    """Check one block of a regime law on its feasible rows."""
    probabilities, feasible, _ = _feasible_rows_law(
        grid_args=grid_args,
        scalar_kwargs=scalar_kwargs,
        grid_names=grid_names,
        law=_NamedArgumentsCall(
            func=law, names=frozenset(inspect.signature(law).parameters)
        ),
        feasibility=_NamedArgumentsCall(
            func=feasibility, names=frozenset(inspect.signature(feasibility).parameters)
        ),
    )
    names = tuple(name for name in regime_order if name in probabilities)
    return regime_probability_flags(
        probabilities=values_in_order(mapping=probabilities, names=names),
        inactive_indices=regime_probability_inactive_indices(
            names=names, active_regimes_next_period=active_regimes_next_period
        ),
        rows=feasible,
    )


def _state_block_flags(
    *,
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    grid_names: tuple[StateOrActionName, ...],
    func: Callable[..., FloatND],
    state_name: StateName,
    fixed_of_code: tuple[int, ...] | None,
) -> jax.Array:
    """Check one block of a state law."""
    probabilities = _state_probability_law(
        grid_args=grid_args,
        scalar_kwargs=scalar_kwargs,
        grid_names=grid_names,
        func=func,
    )
    # The caller refuses a law with another number of outcomes by its shape.
    if fixed_of_code is None or probabilities.shape[-1] != len(fixed_of_code):
        return _state_probability_flags(probabilities=probabilities)
    mesh = jnp.meshgrid(*(grid_args[name] for name in grid_names), indexing="ij")
    groups = jnp.asarray(fixed_of_code)
    source_groups = groups[mesh[grid_names.index(state_name)].ravel()]
    return _state_probability_flags(
        probabilities=probabilities,
        outside_group=source_groups.reshape(-1, *([1] * (probabilities.ndim - 1)))
        != groups,
    )


def _joint_block_flags(
    *,
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    grid_names: tuple[StateOrActionName, ...],
    func: Callable[..., frozendict[str, FloatND | IntND]],
    weight_names: tuple[str, ...],
) -> jax.Array:
    """Check one block of a target's joint weights, in the order of their laws."""
    weights = _joint_weight_law(
        grid_args=grid_args,
        scalar_kwargs=scalar_kwargs,
        grid_names=grid_names,
        func=func,
    )
    return jnp.concatenate(
        [_joint_probability_flags(probabilities=weights[name]) for name in weight_names]
    )


def _build_unbudgeted_off_grid_count(
    *,
    grid_names: tuple[StateOrActionName, ...],
    functions: EconFunctionsMapping,
    constraints: ConstraintFunctionsMapping,
    constraint_order: tuple[str, ...],
    bundle: frozendict[TransitionFunctionName, TransitionFunction],
    transition_plans: TargetTransitionPlans,
    target: RegimeName,
    law: RegimeTransitionFunction,
    states: tuple[StateName, ...],
    bound_specs: tuple[PostDecisionBoundSpec, ...] = (),
    bound_periods: tuple[int, ...] = (),
    current_iid_plan: CurrentIIDPlan | None = None,
    current_iid_bindings: frozendict[ShockGroupName, ShockBinding] | None = None,
) -> Callable[..., _OffGridOutput]:
    """Compile one cell's whole count, reused for as long as its owner keeps it."""
    return jax.jit(
        partial(
            _off_grid_counts_law,
            grid_names=grid_names,
            func=_build_off_grid_cell(
                functions=functions,
                constraints=constraints,
                constraint_order=constraint_order,
                bundle=bundle,
                transition_plans=transition_plans,
                target=target,
                law=law,
                states=states,
                bound_specs=bound_specs,
                bound_periods=bound_periods,
                current_iid_plan=current_iid_plan,
                current_iid_bindings=current_iid_bindings,
            ),
            largest_count=1,
        )
    )


def _build_off_grid_cell(
    *,
    functions: EconFunctionsMapping,
    constraints: ConstraintFunctionsMapping,
    constraint_order: tuple[str, ...],
    bundle: frozendict[TransitionFunctionName, TransitionFunction],
    transition_plans: TargetTransitionPlans,
    target: RegimeName,
    law: RegimeTransitionFunction,
    states: tuple[StateName, ...],
    bound_specs: tuple[PostDecisionBoundSpec, ...] = (),
    bound_periods: tuple[int, ...] = (),
    current_iid_plan: CurrentIIDPlan | None = None,
    current_iid_bindings: frozendict[ShockGroupName, ShockBinding] | None = None,
) -> Callable[..., _OffGridOutput]:
    """Compose a model-owned cell while leaving all numerical nodes as operands."""
    feasibility = _get_feasibility(
        functions=functions,
        constraints=constraints,
        constraint_order=constraint_order,
        bound_specs=bound_specs,
        bound_periods=bound_periods,
    )
    plan = transition_plans[target]
    lotteries = plan.lottery_order
    support_names = tuple(
        provider
        for name in lotteries
        if (provider := plan.lotteries[name].support_provider_name) is not None
    )
    raw_reader = _OffGridNode(
        states=states,
        lotteries=tuple((name, plan.lotteries[name].weight_name) for name in lotteries),
    )
    resolution = _get_interpolator_resolving_draws(
        next_V_interpolator=raw_reader,
        bundle=bundle,
        functions=functions,
        stochastic_names=lotteries,
        draw_dependent_names=tuple(f"next_{name}" for name in states),
        node_values=frozendict({}),
        support_provider_names=frozendict(
            {
                name: plan.lotteries[name].support_provider_name
                or f"__off_grid_nodes_{name}"
                for name in lotteries
            }
        ),
    )
    reader = (
        productmap(
            func=resolution.interpolator,
            variables=lotteries,
            batch_sizes=frozendict.fromkeys(lotteries, 0),
        )
        if lotteries
        else resolution.interpolator
    )
    next_inputs = get_next_state_function_for_solution(
        transitions=bundle,
        functions=functions,
        targets=(*lotteries, *support_names),
    )
    weights = get_next_stochastic_weights_function(
        regime_name=target,
        functions=functions,
        transitions=bundle,
        transition_plans=transition_plans,
    )
    cell = _OffGridCell(
        next_inputs=_NamedArgumentsCall(
            func=next_inputs, names=frozenset(inspect.signature(next_inputs).parameters)
        ),
        weights=_NamedArgumentsCall(
            func=weights, names=frozenset(inspect.signature(weights).parameters)
        ),
        feasibility=_NamedArgumentsCall(
            func=feasibility, names=frozenset(inspect.signature(feasibility).parameters)
        ),
        regime_law=_NamedArgumentsCall(
            func=law, names=frozenset(inspect.signature(law).parameters)
        ),
        reader=_NamedArgumentsCall(
            func=reader, names=frozenset(inspect.signature(reader).parameters)
        ),
        target=target,
    )
    if current_iid_plan is None:
        return cell
    if current_iid_bindings is not None:
        if set(current_iid_bindings) != {
            name for name, _, _ in current_iid_plan.bindings
        }:
            raise ShockDeclarationError(
                "Current IID phase bindings differ from solve support."
            )
        current_iid_plan = CurrentIIDPlan(
            bindings=tuple(
                (name, current_iid_bindings[name], nodes)
                for name, _, nodes in current_iid_plan.bindings
            ),
            indices=current_iid_plan.indices,
        )
    return _CurrentIIDOffGridCell(cell=cell, plan=current_iid_plan)


def _off_grid_counts_law(
    *,
    grid_args: _OffGridGrid,
    scalar_kwargs: _OffGridArguments,
    grid_names: tuple[StateOrActionName, ...],
    func: Callable[..., _OffGridOutput],
    block_rows: int | None = None,
    largest_count: int | None = None,
    multiplicity: int = 1,
) -> _OffGridOutput:
    """Reduce saturating integer counts block by block inside one producer.

    `func` returns one point's counts with the checked states and the
    (raw, non-finite) pair as its last two axes; every leading axis is summed.
    `largest_count` is a static bound on each of its elements, which keeps a
    block's sum a single exact int32 reduction wherever the bound allows.

    The trailing axes whose product fits `block_rows` (default
    `_OFF_GRID_BLOCK_ROWS`) are evaluated together; a loop walks the remaining
    leading axes and accumulates the counts, so no intermediate holds more than
    one block of rows, however large the state-action product is. Every
    addition saturates at `COUNT_CAPACITY`, so a total is exact below it and a
    positive population never reads as zero.

    The loop bound passes through an optimization barrier. XLA's GPU compiler
    evaluates the dynamic-slice offsets of a loop with a known trip count once
    per iteration, so a visible bound makes compiling a count over many blocks
    take longer than running it.
    """
    rows = _OFF_GRID_BLOCK_ROWS if block_rows is None else block_rows
    point = _GridPointCall(names=grid_names, scalar_kwargs=scalar_kwargs, func=func)

    def reduce_rows(*, counts: _OffGridOutput, n_rows: int | None) -> _OffGridOutput:
        if isinstance(counts, _CurrentIIDOffGridCounts):
            return _CurrentIIDOffGridCounts(
                counts=cast(
                    "IntND | BoundedResult[IntND]",
                    reduce_rows(counts=counts.counts, n_rows=n_rows),
                ),
                invalid_law=jnp.any(counts.invalid_law),
            )
        bounded = isinstance(counts, BoundedResult)
        ordinary = cast("IntND", counts.output if bounded else counts)
        result = sum_counts(
            counts=ordinary, axis=tuple(range(ordinary.ndim - 2)), largest=largest_count
        )
        return (
            BoundedResult(
                output=result,
                bound_status=reduce_bound_input_status(
                    statuses=cast("BoundedResult[IntND]", counts).bound_status,
                    active=jnp.asarray(a=True)
                    if n_rows is None
                    else jnp.ones((n_rows,), dtype=bool),
                ),
            )
            if bounded
            else result
        )

    if not grid_names:
        return _repeat_off_grid_counts(
            counts=reduce_rows(counts=point(), n_rows=None), multiplicity=multiplicity
        )
    axes = tuple(jnp.asarray(grid_args[name]) for name in grid_names)
    split = _n_looped_axes(sizes=tuple(axis.shape[0] for axis in axes), block_rows=rows)
    outer, inner = axes[:split], axes[split:]
    outer_shape = tuple(axis.shape[0] for axis in outer)

    def count_block(index: ScalarInt) -> _OffGridOutput:
        fixed = tuple(
            axis[position]
            for axis, position in zip(
                outer, jnp.unravel_index(index, outer_shape), strict=True
            )
        )
        if not inner:
            return reduce_rows(counts=point(*fixed), n_rows=None)
        mesh = jnp.meshgrid(*inner, indexing="ij")
        return reduce_rows(
            counts=jax.vmap(partial(point, *fixed))(*(array.ravel() for array in mesh)),
            n_rows=prod(axis.shape[0] for axis in inner),
        )

    if not outer:
        return _repeat_off_grid_counts(
            counts=count_block(jnp.int32(0)), multiplicity=multiplicity
        )
    n_blocks = prod(outer_shape)
    if n_blocks > np.iinfo(np.int32).max:
        raise ExecutionPlanningError(
            f"The off-grid count needs {n_blocks} blocks, more than one int32 "
            "loop can address."
        )
    shape = jax.eval_shape(count_block, jnp.int32(0))
    return _repeat_off_grid_counts(
        counts=jax.lax.fori_loop(
            jnp.int32(0),
            jax.lax.optimization_barrier(jnp.int32(n_blocks)),
            lambda index, total: _merge_off_grid_counts(
                left=total, right=count_block(jnp.asarray(index, dtype=jnp.int32))
            ),
            jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype), shape),
        ),
        multiplicity=multiplicity,
    )


def _repeat_off_grid_counts(
    *, counts: _OffGridOutput, multiplicity: int
) -> _OffGridOutput:
    """Restore positive repeated cells through the original saturation/status merge."""
    if multiplicity < 1:
        raise ValueError("Off-grid count multiplicity must be positive.")
    result = counts
    for bit in bin(min(multiplicity, COUNT_CAPACITY))[3:]:
        result = _merge_off_grid_counts(left=result, right=result)
        if bit == "1":
            result = _merge_off_grid_counts(left=result, right=counts)
    return result


def _off_grid_consumed_names(
    *, func: Callable[..., _OffGridOutput]
) -> frozenset[ReferenceName] | None:
    """Keep every actual cell/status dependency, or decline pruning unknown records."""
    if type(func) is _CurrentIIDOffGridCell:
        names = _off_grid_consumed_names(func=func.cell)
        return (
            None
            if names is None
            else names | func.plan.state_inputs | {_CURRENT_IID_ROW}
        )
    if type(func) is not _OffGridCell:
        return None
    names: set[ReferenceName] = set()
    for reader in (
        func.next_inputs,
        func.weights,
        func.feasibility,
        func.regime_law,
        func.reader,
    ):
        if type(reader) is not _NamedArgumentsCall:
            return None
        names.update(reader.names)
    return frozenset(names)


def _merge_off_grid_counts(
    *, left: _OffGridOutput, right: _OffGridOutput
) -> _OffGridOutput:
    """Accumulate landings, bound status and current-law integrity separately."""
    if isinstance(left, _CurrentIIDOffGridCounts):
        other = cast("_CurrentIIDOffGridCounts", right)
        return _CurrentIIDOffGridCounts(
            counts=cast(
                "IntND | BoundedResult[IntND]",
                _merge_off_grid_counts(left=left.counts, right=other.counts),
            ),
            invalid_law=left.invalid_law | other.invalid_law,
        )
    if isinstance(left, BoundedResult):
        other_bound = cast("BoundedResult[IntND]", right)
        return BoundedResult(
            output=add_counts(left=left.output, right=other_bound.output),
            bound_status=tuple(
                merge_bound_input_status(left=a, right=b)
                for a, b in zip(
                    left.bound_status, other_bound.bound_status, strict=True
                )
            ),
        )
    return add_counts(left=left, right=cast("IntND", right))


@dataclass(frozen=True, kw_only=True, eq=False)
class _OffGridNode:
    """Count raw landings at one reached node of the declared lottery product."""

    states: tuple[StateName, ...]
    lotteries: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            arg_names=(
                *(f"next_{state}" for state in self.states),
                *(f"__off_grid_points_{state}" for state in self.states),
                *(name for name, _ in self.lotteries),
                *(weight for _, weight in self.lotteries),
                "__off_grid_reached",
            ),
            return_annotation="IntND",
            name="count_raw_grid_landings",
        )

    @no_type_check
    def __call__(self, **kwargs: EconFunctionArg) -> IntND:
        reached = kwargs["__off_grid_reached"]
        for name, weight in self.lotteries:
            reached = reached & is_live(kwargs[weight][kwargs[name].astype(jnp.int32)])
        # The caller's sum relies on each node contributing at most one landing.
        if any(jnp.ndim(kwargs[f"next_{state}"]) for state in self.states):
            msg = "An off-grid node count reads one landing per state."
            raise ValueError(msg)
        return jnp.stack(
            [
                jnp.stack(
                    [
                        count_off_grid(
                            values=kwargs[f"next_{state}"],
                            points=kwargs[f"__off_grid_points_{state}"],
                            feasible=reached,
                        ),
                        (reached & ~jnp.isfinite(kwargs[f"next_{state}"])).astype(
                            jnp.int32
                        ),
                    ]
                )
                for state in self.states
            ]
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class _OffGridCell:
    """Evaluate one feasible economic cell and count each of its reached nodes.

    The result keeps the lottery axes, one zero-or-one count per node, so the
    caller sums them together with the cells in one reduction.
    """

    next_inputs: Callable[..., frozendict[str, FloatND | IntND]]
    weights: Callable[..., frozendict[str, FloatND | IntND]]
    feasibility: Callable[..., BoolND | BoundedResult[BoolND]]
    regime_law: Callable[..., frozendict[RegimeName, FloatND]]
    reader: Callable[..., IntND]
    target: RegimeName

    @no_type_check
    def __call__(self, **kwargs: EconFunctionArg) -> IntND | BoundedResult[IntND]:
        support = kwargs.pop(_CURRENT_IID_SUPPORT, jnp.asarray(a=True))
        evaluated = self.feasibility(**kwargs)
        feasible = (
            evaluated.output if isinstance(evaluated, BoundedResult) else evaluated
        )
        reached = support & feasible & is_live(self.regime_law(**kwargs)[self.target])
        counts = self.reader(
            **{
                **kwargs,
                **self.next_inputs(**kwargs),
                **self.weights(**kwargs),
                "__off_grid_reached": reached,
            }
        )
        return (
            BoundedResult(
                output=counts,
                bound_status=reduce_bound_input_status(
                    statuses=evaluated.bound_status, active=support
                ),
            )
            if isinstance(evaluated, BoundedResult)
            else counts
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class _CurrentIIDOffGridCell:
    """Realize one exact joint-support row inside the existing bounded producer."""

    cell: _OffGridCell
    plan: CurrentIIDPlan

    def __call__(
        self,
        *,
        _lcm_current_iid: AdmittedGroupParams,
        _lcm_current_iid_nodes: NodeOperands,
        _lcm_current_iid_rows: IntND,
        **kwargs: EconFunctionArg,
    ) -> _CurrentIIDOffGridCounts:
        row = kwargs.pop(_CURRENT_IID_ROW)
        physical, factors, valid = self.plan.realise_nodes(
            arguments=frozendict(kwargs),
            group_params=_lcm_current_iid,
            node_operands=_lcm_current_iid_nodes,
            indices=jnp.take(_lcm_current_iid_rows, jnp.asarray(row)[None], axis=0),
        )
        return _CurrentIIDOffGridCounts(
            counts=self.cell(
                **{
                    **kwargs,
                    **{name: values[0] for name, values in physical.items()},
                    _CURRENT_IID_SUPPORT: jnp.all(~is_represented_zero(factors[:, 0])),
                }
            ),
            invalid_law=~valid,
        )


def _validate_transition_sequence(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    ages: TimeAxis,
    logger: logging.Logger,
    summary: _ValidationSummary | None,
    process_grid_resolver: ProcessGridResolver | None = None,
    simulation_memory: SimulationMemory | None = None,
    simulation_producers: ProfiledSimulationOperations | None = None,
) -> SimulationMemory | None:
    """Preserve family and item ordering for collection and serial diagnostics.

    Returns:
        The next memory, `None` for an unbudgeted call.

    """
    memory = simulation_memory
    if summary is not None and summary.producers is not None:
        simulation_producers = summary.producers
    memory = validate_regime_transition_probs_all_periods(
        producers=simulation_producers,
        regimes=regimes,
        flat_params=flat_params,
        ages=ages,
        logger=logger,
        summary=summary,
        process_grid_resolver=process_grid_resolver,
        memory=memory,
    )
    memory = validate_state_transitions_all_periods(
        producers=simulation_producers,
        regimes=regimes,
        flat_params=flat_params,
        ages=ages,
        logger=logger,
        summary=summary,
        process_grid_resolver=process_grid_resolver,
        memory=memory,
    )
    memory = validate_joint_transitions_all_periods(
        producers=simulation_producers,
        regimes=regimes,
        flat_params=flat_params,
        ages=ages,
        logger=logger,
        summary=summary,
        process_grid_resolver=process_grid_resolver,
        memory=memory,
    )
    return validate_discrete_state_laws_all_periods(
        regimes=regimes,
        flat_params=flat_params,
        ages=ages,
        logger=logger,
        summary=summary,
        process_grid_resolver=process_grid_resolver,
        memory=memory,
        producers=simulation_producers,
    )


def _params_callable_for_state_transition(
    *,
    regime: Regime,
    flat_params_for_regime: FlatRegimeParams,
    transition: _StochasticStateTransition,
) -> FlatRegimeParams:
    """Return un-qualified params for calling a state-transition function.

    Both `regime.resolved_fixed_params` and `flat_params_for_regime` key
    every transition-law param granularly (`<target>__next_<state>__<param>`),
    matching the engine's target-prefixed function qnames:

    - per-target dicts ⇒ one entry per target, possibly distinct values
    - coarse laws      ⇒ one entry per reachable carrying target, all
      sharing the same leaf — any target's binding yields the law's params

    The `StochasticTransition`'s user function is called with the raw
    parameter names from its signature, so the validator must strip
    the same qualifier before lookup. Without the strip, every
    transition-function parameter that isn't a grid axis falls through
    to the "not numerically validated" skip branch and the
    per-transition numerical check never runs.
    """
    merged = {**regime.resolved_fixed_params, **flat_params_for_regime}

    if transition.target_regime_name is None:
        # Coarse law: prefer any target's shared-leaf granular binding.
        law_name = f"next_{transition.state_name}"
        parts_by_name = {name: tree_path_from_qname(name) for name in merged}
        granular = {
            parts[2]: merged[name]
            for name, parts in parts_by_name.items()
            if len(parts) == ParamsQnameDepth.TARGETREGIME__FUNC__PARAM
            and parts[1] == law_name
        }
        if granular:
            return frozendict(granular)

        # A law with no temporally retained carrying target keeps its original
        # template-qualified binding. It may still be checked as a user declaration.
        prefix = f"{law_name}__"
        return frozendict(
            {
                name.removeprefix(prefix): value
                for name, value in merged.items()
                if name.startswith(prefix)
            }
        )

    prefix = f"{transition.target_regime_name}__next_{transition.state_name}__"
    return frozendict(
        {
            name.removeprefix(prefix): value
            for name, value in merged.items()
            if name.startswith(prefix)
        }
    )


def validate_regime_selection(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    ages: TimeAxis,
    process_grid_resolver: ProcessGridResolver | None = None,
    memory: SimulationMemory | None = None,
    producers: ProfiledSimulationOperations | None = None,
) -> SimulationMemory | None:
    """Validate every regime-selection law, at every log level.

    Every covered source period's selection must put finite mass in [0, 1] that
    sums to one on its declared targets, and zero mass elsewhere; a failure
    always raises. Under entry admission, process grids come from the sealed
    `process_grid_resolver` and each law producer is admitted against `memory`
    before it runs, so validation allocates nothing unadmitted.

    Returns:
        The next memory, `None` for an unbudgeted call.

    Raises:
        InvalidRegimeTransitionProbabilitiesError: On the first invalid row.

    """
    return validate_regime_transition_probs_all_periods(
        producers=producers,
        regimes=regimes,
        flat_params=flat_params,
        ages=ages,
        logger=None,
        process_grid_resolver=process_grid_resolver,
        memory=memory,
    )


def validate_regime_transition_probs_all_periods(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    ages: TimeAxis,
    logger: logging.Logger | None,
    summary: _ValidationSummary | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    memory: SimulationMemory | None = None,
    producers: ProfiledSimulationOperations | None = None,
) -> SimulationMemory | None:
    """Validate regime transition probabilities for all periods before solve.

    For each period (except the last), for each active non-terminal regime, evaluate
    the regime transition function on all grid points and check that inactive regimes
    receive zero probability.

    Args:
        regimes: Immutable mapping of regime names to regimes.
        flat_params: Immutable mapping of regime names to flat parameter mappings.
        ages: Age grid for the model.
        logger: Logger carrying the explicit runtime-check policy. Disabled
            checks return immediately; enabled checks raise. `None` validates
            regardless of the log level and raises on the first failure.

    Returns:
        The next memory, `None` for an unbudgeted call. A warned failure drops
        what its check charged.

    Raises:
        InvalidRegimeTransitionProbabilitiesError: If a regime transition produces
            invalid probabilities and `logger` is `None` or implies raise mode.

    """
    # Skipped when runtime checks are disabled. What that costs is the diagnosis
    # rather than the answer: the continuation aggregator measures the mass its
    # retained targets represent and returns NaN unless it is one and no weight
    # is negative, so a misspecification survives as a NaN rather than as a
    # plausible number. These checks name the regime, the period and the
    # offending target instead, which a NaN cannot.
    if logger is not None and not validation_enabled(logger):
        return memory

    for step in range(step_count(ages) - 1):
        for regime_name in by_position(
            items=regimes, position=lambda key: regimes[key].regime_id
        ):
            regime = regimes[regime_name]
            if regime.terminal:
                continue
            laws = _regime_laws_at_period(
                regime=regime, regime_name=regime_name, period=step
            )
            for law, reachability, realized in laws:
                try:
                    memory = _validate_regime_transition_single(
                        producers=producers,
                        regimes=regimes,
                        regime_params=regime_kernel_params(
                            flat_params=flat_params, regime_name=regime_name
                        ),
                        active_regimes_next_period=reachability.targets(
                            step=step, source=regime_name
                        ),
                        regime_name=regime_name,
                        period=step,
                        ages=ages,
                        summary=summary,
                        process_grid_resolver=process_grid_resolver,
                        memory=memory,
                        law=law,
                        realized=realized,
                    )
                except InvalidRegimeTransitionProbabilitiesError as error:
                    if summary is not None:
                        raise _SerialValidationRequired from error
                    if logger is None:
                        raise
                    raise_or_warn(logger=logger, error=error)
    return memory


def _regime_laws_at_period(
    *, regime: Regime, regime_name: RegimeName, period: int
) -> tuple[tuple[RegimeTransitionFunction, PhaseReachability, bool], ...]:
    """The regime laws to validate at one period, with the graph of each.

    Solved periods check the solve law against its own targets; visited periods
    of a `Phased` regime also check the actual law. The flag marks the actual
    law.
    """
    laws = []
    solved = regime.solution.validation_regime_transition_probs
    if solved is not None and period in regime.active_periods:
        laws.append((solved, regime.solution.reachability, False))
    realized = regime.simulation.validation_regime_transition_probs
    simulation_reachability = regime.simulation.reachability
    if (
        realized is not None
        and regime_name in simulation_reachability.active_regimes_by_period[period]
    ):
        laws.append((realized, simulation_reachability, True))
    return tuple(laws)


def _validate_regime_transition_single(
    *,
    regimes: frozendict[RegimeName, Regime],
    regime_params: FlatRegimeParams,
    active_regimes_next_period: tuple[RegimeName, ...],
    regime_name: RegimeName,
    period: int,
    ages: TimeAxis,
    summary: _ValidationSummary | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    memory: SimulationMemory | None = None,
    producers: ProfiledSimulationOperations | None = None,
    law: RegimeTransitionFunction,
    realized: bool = False,
) -> SimulationMemory | None:
    """Validate `law`, one phase's regime transition of one regime, at one period.

    Evaluate the law with `jax.vmap` on the Cartesian product of the grid
    variables it accepts, taken from the rows its operation evaluates:

    - the period's own nodes of an age-specialized state;
    - for an actual law, also the simulate grid of each carried-only state.

    A failing law is checked once more on the economically feasible rows alone,
    where the regime's constraints hold, because the operation masks the
    others. The mask comes from the constraints only, never from the
    probabilities, so a bad law at a feasible row still raises.

    Returns:
        The next memory, `None` for an unbudgeted call.

    """
    regime = regimes[regime_name]
    base_space, memory = _base_state_action_space(
        regime=regime,
        params=regime_params,
        summary=summary,
        process_grid_resolver=process_grid_resolver,
        memory=memory,
    )
    state_action_space = _state_action_space_for_period(
        regime=regime, base=base_space, period=period
    )
    available_grids: dict[StateOrActionName, FloatND | IntND] = {
        **state_action_space.states,
        **state_action_space.actions,
    }
    if realized:
        available_grids |= {
            name: regime.simulation.grids[name].to_jax()
            for name in regime.simulation.state_names
            if name in regime.simulation.carried_only_state_names
        }
    law_names = frozenset(inspect.signature(law).parameters)
    # Pin to int32: a Python-int `period` traced through `jax.vmap` becomes
    # int64 under x64, breaking any int32 `period` contract downstream.
    period_kwargs = {"period": jnp.int32(period), "age": ages.values[period]}  # noqa: PD011
    regime_order = tuple(
        by_position(items=regimes, position=lambda name: regimes[name].regime_id)
    )
    grid_args = frozendict({k: v for k, v in available_grids.items() if k in law_names})
    scalar_kwargs = frozendict(
        {k: v for k, v in regime_params.items() if k in law_names} | period_kwargs
    )
    n_cells = _n_rows(grid_args)
    grid_args, memory = _narrow_to_one_block(
        grid_names=_grid_names_read(functions=(law,), grids=grid_args),
        grid_args=grid_args,
        scalar_kwargs=scalar_kwargs,
        summary=summary,
        memory=memory,
        producers=producers,
        block_flags=_regime_block_flags,
        law=law,
        feasibility=_every_cell_feasible,
        regime_order=regime_order,
        active_regimes_next_period=active_regimes_next_period,
    )
    regime_transition_probs, point = _evaluate_regime_probability_law(
        func=law,
        grid_args=grid_args,
        scalar_kwargs=scalar_kwargs,
        memory=memory,
    )
    try:
        return _check_and_release_regime_probability(
            regime_transition_probs=regime_transition_probs,
            regime_order=regime_order,
            active_regimes_next_period=active_regimes_next_period,
            regime_name=regime_name,
            age=ages.values[period],  # noqa: PD011
            next_age=ages.values[period + 1],  # noqa: PD011
            period=period,
            state_action_values=point,
            n_cells=n_cells,
            summary=summary,
            memory=memory,
        )
    except InvalidRegimeTransitionProbabilitiesError:
        phase = regime.simulation if realized else regime.solution
        if not phase.constraints:
            raise
    # Outside the handler, whose exception holds the probabilities it refused.
    del regime_transition_probs, point
    return _validate_regime_law_on_feasible_rows(
        producers=producers,
        law=law,
        phase=phase,
        available_grids=frozendict(available_grids),
        # The feasibility pools are not partialled over fixed params, while
        # `regime_params` holds only the free ones: bind both.
        regime_params=frozendict({**regime.resolved_fixed_params, **regime_params}),
        scalar_kwargs=frozendict(period_kwargs),
        regime_order=regime_order,
        active_regimes_next_period=active_regimes_next_period,
        regime_name=regime_name,
        period=period,
        ages=ages,
        memory=memory,
    )


def _validate_regime_law_on_feasible_rows(
    *,
    law: Callable[..., frozendict[RegimeName, FloatND]],
    phase: SolutionPhase | SimulationPhase,
    available_grids: frozendict[StateOrActionName, FloatND | IntND],
    regime_params: FlatRegimeParams,
    scalar_kwargs: EconFunctionKwargs,
    regime_order: tuple[RegimeName, ...],
    active_regimes_next_period: tuple[RegimeName, ...],
    regime_name: RegimeName,
    period: int,
    ages: TimeAxis,
    memory: SimulationMemory | None,
    producers: ProfiledSimulationOperations | None,
) -> SimulationMemory | None:
    """Validate a regime law on the rows where the regime's constraints hold.

    The constraints and the functions they read are the phase's own at
    `period`, so an age-specialized feasibility predicate masks the rows of the
    law's age. The law and the conjunction of those constraints are evaluated on one
    Cartesian grid over the variables either reads, so a row is counted exactly
    when its state-action combination is economically feasible.

    Returns:
        The next memory, `None` for an unbudgeted call.
    """
    regime_transition_probs, feasible, point, n_cells = _evaluate_on_feasible_rows(
        producers=producers,
        regime_order=regime_order,
        active_regimes_next_period=active_regimes_next_period,
        law=law,
        phase=phase,
        period=period,
        grids=available_grids,
        scalar_kwargs=frozendict({**regime_params, **scalar_kwargs}),
        memory=memory,
    )
    memory = _set_transition_outputs(
        memory=memory, outputs=(regime_transition_probs, feasible, point)
    )
    memory = _validate_regime_transition_probs(
        regime_transition_probs=frozendict(regime_transition_probs),
        regime_order=regime_order,
        active_regimes_next_period=active_regimes_next_period,
        regime_name=regime_name,
        age=ages.values[period],  # noqa: PD011
        next_age=ages.values[period + 1],  # noqa: PD011
        period=period,
        state_action_values=point,
        n_cells=n_cells,
        memory=memory,
        rows=feasible,
    )
    return _set_transition_outputs(memory=memory, outputs=())


def _state_action_space_for_period(
    *, regime: Regime, base: StateActionSpace, period: int
) -> StateActionSpace:
    """Overlay the period's nodes of each age-specialized state on `base`."""
    axes = regime.solution.period_state_axes
    period_states = None if axes is None else axes.get(period)
    if not period_states:
        return base
    return base.replace(states=frozendict(dict(base.states) | dict(period_states)))


def landing_state_axes(
    *, regime: Regime, ages: TimeAxis, step: int
) -> frozendict[StateOrActionName, Float1D]:
    """Nodes of `regime`'s age-specialized states where an edge from `step` lands.

    Empty for a regime without such a state, whose grid is the same in every period.

    Raises:
        ExecutionPlanningError: The regime has such states, but no nodes at the
            step at which it decides next.
    """
    axes = regime.solution.period_state_axes
    if axes is None:
        return frozendict()
    landing = landing_step(ages=ages, step=step, target=regime.name)
    if landing not in axes:
        states = sorted({name for nodes in axes.values() for name in nodes})
        raise ExecutionPlanningError(
            f"The grids of states {states} of regime {regime.name!r} depend on the "
            f"period, but there are no nodes for period "
            f"{period_of_step(ages=ages, step=landing)}, in which the regime decides "
            "next."
        )
    return axes[landing]


def _evaluate_feasible_rows(
    *,
    law: Callable[..., _FeasibleRowsLawOutput],
    feasibility: Callable[..., BoolND],
    grid_names: tuple[StateOrActionName, ...],
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    memory: SimulationMemory | None,
) -> tuple[
    _FeasibleRowsLawOutput,
    Bool1D,
    frozendict[StateOrActionName, FloatND | IntND],
]:
    """Admit one regime law and the regime's feasibility on one shared grid."""
    function = partial(
        _feasible_rows_law,
        grid_names=grid_names,
        law=law,
        feasibility=feasibility,
    )
    arguments = frozendict({"grid_args": grid_args, "scalar_kwargs": scalar_kwargs})
    produced = (
        function(grid_args=grid_args, scalar_kwargs=scalar_kwargs)
        if memory is None
        else _evaluate_admitted_transition_producer(
            function=function, arguments=arguments, memory=memory
        )
    )
    probabilities, feasible, point = produced
    return probabilities, jnp.atleast_1d(feasible), point


def _feasible_rows_law(
    *,
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    grid_names: tuple[StateOrActionName, ...],
    law: Callable[..., _FeasibleRowsLawOutput],
    feasibility: Callable[..., BoolND],
) -> _FeasibleRowsOutput:
    """Evaluate a regime law and feasibility at every point of one Cartesian grid."""
    point_call = _GridPointCall(
        names=grid_names,
        scalar_kwargs=scalar_kwargs,
        func=_LawAndFeasibility(law=law, feasibility=feasibility),
    )
    if not grid_names:
        probabilities, feasible = point_call()
        # A constant law may return its code as a Python `int`.
        return (
            frozendict(
                {name: jnp.asarray(value) for name, value in probabilities.items()}
            ),
            jnp.asarray(feasible),
            frozendict(),
        )
    mesh = jnp.meshgrid(*(grid_args[name] for name in grid_names), indexing="ij")
    flat_arrays = tuple(array.ravel() for array in mesh)
    probabilities, feasible = jax.vmap(point_call)(*flat_arrays)
    return (
        probabilities,
        feasible,
        frozendict(zip(grid_names, flat_arrays, strict=True)),
    )


def _evaluate_regime_probability_law(
    *,
    func: Callable[..., frozendict[RegimeName, FloatND]],
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    memory: SimulationMemory | None,
) -> tuple[
    frozendict[RegimeName, FloatND],
    frozendict[StateOrActionName, FloatND | IntND],
]:
    """Admit one regime-law mapping and its diagnostic grid coordinates."""
    function = partial(
        _regime_probability_law,
        grid_names=tuple(
            name for name in inspect.signature(func).parameters if name in grid_args
        ),
        func=func,
    )
    arguments = frozendict({"grid_args": grid_args, "scalar_kwargs": scalar_kwargs})
    produced = (
        function(grid_args=grid_args, scalar_kwargs=scalar_kwargs)
        if memory is None
        else _evaluate_admitted_transition_producer(
            function=function,
            arguments=arguments,
            memory=memory,
        )
    )
    probabilities, point = produced
    return frozendict(probabilities), frozendict(point)


def _regime_probability_law(
    *,
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    grid_names: tuple[StateOrActionName, ...],
    func: Callable[..., frozendict[RegimeName, FloatND]],
) -> _RegimeProbabilityOutput:
    """Evaluate one regime law and retain its Cartesian diagnostic coordinates."""
    if not grid_names:
        return func(**scalar_kwargs), frozendict()
    mesh = jnp.meshgrid(*(grid_args[name] for name in grid_names), indexing="ij")
    flat_arrays = tuple(array.ravel() for array in mesh)
    probabilities = jax.vmap(
        _GridPointCall(names=grid_names, scalar_kwargs=scalar_kwargs, func=func)
    )(*flat_arrays)
    return probabilities, frozendict(zip(grid_names, flat_arrays, strict=True))


def _check_and_release_regime_probability(
    *,
    regime_transition_probs: frozendict[RegimeName, FloatND],
    regime_order: tuple[RegimeName, ...],
    active_regimes_next_period: tuple[RegimeName, ...],
    regime_name: RegimeName,
    age: float | ScalarInt | ScalarFloat,
    next_age: float | ScalarInt | ScalarFloat,
    period: int,
    state_action_values: frozendict[StateOrActionName, FloatND | IntND],
    n_cells: int,
    summary: _ValidationSummary | None,
    memory: SimulationMemory | None,
) -> SimulationMemory | None:
    """Own completed regime-law outputs through their admitted validation.

    Returns:
        The next memory, the outputs released.

    """
    memory = _set_transition_outputs(
        memory=memory, outputs=(regime_transition_probs, state_action_values)
    )
    memory = _validate_regime_transition_probs(
        regime_transition_probs=regime_transition_probs,
        regime_order=regime_order,
        active_regimes_next_period=active_regimes_next_period,
        regime_name=regime_name,
        age=age,
        next_age=next_age,
        period=period,
        state_action_values=state_action_values,
        n_cells=n_cells,
        summary=summary,
        memory=memory,
    )
    return _set_transition_outputs(memory=memory, outputs=())


def _validate_regime_transition_probs(
    *,
    regime_transition_probs: frozendict[RegimeName, FloatND],
    regime_order: tuple[RegimeName, ...],
    active_regimes_next_period: tuple[RegimeName, ...],
    regime_name: RegimeName,
    age: float | ScalarInt | ScalarFloat,
    next_age: float | ScalarInt | ScalarFloat | None,
    period: int | None = None,
    state_action_values: frozendict[StateOrActionName, FloatND | IntND] | None = None,
    n_cells: int | None = None,
    summary: _ValidationSummary | None = None,
    memory: SimulationMemory | None = None,
    rows: Bool1D | None = None,
) -> SimulationMemory | None:
    """Validate regime transition probabilities.

    Check that probabilities are finite, sum to 1 across all regimes, and that
    inactive regimes have zero probability. `rows` restricts the check to the
    rows it marks; `None` checks every row.

    Args:
        regime_transition_probs: Immutable mapping of regime names to probability
            arrays.
        regime_order: All possible targets in regime ID order.
        active_regimes_next_period: Tuple of regime names active in the next period.
        regime_name: Name of the source regime (for error messages).
        age: Current age (for error messages).
        next_age: Next age (for error messages), or `None` if unknown.
        period: Optional source-period index for graph diagnostics.
        state_action_values: Optional immutable mapping of state/action names to arrays,
            included in error messages to help diagnose which inputs cause violations.
        n_cells: Number of cells the law has, if the arrays may hold one block of them.

    Returns:
        The memory holding the reduced flags, `None` for an unbudgeted call.

    Raises:
        InvalidRegimeTransitionProbabilitiesError: If probabilities are non-finite,
            outside [0, 1], don't sum to 1, or assign positive probability to a
            regime outside the declared targets.

    """
    names = tuple(name for name in regime_order if name in regime_transition_probs)
    flag_arguments: dict[str, ArrayTree] = {
        "probabilities": values_in_order(mapping=regime_transition_probs, names=names)
    }
    if rows is not None:
        flag_arguments["rows"] = rows
    static_arguments = frozendict(
        {
            "inactive_indices": regime_probability_inactive_indices(
                names=names, active_regimes_next_period=active_regimes_next_period
            )
        }
    )
    if summary is not None:
        return summary.append(
            function=regime_probability_flags,
            arguments=frozendict(flag_arguments),
            memory=memory,
            static_arguments=static_arguments,
        )
    if memory is None:
        flags = regime_probability_flags(**flag_arguments, **static_arguments)
    else:
        flags, memory = run_simulation_operation(
            memory=memory,
            function=regime_probability_flags,
            arguments=frozendict(flag_arguments),
            static_arguments=static_arguments,
        )
    nonfinite, outside_bounds, invalid_mass, *inactive_flags = np.asarray(
        flags
    ).tolist()
    if not (nonfinite or outside_bounds or invalid_mass or any(inactive_flags)):
        return memory

    # Formatting a device-held age is a host read, so it waits for a violation.
    span = (
        f"after age {format_age(age)}"
        if next_age is None
        else f"between ages {format_age(age)} and {format_age(next_age)}"
    )
    inactive = tuple(names[index] for index in static_arguments["inactive_indices"])
    if nonfinite:
        raise InvalidRegimeTransitionProbabilitiesError(
            f"Non-finite values in regime transition probabilities from "
            f"'{regime_name}' {span}. Check the law of '{regime_name}' in "
            "`Model(edges=...)`."
        )

    if outside_bounds:
        raise InvalidRegimeTransitionProbabilitiesError(
            f"Regime transition probabilities from '{regime_name}' {span} contain "
            f"values outside [0, 1]. Check the law of '{regime_name}' in "
            "`Model(edges=...)`."
        )

    if invalid_mass:
        sum_all = jnp.sum(
            jnp.stack(tuple(regime_transition_probs[name] for name in names)), axis=0
        )
        detail = _format_sum_violation(
            sum_all=sum_all,
            state_action_values=state_action_values,
            n_cells=n_cells,
        )
        mass_detail = (
            f"Regime transition probabilities from '{regime_name}' {span} do not "
            f"sum to 1.0. {detail}"
        )
        error = InvalidRegimeTransitionProbabilitiesError(
            f"{mass_detail}\nCheck the law of '{regime_name}' in `Model(edges=...)`."
        )
        # Lets the model name graph edges whose missing cells explain the mass.
        error.unit_mass_violation = (regime_name, period)  # ty: ignore[missing-attribute]
        error.mass_detail = mass_detail  # ty: ignore[missing-attribute]
        try:
            raise error
        finally:
            # The error refers to this frame, so a name here would keep the
            # probabilities alive after the caller has handled it.
            del error

    for r, has_mass in zip(inactive, inactive_flags, strict=True):
        if has_mass:
            period_detail = "" if period is None else f" in period {period}"
            error = InvalidRegimeTransitionProbabilitiesError(
                f"Regime '{r}' is outside the declared targets of '{regime_name}' "
                f"at age {format_age(age)} but has positive "
                f"transition probability from '{regime_name}' "
                f"{span}{period_detail}. Its mass is not represented in the "
                f"continuation, so what the remaining targets carry is less than "
                f"unit mass and the solve returns NaN rather than a value that "
                f"does not depend on '{r}' at all. Either declare '{r}' as a target "
                f"at that age or give it probability 0 there."
            )
            # Lets the model name the graph edge whose absence strands the mass.
            error.unit_mass_violation = (regime_name, period)  # ty: ignore[missing-attribute]
            error.mass_detail = (  # ty: ignore[missing-attribute]
                f"Regime transition probabilities from '{regime_name}' {span} put "
                f"positive mass on '{r}', which is not a target at age "
                f"{format_age(age)}."
            )
            error.outside_target = r  # ty: ignore[missing-attribute]
            try:
                raise error
            finally:
                del error  # As above.
    return memory


def validate_realized_regime_transition_probs(
    *,
    regime_transition_probs: frozendict[RegimeName, FloatND],
    rows: Bool1D,
    regime_order: tuple[RegimeName, ...],
    active_regimes_next_period: tuple[RegimeName, ...],
    regime_name: RegimeName,
    age: float | ScalarInt | ScalarFloat,
    period: int,
    memory: SimulationMemory | None,
) -> SimulationMemory | None:
    """Validate an actual regime law on the agents it moves, at every log level.

    Runs on the full output of the law, before any projection onto the
    retained targets and before the draw, over exactly the `rows` of agents
    standing in the source regime. Every predicate of the grid validation
    applies: finite values, values in [0, 1], unit mass and zero mass outside
    the declared targets.

    Returns:
        The memory holding the reduced flags, `None` for an unbudgeted call.

    Raises:
        InvalidRegimeTransitionProbabilitiesError: On the first violated predicate.

    """
    return _validate_regime_transition_probs(
        regime_transition_probs=regime_transition_probs,
        regime_order=regime_order,
        active_regimes_next_period=active_regimes_next_period,
        regime_name=regime_name,
        age=age,
        next_age=None,
        period=period,
        memory=memory,
        rows=rows,
    )


def _format_sum_violation(
    *,
    sum_all: FloatND,
    state_action_values: frozendict[StateOrActionName, FloatND | IntND] | None = None,
    n_cells: int | None = None,
) -> str:
    """Format a human-readable description of probability sum violations.

    Args:
        sum_all: Array of probability sums (per-agent).
        state_action_values: Optional immutable mapping of state/action names to arrays,
            included in the output to show which inputs cause violations.
        n_cells: Number of cells the law has, if `sum_all` may hold one block of them.

    Returns:
        Formatted string describing which sums violate the sum-to-1 constraint.

    """
    sum_all = jnp.atleast_1d(sum_all)
    if state_action_values is not None:
        state_action_values = frozendict(
            {name: jnp.atleast_1d(arr) for name, arr in state_action_values.items()}
        )
    failing_mask = _unit_mass_violations(sum_all)
    failing_indices = jnp.where(failing_mask)[0].astype(jnp.int32)
    failing_sums = sum_all[failing_mask]
    n_failing = int(failing_indices.shape[0])
    n_show = min(n_failing, 5)
    # The agent column holds integer row indices; every other column floats.
    data: dict[str, list[int] | list[float]] = {
        "agent": failing_indices[:n_show].tolist(),
    }
    if state_action_values is not None:
        for name, arr in state_action_values.items():
            data[name] = [float(arr[i]) for i in failing_indices[:n_show]]
    data["sum"] = failing_sums[:n_show].tolist()
    df = pd.DataFrame(data)
    n_rows = sum_all.shape[0]
    block = (
        f" These rows are the first failing block of the law's {n_cells} cells."
        if n_cells is not None and n_cells > n_rows
        else ""
    )
    return (
        f"{n_failing} of {n_rows} probability vectors do not sum to 1.0.{block}\n"
        f"First failing entries:\n{df.to_string(index=False)}"
    )


def validate_state_transitions_all_periods(  # noqa: C901
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    ages: TimeAxis,
    logger: logging.Logger,
    summary: _ValidationSummary | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    memory: SimulationMemory | None = None,
    producers: ProfiledSimulationOperations | None = None,
) -> SimulationMemory | None:
    """Validate every `StochasticTransition` state transition before solve.

    For each non-terminal active period of each active regime, iterate the
    regime's `stochastic_state_transitions` and evaluate each
    `StochasticTransition` function on the Cartesian product of its accepted
    grid variables. Check:

    - The output's last-axis size matches the state's outcome count.
    - All values lie in [0, 1].
    - Rows along the last axis sum to 1.

    Fast-exits when no regime in the model has any stochastic state
    transitions, so models without `StochasticTransition` states pay no cost.

    Args:
        regimes: Immutable mapping of regime names to canonical regimes.
        flat_params: Immutable mapping of regime names to flat parameter
            mappings.
        ages: Age grid for the model.
        logger: Logger carrying the explicit runtime-check policy. Disabled
            checks return immediately; enabled checks raise.

    Returns:
        The next memory, `None` for an unbudgeted call. A warned failure drops
        what its check charged.

    Raises:
        InvalidStateTransitionProbabilitiesError: If a `StochasticTransition`
            function returns the wrong outcome-axis size, values outside
            [0, 1], or rows that don't sum to 1, and the logger implies raise
            mode.

    """
    if not validation_enabled(logger):
        return memory
    if not any(r.stochastic_state_transitions for r in regimes.values()):
        return memory

    for step in range(step_count(ages) - 1):
        for regime_name in by_position(
            items=regimes, position=lambda key: regimes[key].regime_id
        ):
            regime = regimes[regime_name]
            if step not in regime.active_periods:
                continue
            if regime.terminal:
                continue
            if not regime.stochastic_state_transitions:
                continue

            state_action_space, memory = _base_state_action_space(
                regime=regime,
                params=regime_kernel_params(
                    flat_params=flat_params, regime_name=regime_name
                ),
                summary=summary,
                process_grid_resolver=process_grid_resolver,
                memory=memory,
            )
            state_action_space = _state_action_space_for_period(
                regime=regime, base=state_action_space, period=step
            )
            age = ages.values[step]  # noqa: PD011
            # The regime functions a law may read are evaluated as the solve
            # does: not partialled over fixed params, so bind both.
            function_params = frozendict(
                {
                    **regime.resolved_fixed_params,
                    **regime_kernel_params(
                        flat_params=flat_params, regime_name=regime_name
                    ),
                }
            )
            transitions = regime.stochastic_state_transitions
            for transition_name in in_message_order(transitions):
                transition = transitions[transition_name]
                # Each demanded phase supplies its own functions and grids, and
                # the law labelled with the phase its diagnostics name.
                for phase_law, functions, extra_grids in _demanded_phase_contexts(
                    transition=transition,
                    regime=regime,
                    period=step,
                    state_action_space=state_action_space,
                ):
                    try:
                        memory = _validate_state_transition_single(
                            producers=producers,
                            transition=phase_law,
                            regime_params=_params_callable_for_state_transition(
                                regime=regime,
                                flat_params_for_regime=regime_kernel_params(
                                    flat_params=flat_params, regime_name=regime_name
                                ),
                                transition=transition,
                            ),
                            state_action_space=state_action_space,
                            regime_name=regime_name,
                            age=age,
                            period=step,
                            logger=logger,
                            summary=summary,
                            memory=memory,
                            functions=functions,
                            function_params=function_params,
                            extra_grids=extra_grids,
                        )
                    except InvalidStateTransitionProbabilitiesError as error:
                        if summary is not None:
                            raise _SerialValidationRequired from error
                        raise_or_warn(logger=logger, error=error)
    return memory


def validate_discrete_state_laws_all_periods(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    ages: TimeAxis,
    logger: logging.Logger,
    summary: _ValidationSummary | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    memory: SimulationMemory | None = None,
    producers: ProfiledSimulationOperations | None = None,
) -> SimulationMemory | None:
    """Validate that every deterministic law of a discrete state stays on its grid.

    For each active non-terminal period of each regime and each phase, evaluate
    every deterministic `next_<state>` law whose target state is discrete,
    together with the regime's feasibility, on the Cartesian product of the
    variables either reads. A feasible cell whose code lies outside `0..n-1`
    of the target grid raises: a value on no node of a value grid, or a code
    off a category grid. Infeasible cells never count, since the solve masks
    them before any maximum, and neither do cells whose regime transition gives
    the law's target no probability, since nothing reads the law there.

    Feasibility here is the ordinary constraints. A gate that reads a value
    cannot exclude a cell whose code is off the grid, since that code has no
    value; a value-free restriction belongs among the ordinary constraints.

    Returns:
        The next memory, `None` for an unbudgeted call. A warned failure drops
        what its check charged.

    Raises:
        InvalidStateTransitionError: At the first feasible cell a law leaves its
            grid, naming the regime, period, law, target and cell.

    """
    if not validation_enabled(logger):
        return memory
    if not any(
        isinstance(grid, DiscreteGrid)
        for regime in regimes.values()
        for phase in (regime.solution, regime.simulation)
        for name, grid in phase.grids.items()
        if name in phase.state_names
    ):
        return memory
    for step in range(step_count(ages) - 1):
        for regime_name in by_position(
            items=regimes, position=lambda key: regimes[key].regime_id
        ):
            regime = regimes[regime_name]
            if regime.terminal or step not in regime.active_periods:
                continue
            regime_params = regime_kernel_params(
                flat_params=flat_params, regime_name=regime_name
            )
            base, memory = _base_state_action_space(
                regime=regime,
                params=regime_params,
                summary=summary,
                process_grid_resolver=process_grid_resolver,
                memory=memory,
            )
            state_action_space = _state_action_space_for_period(
                regime=regime, base=base, period=step
            )
            try:
                memory = _validate_discrete_state_laws(
                    regimes=regimes,
                    regime_name=regime_name,
                    period=step,
                    ages=ages,
                    age=ages.values[step],  # noqa: PD011
                    state_action_space=state_action_space,
                    params=frozendict(
                        {**regime.resolved_fixed_params, **regime_params}
                    ),
                    memory=memory,
                    producers=producers,
                )
            except InvalidStateTransitionError as error:
                if summary is not None:
                    raise _SerialValidationRequired from error
                raise_or_warn(logger=logger, error=error)
    return memory


def _validate_discrete_state_laws(  # noqa: C901
    *,
    regimes: frozendict[RegimeName, Regime],
    regime_name: RegimeName,
    period: int,
    ages: TimeAxis,
    age: float | ScalarInt | ScalarFloat,
    state_action_space: StateActionSpace,
    params: FlatRegimeParams,
    memory: SimulationMemory | None,
    producers: ProfiledSimulationOperations | None = None,
) -> SimulationMemory | None:
    """Check one regime's deterministic discrete laws at one period, each phase.

    The laws to each target are composed as the solve composes them, through the
    regime functions and through each other. A lottery over a state's own codes is
    an input here, swept over its target grid. A joint transition's draw takes each
    event of its declared support, so its outputs are checked at every node, also
    one the lottery gives no mass.

    The laws are first evaluated on the grid of the variables they read alone. Only
    when some code leaves its grid there are they evaluated again together with the
    feasibility, on the larger grid of everything either reads, to tell whether a
    feasible cell is affected.

    Returns:
        The next memory, `None` for an unbudgeted call.
    """
    regime = regimes[regime_name]
    for side, phase in (("solve", regime.solution), ("simulate", regime.simulation)):
        if period not in phase.feasibility_pools_by_period:
            continue
        # A simulation phase without an actual law of its own uses the solve
        # law.
        regime_law = (
            regime.solution.validation_regime_transition_probs
            if phase.validation_regime_transition_probs is None
            else phase.validation_regime_transition_probs
        )
        functions, _ = phase.feasibility_pools_by_period[period]
        grids = {
            **state_action_space.states,
            **_phase_extra_grids(regime=regime, phase=side),
            **state_action_space.actions,
        }
        for target in phase.reachability.targets(step=period, source=regime_name):
            # A carried state has a simulation grid but no solve axis, so each
            # side reads its target's grids from the same phase.
            target_phase = (
                regimes[target].simulation
                if side == "simulate"
                else regimes[target].solution
            )
            transitions = phase.transitions.get(target, frozendict({}))
            plan = phase.transition_plans.get(target)
            lottery_order = () if plan is None else plan.lottery_order
            lotteries = (
                ()
                if plan is None
                else unique_in_order(
                    tuple(
                        name
                        for lottery_name in plan.lottery_order
                        for name in (
                            lottery_name,
                            plan.lotteries[lottery_name].support_provider_name,
                        )
                        if name is not None
                    )
                )
            )
            draws = (
                {}
                if plan is None
                else {
                    name: lottery
                    for name, lottery in plan.lotteries.items()
                    if lottery.support_provider_name is not None
                }
            )
            # The canonical plan decides which lotteries are swept over their
            # target's codes; the legacy names, which also list a draw that has a
            # support of its own, apply only to a target without a plan.
            stochastic = (
                {
                    name
                    for name in transitions
                    if name in regime.stochastic_state_transitions
                    or f"{name}__{target}" in regime.stochastic_state_transitions
                }
                if plan is None
                else {
                    name
                    for name in transitions
                    if name in plan.lotteries and name not in draws
                }
            )
            excluded = (
                lotteries
                if plan is not None
                else tuple(
                    f"next_{state}"
                    for state in target_phase.state_names
                    if f"next_{state}" in stochastic
                )
            )
            target_grids = {
                name: grid
                for name in transitions
                if name.startswith("next_")
                and name not in stochastic
                and name.removeprefix("next_") in target_phase.state_names
                and isinstance(
                    grid := target_phase.grids.get(name.removeprefix("next_")),
                    DiscreteGrid,
                )
            }
            if not target_grids:
                continue
            target_names = tuple(
                f"next_{state}"
                for state in target_phase.state_names
                if f"next_{state}" in target_grids
            )
            laws = get_next_state_function_for_solution(
                transitions=frozendict(
                    {
                        k: v
                        for k, v in transitions.items()
                        if k not in stochastic and k not in lotteries
                    }
                ),
                functions=functions,
                targets=target_names,
            )
            law_grids = {
                **grids,
                **{
                    name: target_phase.grids[name.removeprefix("next_")].to_jax()
                    for name in stochastic
                },
            }
            scalar_kwargs = frozendict(
                {**params, "period": jnp.int32(period), "age": age}
            )
            read = frozenset(inspect.signature(laws).parameters)
            supports = {
                name: _support_events(
                    # `draws` keeps only lotteries that name a support provider.
                    func=transitions[
                        cast("TransitionFunctionName", lottery.support_provider_name)
                    ],
                    scalar_kwargs=scalar_kwargs,
                )
                for name, lottery in draws.items()
                if name in read
            }
            if any(events is None for events in supports.values()):
                # The joint-transition check reports a support it cannot bind.
                continue
            if supports:
                laws = _AtSupportEvents(
                    law=laws,
                    supports=_support_structures(
                        supports=frozendict(supports), lottery_order=lottery_order
                    ),
                )
                for name, events in supports.items():
                    leaves = jax.tree_util.tree_leaves(events)
                    law_grids[f"__node_{name}"] = jnp.arange(
                        draws[name].support_signature.size, dtype=jnp.int32
                    )
                    scalar_kwargs |= {
                        f"__support_{name}_{index}": leaf
                        for index, leaf in enumerate(leaves)
                    }
            # Report source axes first, then any additional law coordinates.
            # Each law below evaluates only its own actual DAG dependencies.
            all_law_names = frozenset(inspect.signature(laws).parameters)
            if any(
                axis.shape[0] == 0
                for key, axis in law_grids.items()
                if key in all_law_names
            ):
                continue
            owner = memory.producers if memory is not None else producers
            feasibility = _discrete_law_feasibility(
                phase=phase,
                period=period,
                regime_law=regime_law,
                target=target,
                owner=owner,
            )
            diagnostic_names = tuple(
                name
                for name in unique_in_order(
                    (
                        *phase.state_names,
                        *phase.action_names,
                        *inspect.signature(laws).parameters,
                        *inspect.signature(feasibility).parameters,
                    )
                )
                if name in law_grids
                and (
                    name in all_law_names
                    or name in inspect.signature(feasibility).parameters
                )
            )
            for name in target_names:
                target_grid = target_grids[name]
                single = (
                    _build_single_discrete_law(
                        transitions=transitions,
                        functions=functions,
                        targets=(name,),
                        excluded=excluded,
                    )
                    if owner is None
                    else owner.built(
                        builder=_build_single_discrete_law,
                        **cast(
                            "dict[str, _BuilderInput]",
                            {
                                "transitions": transitions,
                                "functions": functions,
                                "targets": (name,),
                                "excluded": excluded,
                            },
                        ),
                    )
                )

                single_reads = frozenset(inspect.signature(single).parameters)
                draw_supports = _support_structures(
                    supports=frozendict(
                        {
                            draw: events
                            for draw, events in supports.items()
                            if draw in single_reads
                        }
                    ),
                    lottery_order=lottery_order,
                )
                if draw_supports:
                    single = (
                        _AtSupportEvents(law=single, supports=draw_supports)
                        if owner is None
                        else owner.built(
                            builder=_AtSupportEvents,
                            law=single,
                            supports=draw_supports,
                        )
                    )
                off_grid, memory = _consume_discrete_off_grid_flag(
                    memory=memory,
                    result=_find_discrete_law_off_grid(
                        law=single,
                        feasibility=_every_cell_feasible,
                        name=name,
                        target_size=len(target_grid.codes),
                        grids=frozendict(law_grids),
                        scalar_kwargs=scalar_kwargs,
                        memory=memory,
                        owner=owner,
                    ),
                )
                if not off_grid:
                    continue
                cell, memory = _consume_discrete_off_grid_cell(
                    memory=memory,
                    result=_find_discrete_law_off_grid(
                        law=single,
                        feasibility=feasibility,
                        name=name,
                        target_size=len(target_grid.codes),
                        grids=frozendict(law_grids),
                        scalar_kwargs=scalar_kwargs,
                        memory=memory,
                        owner=owner,
                    ),
                    diagnostic_names=diagnostic_names,
                    law_grids=frozendict(law_grids),
                    source_grids=phase.grids,
                )
                if cell is None:
                    continue
                _raise_off_grid_at_cell(
                    cell=cell,
                    target_grid=target_grid,
                    description=(
                        f"In regime '{regime_name}' at age {format_age(age)} "
                        f"({describe_step(ages=ages, step=period)}), "
                        f"the law '{name}' to regime '{target}'"
                    ),
                    value_dependent=regime.solution.counts_raise_landings,
                )
    return memory


def _consume_discrete_off_grid_cell(
    *,
    memory: SimulationMemory | None,
    result: tuple[BoolND, frozendict[str, FloatND | IntND]],
    diagnostic_names: tuple[StateOrActionName, ...],
    law_grids: frozendict[StateOrActionName, FloatND | IntND],
    source_grids: frozendict[StateOrActionName, Grid],
) -> tuple[frozendict[str, int | float | str] | None, SimulationMemory | None]:
    """Consume the wider witness without retaining device roots in the law loop.

    Returns:
        The labelled cell, `None` when no cell is off the grid, with the memory
        that released the witness.

    """
    memory = _set_transition_outputs(memory=memory, outputs=result)
    found, point = result
    if not bool(np.asarray(found)):
        return None, _set_transition_outputs(memory=memory, outputs=())
    # Restore irrelevant axes at their first occurrence in the old ij product.
    cell = frozendict(
        {
            key.removeprefix("__node_"): _cell_label(
                code=point[key] if key in point else law_grids[key][0],
                grid=source_grids.get(key.removeprefix("__node_")),
            )
            for key in diagnostic_names
        }
    )
    return cell, _set_transition_outputs(memory=memory, outputs=())


def _consume_discrete_off_grid_flag(
    *,
    memory: SimulationMemory | None,
    result: tuple[BoolND, frozendict[str, FloatND | IntND]],
) -> tuple[bool, SimulationMemory | None]:
    """Own and release the compact law-only witness before any wider producer.

    Returns:
        Whether a code is off the grid, with the memory that released the witness.

    """
    memory = _set_transition_outputs(memory=memory, outputs=result)
    off_grid = bool(np.asarray(result[0]))
    return off_grid, _set_transition_outputs(memory=memory, outputs=())


def _build_single_discrete_law(
    *,
    transitions: frozendict[TransitionFunctionName, TransitionFunction],
    functions: EconFunctionsMapping,
    targets: tuple[TransitionFunctionName, ...],
    excluded: tuple[str, ...],
) -> Callable[..., _FeasibleRowsLawOutput]:
    """Cache per-output composition against the original immutable phase pools."""
    return get_next_state_function_for_solution(
        transitions=frozendict(
            {key: value for key, value in transitions.items() if key not in excluded}
        ),
        functions=functions,
        targets=targets,
    )


def _discrete_law_feasibility(
    *,
    phase: SolutionPhase | SimulationPhase,
    period: int,
    regime_law: RegimeTransitionFunction | None,
    target: RegimeName,
    owner: ProfiledSimulationOperations | None,
) -> ConstraintFunction:
    """Bind the cells at which the law to `target` is consumed at this exact date.

    A cell counts when the phase's ordinary constraints admit it and
    `regime_law` gives `target` positive probability there; a law to a target
    the cell does not reach is never read.
    """
    functions, constraints = phase.feasibility_pools_by_period[period]
    inputs = {
        "functions": functions,
        "constraints": constraints,
        "constraint_order": phase.constraint_order,
        "regime_law": regime_law,
        "target": target,
    }
    return cast(
        "ConstraintFunction",
        _get_routed_feasibility(**inputs)
        if owner is None
        else owner.built(
            builder=_get_routed_feasibility,
            **cast("dict[str, _BuilderInput]", inputs),
        ),
    )


def _get_routed_feasibility(
    *,
    functions: EconFunctionsMapping,
    constraints: ConstraintFunctionsMapping,
    constraint_order: tuple[str, ...],
    regime_law: RegimeTransitionFunction | None,
    target: RegimeName,
) -> Callable[..., BoolND]:
    """Compose the ordinary constraints with the routing to `target`."""
    # Without bound specifications the conjunction is a plain boolean.
    feasibility = cast(
        "ConstraintFunction",
        _get_feasibility(
            functions=functions,
            constraints=constraints,
            constraint_order=constraint_order,
        ),
    )
    if regime_law is None:
        return feasibility
    return _RoutedFeasibility(
        feasibility=_NamedArgumentsCall(
            func=feasibility, names=frozenset(inspect.signature(feasibility).parameters)
        ),
        regime_law=_NamedArgumentsCall(
            func=regime_law, names=frozenset(inspect.signature(regime_law).parameters)
        ),
        target=target,
    )


def _find_discrete_law_off_grid(
    *,
    law: Callable[..., _FeasibleRowsLawOutput],
    feasibility: Callable[..., BoolND],
    name: str,
    target_size: int,
    grids: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: frozendict[ReferenceName, EconFunctionArg],
    memory: SimulationMemory | None,
    owner: ProfiledSimulationOperations | None,
) -> tuple[BoolND, frozendict[str, FloatND | IntND]]:
    """Reduce the complete actual read population to its first invalid cell."""
    reads = frozenset(inspect.signature(law).parameters) | frozenset(
        inspect.signature(feasibility).parameters
    )
    grid_args = {key: value for key, value in grids.items() if key in reads}
    grid_names = _grid_names_read(
        functions=(law, feasibility), grids=frozendict(grid_args)
    )
    arguments = frozendict(
        {
            "grid_args": frozendict(grid_args),
            "scalar_kwargs": frozendict(
                {key: value for key, value in scalar_kwargs.items() if key in reads}
            ),
        }
    )
    widths = (
        (_OFF_GRID_BLOCK_ROWS,)
        if memory is None
        else _off_grid_block_candidates(
            n_rows=prod(axis.shape[0] for axis in grid_args.values())
        )
    )

    def evaluate(width: int) -> tuple[BoolND, frozendict[str, FloatND | IntND]]:
        inputs = {
            "law": law,
            "feasibility": feasibility,
            "name": name,
            "grid_names": grid_names,
            "limits": (target_size, width),
        }
        function = (
            _build_discrete_off_grid_search(
                law=law,
                feasibility=feasibility,
                name=name,
                grid_names=grid_names,
                limits=(target_size, width),
            )
            if owner is None
            else owner.built(
                builder=_build_discrete_off_grid_search,
                **cast("dict[str, _BuilderInput]", inputs),
            )
        )
        return (
            function(**arguments)
            if memory is None
            else _evaluate_admitted_transition_producer(
                function=function, arguments=arguments, memory=memory
            )
        )

    # Only planning refusals retry, before an executable is dispatched.
    for width in widths[:-1]:
        with suppress(ExecutionPlanningError):
            return evaluate(width)
    return evaluate(widths[-1])


def _build_discrete_off_grid_search(
    *,
    law: Callable[..., _FeasibleRowsLawOutput],
    feasibility: Callable[..., BoolND],
    name: str,
    grid_names: tuple[StateOrActionName, ...],
    limits: tuple[int, int],
) -> Callable[..., tuple[BoolND, frozendict[str, FloatND | IntND]]]:
    """Retain one block traversal under the original model-owned producers."""
    return jax.jit(
        partial(
            _discrete_off_grid_search,
            law=_NamedArgumentsCall(
                func=law, names=frozenset(inspect.signature(law).parameters)
            ),
            feasibility=_NamedArgumentsCall(
                func=feasibility,
                names=frozenset(inspect.signature(feasibility).parameters),
            ),
            name=name,
            grid_names=grid_names,
            target_size=limits[0],
            block_rows=limits[1],
        )
    )


def _discrete_off_grid_search(  # noqa: C901
    *,
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    law: Callable[..., _FeasibleRowsLawOutput],
    feasibility: Callable[..., BoolND],
    name: str,
    grid_names: tuple[StateOrActionName, ...],
    target_size: int,
    block_rows: int,
) -> tuple[BoolND, frozendict[str, FloatND | IntND]]:
    """Visit every declared row with block-bounded scratch and scalar witnesses.

    The trailing-axis layout is the existing off-grid count layout. Complete
    traversal preserves all declared support events regardless of their mass.
    The witness consists of scalar coordinates, never a global int32 row id.
    """
    if block_rows < 1 or block_rows > np.iinfo(np.int32).max:
        raise ExecutionPlanningError("Discrete validation needs int32 block offsets.")
    axes = tuple(jnp.asarray(grid_args[key]) for key in grid_names)
    if any(axis.ndim != 1 for axis in axes):
        raise ValueError("Discrete validation grids must be one-dimensional.")

    def at_point(**kwargs: EconFunctionArg) -> BoolND:
        code = jnp.asarray(law(**kwargs)[name])
        return jnp.any(feasibility(**kwargs) & ((code < 0) | (code >= target_size)))

    point = _GridPointCall(names=grid_names, scalar_kwargs=scalar_kwargs, func=at_point)
    if not axes:
        return point(), frozendict()
    neutral = (
        jnp.zeros((), dtype=bool),
        frozendict(
            {
                key: jnp.zeros((), dtype=axis.dtype)
                for key, axis in zip(grid_names, axes, strict=True)
            }
        ),
    )
    if any(axis.shape[0] == 0 for axis in axes):
        return neutral
    split = _n_looped_axes(
        sizes=tuple(axis.shape[0] for axis in axes), block_rows=block_rows
    )
    outer, inner = axes[:split], axes[split:]
    outer_shape = tuple(axis.shape[0] for axis in outer)
    n_blocks = prod(outer_shape)
    if n_blocks > np.iinfo(np.int32).max:
        raise ExecutionPlanningError(
            "Discrete validation has more outer blocks than an int32 loop can address."
        )

    def scan_block(
        index: ScalarInt | int,
    ) -> tuple[BoolND, frozendict[str, FloatND | IntND]]:
        fixed = tuple(
            axis[position]
            for axis, position in zip(
                outer, jnp.unravel_index(index, outer_shape), strict=True
            )
        )
        if not inner:
            return point(*fixed), frozendict(zip(grid_names, fixed, strict=True))
        mesh = tuple(array.ravel() for array in jnp.meshgrid(*inner, indexing="ij"))
        invalid = jax.vmap(partial(point, *fixed))(*mesh)
        first = jnp.argmax(invalid).astype(jnp.int32)
        coordinates = (*fixed, *(array[first] for array in mesh))
        return jnp.any(invalid), frozendict(zip(grid_names, coordinates, strict=True))

    # keyword-only-exempt: library-callback=jax.lax.fori_loop
    def merge(
        index: ScalarInt | int,
        current: tuple[BoolND, frozendict[str, FloatND | IntND]],
    ) -> tuple[BoolND, frozendict[str, FloatND | IntND]]:
        found, coordinates = scan_block(index)
        take = ~current[0] & found
        return current[0] | found, frozendict(
            {
                key: jnp.where(take, coordinates[key], current[1][key])
                for key in grid_names
            }
        )

    if not outer:
        return scan_block(jnp.int32(0))
    return jax.lax.fori_loop(
        jnp.int32(0),
        jax.lax.optimization_barrier(jnp.int32(n_blocks)),
        merge,
        neutral,
    )


def _support_events(
    *,
    func: Callable[..., PytreeValue],
    scalar_kwargs: frozendict[str, EconFunctionArg],
) -> PytreeValue | None:
    """Evaluate a joint support, or `None` if it reads more than params and time."""
    names = inspect.signature(func).parameters
    if any(name not in scalar_kwargs for name in names):
        return None
    return func(**{name: scalar_kwargs[name] for name in names})


def _support_structures(
    *,
    supports: frozendict[str, PytreeValue],
    lottery_order: tuple[str, ...],
) -> tuple[tuple[str, jax.tree_util.PyTreeDef, int], ...]:
    """Return each draw's name, support tree structure and number of leaves."""
    return tuple(
        (
            name,
            jax.tree_util.tree_structure(supports[name]),
            len(jax.tree_util.tree_leaves(supports[name])),
        )
        for name in lottery_order
        if name in supports
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _AtSupportEvents:
    """Call a law with each joint draw set to the support event at its node.

    For each draw `d` the law reads, the call takes the node `__node_d` and the
    support leaves `__support_d_<i>`, and passes `d` as the event at that node.
    """

    law: Callable[..., _FeasibleRowsLawOutput] = field(repr=False)
    """The composed laws, reading each draw as an event."""
    supports: tuple[tuple[str, jax.tree_util.PyTreeDef, int], ...]
    """Each draw's name, support tree structure and number of leaves."""

    def __post_init__(self) -> None:
        drawn = tuple(name for name, _, _ in self.supports)
        _publish_signature(
            target=self,
            arg_names=(
                *(
                    name
                    for name in inspect.signature(self.law).parameters
                    if name not in drawn
                ),
                *(f"__node_{name}" for name in drawn),
                *(
                    f"__support_{name}_{index}"
                    for name, _, n_leaves in self.supports
                    for index in range(n_leaves)
                ),
            ),
            return_annotation=inspect.Signature.empty,
            name="laws_at_support_events",
        )

    @no_type_check
    def __call__(self, **kwargs: EconFunctionArg) -> _FeasibleRowsLawOutput:
        events = {
            name: jax.tree_util.tree_unflatten(
                tree,
                [
                    kwargs[f"__support_{name}_{index}"][kwargs[f"__node_{name}"]]
                    for index in range(n_leaves)
                ],
            )
            for name, tree, n_leaves in self.supports
        }
        names = inspect.signature(self.law).parameters
        return self.law(**{k: v for k, v in (kwargs | events).items() if k in names})


def _evaluate_on_feasible_rows(
    *,
    law: Callable[..., frozendict[RegimeName, FloatND]],
    regime_order: tuple[RegimeName, ...],
    active_regimes_next_period: tuple[RegimeName, ...],
    phase: SolutionPhase | SimulationPhase,
    period: int,
    grids: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: frozendict[ReferenceName, EconFunctionArg],
    memory: SimulationMemory | None,
    producers: ProfiledSimulationOperations | None,
) -> tuple[
    _FeasibleRowsLawOutput,
    Bool1D,
    frozendict[StateOrActionName, FloatND | IntND],
    int,
]:
    """Evaluate `law` and the phase's feasibility at `period` on one shared grid.

    The grid spans the variables either reads, so a row is counted exactly when
    its state-action combination is economically feasible.

    Returns:
        The probabilities, the feasible rows and the coordinates of the block to
        check, and the number of cells of the whole grid.
    """
    owner = producers if memory is None else memory.producers
    functions, constraints = phase.feasibility_pools_by_period[period]
    feasibility = (
        _get_feasibility(
            functions=functions,
            constraints=constraints,
            constraint_order=phase.constraint_order,
        )
        if owner is None
        else owner.built(
            builder=_get_feasibility,
            functions=functions,
            constraints=constraints,
            constraint_order=phase.constraint_order,
        )
    )
    feasibility = cast("ConstraintFunction", feasibility)
    law_names = frozenset(inspect.signature(law).parameters)
    feasibility_names = frozenset(inspect.signature(feasibility).parameters)
    read_names = law_names | feasibility_names
    grid_names = _grid_names_read(functions=(law, feasibility), grids=grids)
    grid_args = frozendict({k: v for k, v in grids.items() if k in read_names})
    law_kwargs = frozendict({k: v for k, v in scalar_kwargs.items() if k in read_names})
    block_args, _ = _narrow_to_one_block(
        grid_names=grid_names,
        grid_args=grid_args,
        scalar_kwargs=law_kwargs,
        summary=None,
        memory=memory,
        producers=producers,
        block_flags=_regime_block_flags,
        law=law,
        feasibility=feasibility,
        regime_order=regime_order,
        active_regimes_next_period=active_regimes_next_period,
    )
    evaluated = _evaluate_feasible_rows(
        law=_NamedArgumentsCall(func=law, names=law_names),
        feasibility=_NamedArgumentsCall(func=feasibility, names=feasibility_names),
        grid_names=grid_names,
        grid_args=block_args,
        scalar_kwargs=law_kwargs,
        memory=memory,
    )
    return *evaluated, _n_rows(grid_args)


def _grid_names_read(
    *,
    functions: tuple[Callable[..., PytreeValue], ...],
    grids: frozendict[StateOrActionName, FloatND | IntND],
) -> tuple[StateOrActionName, ...]:
    """The grid variables `functions` read, in the order of their signatures."""
    return unique_in_order(
        tuple(
            name
            for function in functions
            for name in inspect.signature(function).parameters
            if name in grids
        )
    )


def _raise_off_grid_at_cell(
    *,
    cell: frozendict[str, int | float | str],
    target_grid: DiscreteGrid,
    description: str,
    value_dependent: bool,
) -> None:
    """Keep the existing first-cell diagnostic for compact and array readers."""
    raise InvalidStateTransitionError(
        f"{description} leaves its grid at the feasible cell {_render_cell(cell)}. "
        + _off_grid_remedy(target_grid)
        + (
            " A gated edge cannot exclude that cell, since an off-grid code has no "
            "value to decide with. Declare the restriction that rules the cell out "
            "as an ordinary constraint (in `constraints`), or keep the law on its "
            "grid."
            if value_dependent
            else ""
        )
    )


def _render_cell(cell: frozendict[str, int | float | str]) -> str:
    """Render a cell as the message has always shown it, in a `dict`'s spelling."""
    return "{" + ", ".join(f"{name!r}: {label!r}" for name, label in cell.items()) + "}"


def _every_cell_feasible() -> BoolND:
    """Treat every cell as feasible, for a check that needs no constraint."""
    return jnp.ones((), dtype=bool)


def _off_grid_remedy(grid: DiscreteGrid) -> str:
    """Say what an off-grid result of a law means for the kind of grid it targets."""
    if grid.values is None:  # noqa: PD011
        return f"It returns a code outside 0..{len(grid.codes) - 1}."
    if isinstance(grid.values[0], int):  # noqa: PD011
        return f"It returns an integer that is no node of `values={grid.values}`."  # noqa: PD011
    return (
        f"It returns a value on no node of `values={grid.values}` "  # noqa: PD011
        f"within tolerance {grid.tolerance}. Return a node, snap with "
        "`grid.nearest(...)`, or declare a larger `tolerance`."
    )


def _cell_label(*, code: FloatND | IntND, grid: Grid | None) -> int | float | str:
    """Label one coordinate of a cell: a value grid's value, else the number."""
    if isinstance(grid, DiscreteGrid) and grid.values is not None:  # noqa: PD011
        return grid.values[int(code)]  # noqa: PD011
    if isinstance(grid, DiscreteGrid):
        return grid.categories[int(code)]
    return np.asarray(code).item()


def validate_joint_transitions_all_periods(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    ages: TimeAxis,
    logger: logging.Logger,
    summary: _ValidationSummary | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    memory: SimulationMemory | None = None,
    producers: ProfiledSimulationOperations | None = None,
) -> SimulationMemory | None:
    """Validate every transition-local lottery before solve or simulation.

    Returns:
        The next memory, `None` for an unbudgeted call.

    """
    if not validation_enabled(logger):
        return memory

    # A callable support is resolved only after params are bound, so its full
    # pytree signature cannot be checked during ``Regime`` construction.  Compare
    # every active period and both phases in this one preflight instead.  Values
    # may differ, but tree structure, event shapes, and dtypes are a static JIT/AOT
    # contract and must not depend on the period or on the phase (solve or simulate).
    support_schemas: _SupportSchemas = frozendict()
    owner = producers if memory is None else memory.producers

    for step in range(step_count(ages) - 1):
        period_int32 = jnp.int32(step)
        age = ages.values[step]  # noqa: PD011
        for regime_name in by_position(
            items=regimes, position=lambda key: regimes[key].regime_id
        ):
            regime = regimes[regime_name]
            if regime.terminal or step not in regime.active_periods:
                continue
            # The weight and support DAGs are built here, not partialled over
            # fixed params, while the kernel params hold only the free ones: bind
            # both.
            joint_params = frozendict(
                {
                    **regime.resolved_fixed_params,
                    **regime_kernel_params(
                        flat_params=flat_params, regime_name=regime_name
                    ),
                }
            )
            state_action_space, memory = _base_state_action_space(
                regime=regime,
                params=regime_kernel_params(
                    flat_params=flat_params, regime_name=regime_name
                ),
                summary=summary,
                process_grid_resolver=process_grid_resolver,
                memory=memory,
            )
            state_action_space = _state_action_space_for_period(
                regime=regime, base=state_action_space, period=step
            )
            # A carried state has no solve grid axis, so a simulate-phase law
            # reading one is not resolvable on the solution state-action space.
            # Sweep its simulate-phase domain alongside the solve grids instead.
            carried_only_grids = frozendict(
                {
                    name: regime.simulation.grids[name].to_jax()
                    for name in regime.simulation.state_names
                    if name in regime.simulation.carried_only_state_names
                }
            )
            for phase_name, phase in (
                ("solve", regime.solution),
                ("simulate", regime.simulation),
            ):
                targets = phase.reachability.targets(step=step, source=regime_name)
                functions = _phase_functions(
                    regime=regime, phase=phase_name, period=step
                )
                for target in targets:
                    plan = phase.transition_plans.get(target)
                    if plan is None:
                        continue
                    joint_laws = tuple(
                        (name, plan.lotteries[name])
                        for name in plan.lottery_order
                        if plan.lotteries[name].lifetime
                        is LotteryLifetime.TRANSITION_LOCAL
                    )
                    if not joint_laws:
                        continue
                    weight_inputs = {
                        "regime_name": target,
                        "functions": functions,
                        "transitions": phase.transitions[target],
                        "transition_plans": phase.transition_plans,
                    }
                    compute_weights = (
                        get_next_stochastic_weights_function(**weight_inputs)
                        if owner is None
                        else owner.built(
                            builder=get_next_stochastic_weights_function,
                            **weight_inputs,
                        )
                    )
                    evaluated = _evaluate_joint_weights(
                        func=compute_weights,
                        weight_names=tuple(
                            f"weight_{target}__{name}" for name, _ in joint_laws
                        ),
                        producers=producers,
                        state_action_space=state_action_space,
                        extra_grids=(
                            carried_only_grids
                            if phase_name == "simulate"
                            else _NO_EXTRA_GRIDS
                        ),
                        regime_params=joint_params,
                        period=period_int32,
                        age=age,
                        regime_name=regime_name,
                        phase_name=phase_name,
                        logger=logger,
                        summary=summary,
                        memory=memory,
                    )
                    if evaluated is None:
                        continue
                    weights, n_cells, memory = evaluated
                    try:
                        support_schemas, memory = _validate_joint_laws(
                            joint_laws=joint_laws,
                            transitions=phase.transitions[target],
                            weights=weights,
                            n_cells=n_cells,
                            regime_params=joint_params,
                            period=period_int32,
                            period_index=step,
                            age=age,
                            regime_name=regime_name,
                            phase_name=phase_name,
                            target=target,
                            logger=logger,
                            summary=summary,
                            support_schemas=support_schemas,
                            memory=memory,
                        )
                    finally:
                        del evaluated, weights
    return memory


def _set_transition_outputs(
    *, memory: SimulationMemory | None, outputs: PytreeValue
) -> SimulationMemory | None:
    """Expose every temporary mapping leaf to residency accounting.

    Returns:
        The memory charging `outputs` as the derived inputs.

    """
    if memory is None:
        return None
    return memory.with_derived(tree=_transition_owner_tree(outputs))


def _transition_owner_tree(tree: PytreeValue) -> PytreeValue:
    """Convert opaque mapping containers into ordinary JAX pytree nodes."""
    if isinstance(tree, Mapping):
        return frozendict(
            {key: _transition_owner_tree(value) for key, value in tree.items()}
        )
    if isinstance(tree, tuple):
        return tuple(_transition_owner_tree(value) for value in tree)
    return tree


def _validate_joint_laws(
    *,
    joint_laws: tuple[tuple[str, TransitionLotteryInfo], ...],
    transitions: frozendict[TransitionFunctionName, TransitionFunction],
    weights: frozendict[str, FloatND | IntND],
    n_cells: int | None,
    regime_params: FlatRegimeParams,
    period: ScalarInt,
    period_index: int,
    age: ScalarInt | ScalarFloat,
    regime_name: RegimeName,
    phase_name: str,
    target: RegimeName,
    logger: logging.Logger,
    summary: _ValidationSummary | None,
    support_schemas: _SupportSchemas,
    memory: SimulationMemory | None,
) -> tuple[_SupportSchemas, SimulationMemory | None]:
    """Validate one target's supports and weights while retaining their owners.

    Returns:
        `support_schemas` with the schema of each support met the first time,
        and the memory that released the weights.

    """
    memory = _set_transition_outputs(memory=memory, outputs=weights)
    for kernel_name, law in joint_laws:
        support_provider_name = law.support_provider_name
        if support_provider_name is None:
            raise RegimeInitializationError(
                f"Joint transition {kernel_name!r} has no support provider in "
                "its canonical plan."
            )
        support = _evaluate_joint_support(
            func=transitions[support_provider_name],
            regime_params=regime_params,
            period=period,
            age=age,
            kernel_name=kernel_name,
            regime_name=regime_name,
            phase_name=phase_name,
            target=target,
            logger=logger,
            summary=summary,
            memory=memory,
        )
        owned = weights if support is None else (weights, support)
        memory = _set_transition_outputs(memory=memory, outputs=owned)
        if support is not None:
            valid_support, memory = _validate_joint_support(
                support=support,
                support_size=law.support_signature.size,
                kernel_name=kernel_name,
                regime_name=regime_name,
                phase_name=phase_name,
                target=target,
                age=age,
                logger=logger,
                summary=summary,
                memory=memory,
            )
            if valid_support:
                support_schemas = _check_joint_support_schema(
                    support=support,
                    kernel_name=kernel_name,
                    regime_name=regime_name,
                    phase_name=phase_name,
                    target=target,
                    period=period_index,
                    logger=logger,
                    summary=summary,
                    support_schemas=support_schemas,
                )
        probs = weights[f"weight_{target}__{kernel_name}"]
        memory = _validate_joint_probabilities(
            probs=probs,
            support_size=law.support_signature.size,
            n_cells=n_cells,
            kernel_name=kernel_name,
            regime_name=regime_name,
            phase_name=phase_name,
            target=target,
            age=age,
            logger=logger,
            summary=summary,
            memory=memory,
        )
        memory = _set_transition_outputs(memory=memory, outputs=weights)
        del owned, support
    return support_schemas, _set_transition_outputs(memory=memory, outputs=())


def _check_joint_support_schema(
    *,
    support: PytreeValue,
    kernel_name: str,
    regime_name: RegimeName,
    phase_name: str,
    target: RegimeName,
    period: int,
    logger: logging.Logger,
    summary: _ValidationSummary | None,
    support_schemas: _SupportSchemas,
) -> _SupportSchemas:
    """Preserve one support's pytree, event shapes, dtypes, and phase identity.

    Returns:
        `support_schemas`, with this support's schema if it is the first one met.

    """
    leaves, tree = jax.tree_util.tree_flatten(support)
    leaf_schema = tuple((tuple(leaf.shape[1:]), str(leaf.dtype)) for leaf in leaves)
    signature_key = (regime_name, target, kernel_name)
    previous = support_schemas.get(signature_key)
    if previous is None:
        return support_schemas | {
            signature_key: (phase_name, period, tree, leaf_schema)
        }
    previous_phase, previous_period, previous_tree, previous_leaves = previous
    if tree == previous_tree and leaf_schema == previous_leaves:
        return support_schemas
    if summary is not None:
        raise _SerialValidationRequired
    changed_support = (
        f"Joint transition {kernel_name}.support changed its static pytree signature "
        f"between {previous_phase} period {previous_period} and {phase_name} period "
        f"{period} of regime {regime_name}, target {target}. Support values may "
        "differ, but pytree structure, leaf event shapes, and dtypes must remain "
        f"identical across periods and phases; got {previous_leaves} and "
        f"{leaf_schema}."
    )
    raise_or_warn(logger=logger, error=RegimeInitializationError(changed_support))
    return support_schemas


def _evaluate_joint_support(
    *,
    func: Callable[..., PytreeValue],
    regime_params: FlatRegimeParams,
    period: ScalarInt,
    age: ScalarInt | ScalarFloat,
    kernel_name: str,
    regime_name: RegimeName,
    phase_name: str,
    target: RegimeName,
    logger: logging.Logger,
    summary: _ValidationSummary | None = None,
    memory: SimulationMemory | None = None,
) -> PytreeValue | None:
    """Bind and admit one complete parameter-bound joint-support provider."""
    kwargs: dict[ReferenceName, EconFunctionArg] = {}
    for name in inspect.signature(func).parameters:
        if name == "period":
            kwargs[name] = period
        elif name == "age":
            kwargs[name] = age
        elif name in regime_params:
            kwargs[name] = regime_params[name]
        else:
            if summary is not None:
                raise _SerialValidationRequired
            raise_or_warn(
                logger=logger,
                error=RegimeInitializationError(
                    f"Joint transition {kernel_name}.support may read only period, "
                    f"age, and parameters; unbound argument {name} appears in the "
                    f"{phase_name} phase of regime {regime_name}, target {target}."
                ),
            )
            return None

    if memory is None:
        return func(**kwargs)
    return _evaluate_admitted_transition_producer(
        function=func,
        arguments=frozendict(kwargs),
        memory=memory,
    )


def _validate_joint_support(
    *,
    support: PytreeValue,
    support_size: int,
    kernel_name: str,
    regime_name: RegimeName,
    phase_name: str,
    target: RegimeName,
    age: ScalarInt | ScalarFloat,
    logger: logging.Logger,
    summary: _ValidationSummary | None,
    memory: SimulationMemory | None,
) -> tuple[bool, SimulationMemory | None]:
    """Validate one completed support while its full pytree remains owned.

    Returns:
        Whether the support is structurally valid, with the memory holding its
        reduced flags.

    """
    leaves, _ = jax.tree_util.tree_flatten(support)
    invalid_shapes = [
        getattr(leaf, "shape", None)
        for leaf in leaves
        if not hasattr(leaf, "shape") or not leaf.shape or leaf.shape[0] != support_size
    ]
    if not leaves or invalid_shapes:
        if summary is not None:
            raise _SerialValidationRequired
        raise_or_warn(
            logger=logger,
            error=RegimeInitializationError(
                f"Joint transition {kernel_name}.support must be a nonempty pytree "
                f"whose every leaf has leading axis support_size={support_size}; "
                f"invalid leaf shape(s): {invalid_shapes}."
            ),
        )
        # The caller compares static schemas only for structurally valid
        # supports. With checks disabled validation continues, so returning the invalid
        # pytree here would make the comparison itself dereference missing shapes.
        return False, memory

    if summary is not None:
        return True, summary.append(
            function=_support_finiteness_flags,
            arguments=frozendict({"leaves": tuple(leaves)}),
            memory=memory,
        )
    try:
        if memory is None:
            flags = _support_finiteness_flags(leaves=tuple(leaves))
        else:
            flags, memory = run_simulation_operation(
                memory=memory,
                function=_support_finiteness_flags,
                arguments=frozendict({"leaves": tuple(leaves)}),
            )
        has_nonfinite = bool(np.asarray(flags).any())
    except TypeError:
        has_nonfinite = True
    if has_nonfinite:
        raise_or_warn(
            logger=logger,
            error=RegimeInitializationError(
                f"Joint transition {kernel_name}.support contains nonfinite or "
                f"unsupported leaf values ({phase_name} phase of regime "
                f"{regime_name}, target {target}, age {format_age(age)})."
            ),
        )
    return True, memory


def _validate_joint_probabilities(
    *,
    probs: FloatND | IntND,
    support_size: int,
    n_cells: int | None,
    kernel_name: str,
    regime_name: RegimeName,
    phase_name: str,
    target: RegimeName,
    age: ScalarInt | ScalarFloat,
    logger: logging.Logger,
    summary: _ValidationSummary | None,
    memory: SimulationMemory | None,
) -> SimulationMemory | None:
    """Validate one completed joint weight array while its mapping stays owned.

    Returns:
        The memory holding the reduced flags, `None` for an unbudgeted call.

    """
    expected_shape = (support_size,) if n_cells is None else (n_cells, support_size)
    if probs.shape != expected_shape:
        if summary is not None:
            raise _SerialValidationRequired
        owes = (
            "reads no grid variable, so it owes exactly one probability vector"
            if n_cells is None
            else f"is evaluated over {n_cells} source cells"
        )
        raise_or_warn(
            logger=logger,
            error=InvalidStateTransitionProbabilitiesError(
                f"Joint transition {kernel_name}.probabilities returned shape "
                f"{probs.shape}; expected {expected_shape}. The function {owes}, and "
                f"support_size is {support_size} ({phase_name} phase of regime "
                f"{regime_name}, target {target}, age {format_age(age)}). "
                "An axis beyond those "
                "has no declared source variable, so no row of it can be attributed "
                "to a source cell."
            ),
        )
    if summary is not None:
        return summary.append(
            function=_joint_probability_flags,
            arguments=frozendict({"probabilities": probs}),
            memory=memory,
        )
    if memory is None:
        flags = _joint_probability_flags(probabilities=probs)
    else:
        flags, memory = run_simulation_operation(
            memory=memory,
            function=_joint_probability_flags,
            arguments=frozendict({"probabilities": probs}),
        )
    if np.asarray(flags).any():
        raise_or_warn(
            logger=logger,
            error=InvalidStateTransitionProbabilitiesError(
                f"Joint transition {kernel_name}.probabilities contains nonfinite or "
                "out-of-range values, or rows that do not sum to one "
                f"({phase_name} phase of regime {regime_name}, target {target}, "
                f"age {format_age(age)})."
            ),
        )
    return memory


def _evaluate_joint_weights(
    *,
    func: Callable[..., frozendict[str, FloatND | IntND]],
    weight_names: tuple[str, ...],
    state_action_space: StateActionSpace,
    extra_grids: frozendict[StateOrActionName, FloatND | IntND],
    regime_params: FlatRegimeParams,
    period: ScalarInt,
    age: ScalarInt | ScalarFloat,
    regime_name: RegimeName,
    phase_name: str,
    logger: logging.Logger,
    summary: _ValidationSummary | None = None,
    memory: SimulationMemory | None = None,
    producers: ProfiledSimulationOperations | None = None,
) -> (
    tuple[frozendict[str, FloatND | IntND], int | None, SimulationMemory | None] | None
):
    """Evaluate one compiled probability DAG on its accepted grids.

    `extra_grids` carries grid axes the solution state-action space does not
    hold — the simulate-phase domain of each carried-only state. An argument
    that resolves to none of the grids or the regime's parameters leaves the
    lottery unvalidated, which enabled runtime checks refuse rather than sampling
    from an unexamined law. On a grid of more than one block, the weights are
    those of the block `_narrow_to_one_block` selects.

    Returns:
        Tuple of the evaluated weights, the number of source cells they were
        evaluated over — `None` cells when the DAG reads no grid variable, so
        that each lottery owes exactly one probability vector rather than one
        per cell — and the next memory. `None` in place of the tuple when the
        lottery could not be evaluated at all.
    """
    grid_args: dict[StateOrActionName, FloatND | IntND] = {}
    scalar_kwargs: dict[ReferenceName, EconFunctionArg] = {}
    for name in inspect.signature(func).parameters:
        if name == "period":
            scalar_kwargs[name] = period
        elif name == "age":
            scalar_kwargs[name] = age
        elif name in state_action_space.states:
            grid_args[name] = state_action_space.states[name]
        elif name in state_action_space.actions:
            grid_args[name] = state_action_space.actions[name]
        elif name in extra_grids:
            grid_args[name] = extra_grids[name]
        elif name in regime_params:
            scalar_kwargs[name] = regime_params[name]
        else:
            if summary is not None:
                raise _SerialValidationRequired
            raise_or_warn(
                logger=logger,
                error=InvalidStateTransitionProbabilitiesError(
                    f"Joint transitions in regime {regime_name!r} "
                    f"({phase_name} phase) cannot be validated numerically: "
                    f"argument {name!r} is neither a grid variable of that "
                    "phase nor a parameter of the regime, so the lottery it "
                    "weights is never examined."
                ),
            )
            return None

    grid_names = tuple(
        name for name in inspect.signature(func).parameters if name in grid_args
    )
    block_args, memory = _narrow_to_one_block(
        grid_names=grid_names,
        grid_args=frozendict(grid_args),
        scalar_kwargs=frozendict(scalar_kwargs),
        summary=summary,
        memory=memory,
        producers=producers,
        block_flags=_joint_block_flags,
        func=func,
        weight_names=weight_names,
    )
    function = partial(_joint_weight_law, grid_names=grid_names, func=func)
    arguments = frozendict(
        {"grid_args": block_args, "scalar_kwargs": frozendict(scalar_kwargs)}
    )
    produced = (
        function(grid_args=block_args, scalar_kwargs=frozendict(scalar_kwargs))
        if memory is None
        else _evaluate_admitted_transition_producer(
            function=function,
            arguments=arguments,
            memory=memory,
        )
    )
    return produced, _n_rows(block_args) if block_args else None, memory


def _joint_weight_law(
    *,
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    grid_names: tuple[StateOrActionName, ...],
    func: Callable[..., frozendict[str, FloatND | IntND]],
) -> frozendict[str, FloatND | IntND]:
    """Evaluate a joint weight DAG and its Cartesian grid in one producer."""
    if not grid_names:
        return func(**scalar_kwargs)
    mesh = jnp.meshgrid(*(grid_args[name] for name in grid_names), indexing="ij")
    flat_arrays = tuple(array.ravel() for array in mesh)
    return jax.vmap(
        _GridPointCall(names=grid_names, scalar_kwargs=scalar_kwargs, func=func)
    )(*flat_arrays)


def _effective_phases(transition: _StochasticStateTransition) -> tuple[Side, ...]:
    """The phases whose programs evaluate a state law.

    - an explicitly phased law ⇒ its own phase only
    - a phase-invariant law ⇒ the solve phase, then the simulate phase
    """
    if transition.phase is None:
        return ("solve", "simulate")
    return (transition.phase,)


def _demanded_phase_contexts(
    *,
    transition: _StochasticStateTransition,
    regime: Regime,
    period: int,
    state_action_space: StateActionSpace,
) -> tuple[
    tuple[
        _StochasticStateTransition,
        EconFunctionsMapping,
        frozendict[StateOrActionName, FloatND | IntND],
    ],
    ...,
]:
    """The law, functions and phase grids of each distinct phase that uses a law.

    A phase contributes only when it demands the law this period. A phase whose
    program and inputs repeat an earlier phase's exactly is evaluated once, under
    the earlier phase. A phase-invariant law's simulate-only evaluation carries
    the simulate phase, so its diagnostics say which phase failed.
    """
    contexts = []
    consumed: set[_ConsumedContext] = set()
    for phase in _effective_phases(transition):
        if _state_transition_unused_in_period(
            transition=transition, regime=regime, phase=phase, period=period
        ):
            continue
        functions = _phase_functions(regime=regime, phase=phase, period=period)
        extra_grids = _phase_extra_grids(regime=regime, phase=phase)
        context = _consumed_context(
            transition=transition,
            state_action_space=state_action_space,
            functions=functions,
            extra_grids=extra_grids,
        )
        if context not in consumed:
            consumed.add(context)
            labelled = (
                replace(transition, phase=phase)
                if phase == "simulate" and transition.phase is None
                else transition
            )
            contexts.append((labelled, functions, extra_grids))
    return tuple(contexts)


def _consumed_context(
    *,
    transition: _StochasticStateTransition,
    state_action_space: StateActionSpace,
    functions: EconFunctionsMapping,
    extra_grids: frozendict[StateOrActionName, FloatND | IntND],
) -> _ConsumedContext:
    """Identify what one phase's program feeds a state law at one period.

    Within one regime and period the state-action space, the parameters and the
    clock are shared by both phases, so two phases evaluate the same program on
    the same inputs exactly when the law reads the same function objects and the
    same phase-only grids. The returned key holds the identities of the
    functions the law reads, directly or through other functions, and the names
    of the carried grids it or they read.
    """
    declared, original_codes, _ = _as_declared_law(transition)
    inputs = frozenset(
        (
            *state_action_space.states,
            *state_action_space.actions,
            *extra_grids,
            *original_codes,
            *declared.derived_categorical_codes,
        )
    )
    pool = frozendict(
        {name: func for name, func in functions.items() if name not in inputs}
    )
    read = _functions_read(func=declared.func, pool=pool)
    arguments = frozenset(inspect.signature(declared.func).parameters).union(
        *(inspect.signature(pool[name]).parameters for name in read)
    )
    return (
        frozenset((name, id(pool[name])) for name in read),
        frozenset(name for name in arguments if name in extra_grids),
    )


def _state_transition_unused_in_period(
    *,
    transition: _StochasticStateTransition,
    regime: Regime,
    phase: Side,
    period: int,
) -> bool:
    """Return whether a state transition has no edge `phase` demands this period.

    - the simulate phase in a period no simulated agent occupies the regime
      ⇒ unused, whatever the law's target
    - a coarse (`target_regime_name is None`) law otherwise ⇒ used; an empty
      `period_targets` is a fact about *which regime* is reached, not about
      whether a coarse state law still needs checking
    - a per-target law ⇒ unused when its target isn't among the targets the
      phase's own graph reaches this period
    """
    owner = regime.simulation if phase == "simulate" else regime.solution
    if (
        phase == "simulate"
        and regime.name not in owner.reachability.active_regimes_by_period[period]
    ):
        return True
    if transition.target_regime_name is None:
        return False
    period_targets = owner.reachability.targets(step=period, source=regime.name)
    return transition.target_regime_name not in period_targets


def _validate_state_transition_single(
    *,
    transition: _StochasticStateTransition,
    regime_params: FlatRegimeParams,
    state_action_space: StateActionSpace,
    regime_name: RegimeName,
    age: float | ScalarInt | ScalarFloat,
    period: int,
    logger: logging.Logger,
    summary: _ValidationSummary | None = None,
    memory: SimulationMemory | None = None,
    producers: ProfiledSimulationOperations | None = None,
    functions: EconFunctionsMapping = _NO_FUNCTIONS,
    function_params: FlatRegimeParams = _NO_FUNCTION_PARAMS,
    extra_grids: frozendict[StateOrActionName, FloatND | IntND] = _NO_EXTRA_GRIDS,
) -> SimulationMemory | None:
    """Evaluate one StochasticTransition on its grid args and validate the output.

    The law is evaluated as the solve evaluates it: an argument naming one of
    the phase's regime `functions` is that function's output, computed from
    the grids with `function_params`, and `extra_grids` adds the phase's own
    grids of states the base space lacks.

    A restricted fixed-component law is validated as its declared law over the
    original codes: the full outcome axis, every original source code, and zero
    mass outside each source code's group.

    Returns:
        The next memory, `None` for an unbudgeted call.
    """
    transition, original_codes, fixed_of_code = _as_declared_law(transition)
    states = {**state_action_space.states, **extra_grids, **original_codes}
    transition, regime_params = _through_functions(
        transition=transition,
        regime_params=regime_params,
        functions=functions,
        function_params=function_params,
        inputs=frozenset((*states, *state_action_space.actions)),
        owner=producers if memory is None else memory.producers,
    )
    func = transition.func
    sig_params = tuple(inspect.signature(func).parameters)

    binding = (
        _state_probability_binding(
            transition=transition,
            signature_names=sig_params,
            state_action_space=state_action_space,
            regime_params=regime_params,
            regime_name=regime_name,
            age=age,
            period=period,
            extra_grids=extra_grids,
        )
        if summary is not None and memory is None
        else None
    )
    if _append_cached_state_probability(
        summary=summary,
        binding=binding,
        transition=transition,
        regime_name=regime_name,
        age=age,
    ):
        return memory

    grid_args: dict[StateOrActionName, FloatND | IntND] = {}
    scalar_kwargs: dict[ReferenceName, EconFunctionArg] = {}
    period_int32 = jnp.int32(period)

    for name in sig_params:
        if name == "period":
            scalar_kwargs["period"] = period_int32
        elif name == "age":
            scalar_kwargs["age"] = age
        elif name in states:
            grid_args[name] = states[name]
        elif name in state_action_space.actions:
            grid_args[name] = state_action_space.actions[name]
        elif name in transition.derived_categorical_codes:
            grid_args[name] = transition.derived_categorical_codes[name]
        elif name in regime_params:
            scalar_kwargs[name] = regime_params[name]
        else:
            # An indexing param the function expects is neither a regime
            # grid nor a param. Skip numerical validation for this
            # transition rather than raising — a raise here would conceal
            # the real error the solve step surfaces. Warn so the skip is
            # not silent. Name the phase: a `Phased` law has two variants under
            # one state name, and only one of them may be hitting this branch.
            if summary is not None:
                raise _SerialValidationRequired
            phase_suffix = (
                f" ({transition.phase} phase)" if transition.phase is not None else ""
            )
            logger.warning(
                "StochasticTransition for state '%s' in regime '%s'%s not numerically "
                "validated: parameter '%s' is not a recognized grid or model "
                "parameter.",
                transition.state_name,
                regime_name,
                phase_suffix,
                name,
            )
            return memory

    grid_names = tuple(name for name in sig_params if name in grid_args)
    block_args, memory = _narrow_to_one_block(
        grid_names=grid_names,
        grid_args=frozendict(grid_args),
        scalar_kwargs=frozendict(scalar_kwargs),
        summary=summary,
        memory=memory,
        producers=producers,
        block_flags=_state_block_flags,
        func=func,
        state_name=transition.state_name,
        fixed_of_code=fixed_of_code,
    )
    source_codes = (
        None
        if fixed_of_code is None
        else _source_codes(
            names=grid_names,
            grid_args=block_args,
            state_name=transition.state_name,
        )
    )
    probs = _evaluate_state_probability_law(
        func=func,
        grid_names=grid_names,
        grid_args=block_args,
        scalar_kwargs=frozendict(scalar_kwargs),
        memory=memory,
    )
    memory = _check_and_release_state_probability(
        probs=probs,
        transition=transition,
        regime_name=regime_name,
        age=age,
        summary=summary,
        memory=memory,
        source_codes=source_codes,
        fixed_of_code=fixed_of_code,
    )
    _remember_state_probability(summary=summary, binding=binding, shape=probs.shape)
    return memory


_STATE_LAW = "__state_law__"


def _through_functions(
    *,
    transition: _StochasticStateTransition,
    regime_params: FlatRegimeParams,
    functions: EconFunctionsMapping,
    function_params: FlatRegimeParams,
    inputs: frozenset[StateOrActionName],
    owner: ProfiledSimulationOperations | None,
) -> tuple[_StochasticStateTransition, FlatRegimeParams]:
    """Evaluate a law through the regime functions it reads, with their params."""
    law = _law_through_functions(
        law=transition.func,
        functions=functions,
        inputs=inputs | frozenset(transition.derived_categorical_codes),
        owner=owner,
    )
    if law is transition.func:
        return transition, regime_params
    return (
        replace(transition, func=law),
        frozendict({**function_params, **regime_params}),
    )


def _law_through_functions(
    *,
    law: Callable[..., FloatND],
    functions: EconFunctionsMapping,
    inputs: frozenset[StateOrActionName],
    owner: ProfiledSimulationOperations | None,
) -> Callable[..., FloatND]:
    """Compose a state law with the regime functions computing what it reads.

    An argument naming a regime function is that function's output, as in the
    solve. Grid variables and the derived categoricals the validator sweeps
    stay inputs. A law reading no regime function is returned unchanged. `owner`
    returns the same composed law for the same functions, so its programs are reused.
    """
    pool = frozendict(
        {name: func for name, func in functions.items() if name not in inputs}
    )
    read = in_message_order(_functions_read(func=law, pool=pool))
    if not read:
        return law
    functions_read = tuple(pool[name] for name in read)
    if owner is None:
        return _compose_state_law(law=law, names=read, functions=functions_read)
    return owner.built(
        builder=_compose_state_law, law=law, names=read, functions=functions_read
    )


def _compose_state_law(
    *,
    law: Callable[..., FloatND],
    names: tuple[FunctionName, ...],
    functions: tuple[EconFunction, ...],
) -> Callable[..., FloatND]:
    """Compose a state law with the named functions it reads."""
    return cast(
        "Callable[..., FloatND]",
        concatenate_functions(
            functions={**dict(zip(names, functions, strict=True)), _STATE_LAW: law},
            targets=_STATE_LAW,
        ),
    )


def _functions_read(
    *, func: Callable[..., FloatND], pool: frozendict[FunctionName, EconFunction]
) -> frozenset[FunctionName]:
    """The pool functions `func` reads, directly or through other pool functions."""
    read: set[FunctionName] = set()
    pending = [name for name in inspect.signature(func).parameters if name in pool]
    while pending:
        name = pending.pop()
        if name in read:
            continue
        read.add(name)
        pending.extend(
            arg for arg in inspect.signature(pool[name]).parameters if arg in pool
        )
    return frozenset(read)


def _phase_functions(
    *, regime: Regime, phase: Side | None, period: int
) -> EconFunctionsMapping:
    """The regime functions of a law's phase, resolved at `period`."""
    owner = regime.simulation if phase == "simulate" else regime.solution
    pool = owner.feasibility_pools_by_period.get(period)
    return owner.functions if pool is None else pool[0]


def _phase_extra_grids(
    *, regime: Regime, phase: Side | None
) -> frozendict[StateOrActionName, FloatND | IntND]:
    """The simulate grids of carried states, which the solve space lacks."""
    if phase != "simulate":
        return _NO_EXTRA_GRIDS
    return frozendict(
        {
            name: regime.simulation.grids[name].to_jax()
            for name in regime.simulation.state_names
            if name in regime.simulation.carried_only_state_names
        }
    )


def _as_declared_law(
    transition: _StochasticStateTransition,
) -> tuple[
    _StochasticStateTransition,
    frozendict[StateOrActionName, IntND],
    tuple[int, ...] | None,
]:
    """Replace a restricted fixed-component law by its declared law over codes.

    Returns the transition to evaluate, the original state's code grid, and the
    group of each original code. Any other law is returned unchanged, with no
    extra grid and no groups.
    """
    declared = declared_law_over_codes(transition.func)
    if declared is None:
        return transition, frozendict({}), None
    layout, func = declared
    n_codes = len(layout.fixed_of_code)
    return (
        replace(
            transition, func=func, state_name=layout.state_name, n_outcomes=n_codes
        ),
        frozendict({layout.state_name: jnp.arange(n_codes, dtype=jnp.int32)}),
        layout.fixed_of_code,
    )


def _check_and_release_state_probability(
    *,
    probs: FloatND,
    transition: _StochasticStateTransition,
    regime_name: RegimeName,
    age: float | ScalarInt | ScalarFloat,
    summary: _ValidationSummary | None,
    memory: SimulationMemory | None,
    source_codes: np.ndarray | None = None,
    fixed_of_code: tuple[int, ...] | None = None,
) -> SimulationMemory | None:
    """Own one completed state law until its admitted reduction is retained.

    Returns:
        The next memory, the law's output released.

    """
    if memory is not None:
        memory = memory.with_derived(tree=probs)
    memory = _check_state_probs(
        probs=probs,
        transition=transition,
        regime_name=regime_name,
        age=age,
        summary=summary,
        memory=memory,
        source_codes=source_codes,
        fixed_of_code=fixed_of_code,
    )
    return None if memory is None else memory.with_derived(tree=())


def _evaluate_state_probability_law(
    *,
    func: Callable[..., FloatND],
    grid_names: tuple[StateOrActionName, ...],
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    memory: SimulationMemory | None,
) -> FloatND:
    """Admit a complete stochastic-state law before its first device dispatch."""
    if memory is None:
        return _state_probability_law(
            grid_args=grid_args,
            scalar_kwargs=scalar_kwargs,
            grid_names=grid_names,
            func=func,
        )
    arguments = frozendict({"grid_args": grid_args, "scalar_kwargs": scalar_kwargs})
    placed = place_simulation_arguments(
        arguments=arguments,
        agent_arg_names=(),
        value_reads=(),
        devices=memory.agent_devices,
        budget_bytes=memory.budget_bytes,
        live_footprint=memory.snapshot(),
        budget_devices=memory.devices,
    )
    argument_buffers = measure_buffer_footprint(tree=placed)
    live = union_buffer_footprints(
        footprints=(memory.snapshot(additional=arguments), argument_buffers)
    )
    external = resident_bytes_by_device(
        live=live, arguments=argument_buffers, devices=memory.agent_devices
    )
    output_sharding = simulation_value_sharding(
        stored_sharding=jax.sharding.make_single_device_sharding(
            memory.agent_devices[0]
        ),
        devices=(memory.agent_devices[0],),
    )
    executable = memory.producers.admit_producer(
        function=partial(
            _state_probability_law,
            grid_names=grid_names,
            func=func,
        ),
        arguments=jax.tree.map(_abstract_transition_operand, placed),
        devices=memory.agent_devices,
        output_sharding=output_sharding,
        budget_bytes=memory.budget_bytes,
        resident_bytes=max(external.values()),
    )
    return cast("FloatND", executable(**placed).block_until_ready())


def _evaluate_admitted_transition_producer[Output: PytreeValue](
    *,
    function: Callable[..., Output],
    arguments: frozendict[str, PytreeValue],
    memory: SimulationMemory,
) -> Output:
    """Place, profile, admit, and complete one transition validation producer."""
    placed = place_simulation_arguments(
        arguments=arguments,
        agent_arg_names=(),
        value_reads=(),
        devices=memory.agent_devices,
        budget_bytes=memory.budget_bytes,
        live_footprint=memory.snapshot(),
        budget_devices=memory.devices,
    )
    argument_buffers = measure_buffer_footprint(tree=placed)
    live = union_buffer_footprints(
        footprints=(memory.snapshot(additional=arguments), argument_buffers)
    )
    external = resident_bytes_by_device(
        live=live, arguments=argument_buffers, devices=memory.agent_devices
    )
    output_sharding = simulation_value_sharding(
        stored_sharding=jax.sharding.make_single_device_sharding(
            memory.agent_devices[0]
        ),
        devices=(memory.agent_devices[0],),
    )
    executable = memory.producers.admit_producer(
        function=function,
        arguments=jax.tree.map(_abstract_transition_operand, placed),
        devices=memory.agent_devices,
        output_sharding=output_sharding,
        budget_bytes=memory.budget_bytes,
        resident_bytes=max(external.values()),
    )
    return jax.block_until_ready(executable(**placed))


def _state_probability_law(
    *,
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    scalar_kwargs: EconFunctionKwargs,
    grid_names: tuple[StateOrActionName, ...],
    func: Callable[..., FloatND],
) -> FloatND:
    """Evaluate one state law and its Cartesian grid inside one compiled producer.

    The validation reads the declared law, so it receives the user's
    probabilities here and takes them at the canonical float dtype, as the
    solve and simulation do through `StochasticTransition`. The first axis runs
    over the cells, also for a law without grid arguments, which has one cell.
    """
    if not grid_names:
        return as_canonical_float(
            value=func(**scalar_kwargs), source=_law_source(func)
        )[None]
    mesh = jnp.meshgrid(*(grid_args[name] for name in grid_names), indexing="ij")
    flat_arrays = tuple(array.ravel() for array in mesh)
    return as_canonical_float(
        value=jax.vmap(
            _GridPointCall(names=grid_names, scalar_kwargs=scalar_kwargs, func=func)
        )(*flat_arrays),
        source=_law_source(func),
    )


def _law_source(func: Callable[..., FloatND]) -> str:
    """Name a stochastic state law in an output-kind error."""
    return f"Stochastic transition '{name_of(func)}'"


def _abstract_transition_operand(
    value: _OperandLeaf,
) -> jax.ShapeDtypeStruct | _OperandLeaf:
    """Preserve the placed transition operand's dtype, weak type, and layout."""
    if isinstance(value, jax.Array):
        return jax.ShapeDtypeStruct(
            value.shape,
            value.dtype,
            sharding=value.sharding,
            weak_type=getattr(value, "weak_type", False),
        )
    return value


def _append_cached_state_probability(
    *,
    summary: _ValidationSummary | None,
    binding: tuple[_StateProbabilityKey, _BoundInputs] | None,
    transition: _StochasticStateTransition,
    regime_name: RegimeName,
    age: float | ScalarInt | ScalarFloat,
) -> bool:
    """Append a call-owned flag only after checking this occurrence's shape."""
    if summary is None or binding is None:
        return False
    cached = summary.reuse_state_probability(binding[0])
    if cached is None:
        return False
    _check_state_outcome_axis(
        shape=cached.shape,
        transition=transition,
        regime_name=regime_name,
        age=age,
        summary=summary,
    )
    return True


def _remember_state_probability(
    *,
    summary: _ValidationSummary | None,
    binding: tuple[_StateProbabilityKey, _BoundInputs] | None,
    shape: tuple[int, ...],
) -> None:
    """Retain the completed reduction and immutable bindings, not probabilities."""
    if summary is None or binding is None:
        return
    key, bound_inputs = binding
    summary.remember_state_probability(key=key, shape=shape, bound_inputs=bound_inputs)


def _state_probability_binding(
    *,
    transition: _StochasticStateTransition,
    signature_names: tuple[str, ...],
    state_action_space: StateActionSpace,
    regime_params: FlatRegimeParams,
    regime_name: RegimeName,
    age: float | ScalarInt | ScalarFloat,
    period: int,
    extra_grids: frozendict[StateOrActionName, FloatND | IntND] = _NO_EXTRA_GRIDS,
) -> tuple[_StateProbabilityKey, _BoundInputs] | None:
    """Identify this pure law's exact immutable inputs inside one preflight.

    Model numerical functions obey JAX's purity contract. Mutable or opaque
    explicit operands decline reuse; a callable identity alone never suffices.
    Age, period and every grid the law reads — the period's own state nodes
    and a carried state's simulate grid included — enter the key whenever
    consumed. Outcome count is checked separately for every occurrence,
    including when the numerical inputs repeat.
    """
    arguments: list[tuple[str, _BindingToken]] = []
    bound_inputs: list[Callable[..., FloatND] | _BoundInput] = [transition.func]
    grids = {
        **transition.derived_categorical_codes,
        **state_action_space.actions,
        **state_action_space.states,
        **extra_grids,
    }
    for name in signature_names:
        if name == "period":
            value: _BoundInput = period
        elif name == "age":
            value = age
        elif name in grids:
            value = grids[name]
        elif name in regime_params:
            value = regime_params[name]
        else:
            return None
        if isinstance(value, jax.Array):
            token: _BindingToken = (jax.Array, id(value))
        elif type(value) is int:
            token = (int, value)
        elif type(value) is float:
            token = (float, struct.pack("!d", value))
        else:
            return None
        arguments.append((name, token))
        bound_inputs.append(value)
    key = (
        regime_name,
        transition.state_name,
        transition.target_regime_name,
        transition.phase,
        id(transition.func),
        tuple(arguments),
    )
    return key, tuple(bound_inputs)


def _check_state_probs(
    *,
    probs: FloatND,
    transition: _StochasticStateTransition,
    regime_name: RegimeName,
    age: float | ScalarInt | ScalarFloat,
    summary: _ValidationSummary | None = None,
    memory: SimulationMemory | None = None,
    source_codes: np.ndarray | None = None,
    fixed_of_code: tuple[int, ...] | None = None,
) -> SimulationMemory | None:
    """Assert outcome-axis size, [0, 1] range, and sum-to-1 on a probs array.

    Given each evaluated point's source code and the fixed component's groups,
    also assert that no mass leaves the source code's group.

    Returns:
        The memory holding the reduced flags, `None` for an unbudgeted call.
    """
    state_label = _check_state_outcome_axis(
        shape=probs.shape,
        transition=transition,
        regime_name=regime_name,
        age=age,
        summary=summary,
    )

    arguments: dict[str, ValueND] = {"probabilities": probs}
    if source_codes is not None and fixed_of_code is not None:
        groups = np.asarray(fixed_of_code)
        outside_group = groups[source_codes][:, None] != groups
        arguments["outside_group"] = jnp.asarray(
            outside_group.reshape(
                outside_group.shape[0],
                *([1] * (probs.ndim - 2)),
                outside_group.shape[1],
            )
        )
    if summary is not None:
        return summary.append(
            function=_state_probability_flags,
            arguments=frozendict(arguments),
            memory=memory,
        )
    if memory is None:
        flags = _state_probability_flags(**arguments)
    else:
        flags, memory = run_simulation_operation(
            memory=memory,
            function=_state_probability_flags,
            arguments=frozendict(arguments),
        )
    outside_bounds, invalid_mass, *leaks = np.asarray(flags).tolist()
    if outside_bounds:
        raise InvalidStateTransitionProbabilitiesError(
            f"StochasticTransition for {state_label} in regime '{regime_name}' "
            f"at age {format_age(age)} returned values outside [0, 1]."
        )

    if invalid_mass:
        raise InvalidStateTransitionProbabilitiesError(
            f"StochasticTransition for {state_label} in regime '{regime_name}' "
            f"at age {format_age(age)} returned rows that do not sum to 1 along the "
            f"outcome axis."
        )

    if any(leaks):
        point, *_, target = np.argwhere(
            np.asarray(arguments["outside_group"]) & (np.asarray(probs) > 0)
        )[0].tolist()
        groups = np.asarray(fixed_of_code)
        source = int(np.asarray(source_codes)[point])
        raise InvalidStateTransitionProbabilitiesError(
            f"StochasticTransition for {state_label} in regime '{regime_name}' "
            f"at age {format_age(age)} moves mass from code {source} "
            f"(group {groups[source]}) "
            f"to code {target} (group {groups[target]}); its fixed_component "
            f"requires zero mass outside the source code's group."
        )
    return memory


def _check_state_outcome_axis(
    *,
    shape: tuple[int, ...],
    transition: _StochasticStateTransition,
    regime_name: RegimeName,
    age: float | ScalarInt | ScalarFloat,
    summary: _ValidationSummary | None,
) -> str:
    """Check each occurrence's declared shape and preserve its diagnostic label.

    `shape` starts with the cell axis, which cannot stand for the outcome axis.
    """
    qualifiers = []
    if transition.target_regime_name is not None:
        qualifiers.append(f"target regime '{transition.target_regime_name}'")
    if transition.phase is not None:
        # A `Phased` law has two variants under one state name; without the phase the
        # message would not say which of them is malformed.
        qualifiers.append(f"{transition.phase} phase")
    state_label = f"state '{transition.state_name}'"
    if qualifiers:
        state_label += f" ({', '.join(qualifiers)})"

    _, *point_shape = shape
    if not point_shape or point_shape[-1] != transition.n_outcomes:
        if summary is not None:
            raise _SerialValidationRequired
        if not point_shape:
            raise InvalidStateTransitionProbabilitiesError(
                f"StochasticTransition for {state_label} in regime '{regime_name}' "
                f"at age {format_age(age)} returned a single number without an "
                f"outcome axis; expected {transition.n_outcomes} probabilities from "
                f"the state's DiscreteGrid."
            )
        raise InvalidStateTransitionProbabilitiesError(
            f"StochasticTransition for {state_label} in regime '{regime_name}' "
            f"at age {format_age(age)} returned an outcome axis of size "
            f"{shape[-1]}; expected {transition.n_outcomes} from the "
            f"state's DiscreteGrid."
        )

    return state_label


def _source_codes(
    *,
    names: tuple[StateOrActionName, ...],
    grid_args: frozendict[StateOrActionName, FloatND | IntND],
    state_name: StateOrActionName,
) -> np.ndarray:
    """Return the state's code at each point of the flattened Cartesian grid."""
    sizes = [len(grid_args[name]) for name in names]
    axis = names.index(state_name)
    codes = np.asarray(grid_args[state_name])
    return np.tile(np.repeat(codes, prod(sizes[axis + 1 :])), prod(sizes[:axis]))


def _unit_mass_violations(sum_all: FloatND) -> BoolND:
    """Return the mask of total regime masses that are not unit mass.

    The single criterion for "does not sum to 1", shared by the check that
    raises and the formatter that reports which entries failed — a formatter
    with a looser criterion of its own reports an empty table alongside a
    raised error.

    Tight by design. A tolerance wide enough to admit a mass that changes the
    Bellman `argmax` is not a guard: at float32 a total mass of `1.000005` is
    enough to reverse a decision, and `jnp.allclose`'s default `rtol` of `1e-5`
    admits it. Sixteen epsilons leaves room for the rounding of a handful of
    summed probabilities and nothing else.
    """
    tolerance = 16.0 * float(jnp.finfo(sum_all.dtype).eps)
    return jnp.abs(sum_all - 1.0) > tolerance


@dataclass(frozen=True, kw_only=True, eq=False)
class _NamedArgumentsCall[R]:
    """Call a function with the keyword arguments it declares, only."""

    func: Callable[..., R] = field(repr=False)
    """The function."""
    names: frozenset[str]
    """The argument names the function declares."""

    @no_type_check
    def __call__(self, **kwargs: EconFunctionArg) -> R:
        return self.func(**{k: v for k, v in kwargs.items() if k in self.names})


@dataclass(frozen=True, kw_only=True, eq=False)
class _RoutedFeasibility:
    """Admit a cell that is feasible and gives the target positive probability."""

    feasibility: _NamedArgumentsCall[BoolND]
    """The conjunction of the phase's ordinary constraints."""
    regime_law: _NamedArgumentsCall[frozendict[RegimeName, FloatND]]
    """The phase's regime transition probabilities, by target."""
    target: RegimeName
    """The target whose probability must be positive."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            arg_names=unique_in_order(
                (
                    *inspect.signature(self.feasibility.func).parameters,
                    *inspect.signature(self.regime_law.func).parameters,
                )
            ),
            return_annotation="BoolND",
            name="routed_feasibility",
        )

    @no_type_check
    def __call__(self, **kwargs: EconFunctionArg) -> BoolND:
        return self.feasibility(**kwargs) & is_live(
            self.regime_law(**kwargs)[self.target]
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class _LawAndFeasibility:
    """Evaluate a regime law and the regime's feasibility at one point."""

    law: Callable[..., _FeasibleRowsLawOutput] = field(repr=False)
    """The regime law."""
    feasibility: Callable[..., BoolND] = field(repr=False)
    """The conjunction of the regime's constraints."""

    @no_type_check
    def __call__(
        self, **kwargs: EconFunctionArg
    ) -> tuple[_FeasibleRowsLawOutput, BoolND]:
        return self.law(**kwargs), self.feasibility(**kwargs)


@dataclass(frozen=True, kw_only=True, eq=False)
class _GridPointCall[R]:
    """Call a transition at one grid point, given positionally for `jax.vmap`."""

    names: tuple[str, ...]
    """Grid variable names, in the order the positional values arrive."""
    scalar_kwargs: _OffGridArguments | EconFunctionKwargs = field(repr=False)
    """Arguments held fixed across grid points."""
    func: Callable[..., R] = field(repr=False)
    """The transition function."""

    # The kernel is traced with whatever leaves its caller supplies -- tracers,
    # Python scalars, arrays of either integer width -- so its annotations
    # document the contract and are not enforced at call time.
    @no_type_check
    def __call__(self, *args: FloatND | IntND) -> R:
        kwargs = dict(zip(self.names, args, strict=True))
        return self.func(**kwargs, **self.scalar_kwargs)
