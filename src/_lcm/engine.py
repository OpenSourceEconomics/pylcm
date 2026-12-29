"""The canonical dataclasses the DP machinery operates on.

`Regime` is the engine-side regime, aliased as `UserRegime` wherever the
user-facing `lcm.regime.Regime` is imported alongside it. It carries only
phase-invariant data plus two frozen phase namespaces, `SolutionPhase` and
`SimulationPhase`, each holding that phase's variables, grids and compiled
function sets; `SolutionPhase.state_action_space()` fills a `StateActionSpace`
with runtime-supplied grid points. `Variables` and `VariableInfo` describe every
state and action, and `PeriodRegimeSimulationData` is one (regime, period)
pair's raw simulation output.
"""

import dataclasses
from collections.abc import Callable, Hashable, Iterator, Mapping
from math import prod as math_prod
from typing import TYPE_CHECKING, Annotated, Literal, Protocol, cast, runtime_checkable

import jax
from beartype.vale import Is
from jax import Array

from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.continuation import ContinuationPayload, ContinuationSpec, EGMQuerySpec
from _lcm.egm.nested_published_policy import NestedEGMSimPolicy
from _lcm.egm.published_policy import EGMSimPolicy, NBEGMGridPolicy, NNBEGMSimPolicy
from _lcm.execution.execution_plan import visible_devices
from _lcm.execution.placement import ACTION_PARTITION_AXIS
from _lcm.grids import Grid
from _lcm.post_decision_bound import PostDecisionBoundSpec
from _lcm.processes import _ContinuousStochasticProcess
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.reachability import PhaseReachability
from _lcm.regime_building.collective import ParetoWeights
from _lcm.simulation.program_types import SimulationPrograms
from _lcm.transition_plans import TargetTransitionPlans
from _lcm.typing import (
    ActionName,
    ConstraintFunctionsMapping,
    EconFunctionsMapping,
    EdgeParamsTemplate,
    FlatRegimeParams,
    FunctionName,
    NextStateSimulationFunction,
    PytreeValue,
    QAndFFunction,
    QualifiedName,
    RegimeName,
    RegimeParamsTemplate,
    RegimeTransitionFunction,
    StateName,
    StateOrActionName,
    TransitionFunctionName,
    TransitionFunctionsMapping,
    VmappedRegimeTransitionFunction,
)
from _lcm.utils.containers import first_non_none
from lcm.exceptions import ExecutionPlanningError, PyLCMError
from lcm.grids import DiscreteGrid, IrregSpacedGrid
from lcm.solver_api import (
    ArtifactAuthority,
    ArtifactKey,
    ContinuationCapabilities,
    ExecutableReplayRoute,
    ReplayMode,
    ReplayRoute,
)
from lcm.typing import (
    Bool1D,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    Float1D,
    FloatND,
    Int1D,
    IntND,
    ScalarFloat,
)
lazy from _lcm.regime_building.gated_edges import ResolvedGatedEdge
lazy from _lcm.simulation.composition_actions import CompositionSimulationPlan
lazy from _lcm.solution.contract import PeriodKernel

if TYPE_CHECKING:
    from _lcm.current_iid import CurrentIIDDrawPlan, CurrentIIDPlan
else:
    lazy from _lcm import current_iid

    # Resolve each plan class when checking its instances. Loading it during
    # decoration would re-enter the solver facade while it imports the engine.
    type CurrentIIDPlan = Annotated[
        object, Is[lambda plan: isinstance(plan, current_iid.CurrentIIDPlan)]
    ]
    type CurrentIIDDrawPlan = Annotated[
        object, Is[lambda plan: isinstance(plan, current_iid.CurrentIIDDrawPlan)]
    ]

# A precondition a solver can only check once parameter *values* exist. Kernels
# are built at `Model` construction, before any params are supplied, so a check
# that must evaluate or differentiate the model's DAG on real schedules, tables,
# and coefficients cannot run there. A solver publishes such a check with its
# kernels. The engine calls every published check as `check(flat_params=...)` on
# every parameter draw; each check owns its evaluation schedule and any cached
# verdict. The check reports by raising; its return value is ignored. Defined
# here rather than in `_lcm.solution.contract` — which re-exports it — for the
# same reason as `ContinuationPayload`: the engine stays a leaf of the contract,
# not a peer in a cycle.
type ParamCheck = Callable[..., None]


@dataclasses.dataclass(frozen=True)
class VariableInfo:
    """Kind/topology/process tags for one state or action variable."""

    kind: Literal["state", "action"]
    """Whether the variable is a state or an action."""

    topology: Literal["continuous", "discrete"]
    """Topology as treated by pylcm's solve/simulate machinery.

    Stochastic processes have topology `"discrete"` because their value
    space is approximated by a finite grid of nodes, even though the
    underlying random variable is mathematically continuous. Combine with
    `is_process` when the distinction matters.

    """

    is_process: bool
    """Whether the variable is a stochastic process (always a state)."""


@dataclasses.dataclass(frozen=True)
class Variables(Mapping[StateOrActionName, VariableInfo]):
    """States + actions of a regime, with pre-computed name-tuple views.

    Mapping access by variable name returns the per-variable `VariableInfo`.
    Named accessors follow the explicit variable layout. Use
    `_lcm.variables.from_regime` to construct from a regime; supply both
    the metadata and the layout when constructing directly.

    """

    info: frozendict[StateOrActionName, VariableInfo]
    """Immutable mapping of variable name to its `VariableInfo`."""

    order: tuple[StateOrActionName, ...]
    """Canonical sequence of all states and actions."""

    state_names: tuple[StateOrActionName, ...] = dataclasses.field(init=False)
    """Names of variables with kind='state'."""

    action_names: tuple[StateOrActionName, ...] = dataclasses.field(init=False)
    """Names of variables with kind='action'."""

    discrete_state_names: tuple[StateOrActionName, ...] = dataclasses.field(init=False)
    """Names of states with topology='discrete' (includes stochastic processes)."""

    continuous_state_names: tuple[StateOrActionName, ...] = dataclasses.field(
        init=False
    )
    """Names of states with topology='continuous'."""

    discrete_action_names: tuple[StateOrActionName, ...] = dataclasses.field(init=False)
    """Names of actions with topology='discrete'."""

    continuous_action_names: tuple[StateOrActionName, ...] = dataclasses.field(
        init=False
    )
    """Names of actions with topology='continuous'."""

    state_and_discrete_action_names: tuple[StateOrActionName, ...] = dataclasses.field(
        init=False
    )
    """Every state plus every discrete action — the gridded variable set."""

    process_names: tuple[StateOrActionName, ...] = dataclasses.field(init=False)
    """Names of variables with `is_process=True`."""

    def __post_init__(self) -> None:
        if len(self.order) != len(self.info) or set(self.order) != self.info.keys():
            raise ValueError("The variable layout must name every variable once.")
        items = tuple((name, self.info[name]) for name in self.order)
        object.__setattr__(
            self,
            "state_names",
            tuple(name for name, info in items if info.kind == "state"),
        )
        object.__setattr__(
            self,
            "action_names",
            tuple(name for name, info in items if info.kind == "action"),
        )
        object.__setattr__(
            self,
            "discrete_state_names",
            tuple(
                name
                for name, info in items
                if info.kind == "state" and info.topology == "discrete"
            ),
        )
        object.__setattr__(
            self,
            "continuous_state_names",
            tuple(
                name
                for name, info in items
                if info.kind == "state" and info.topology == "continuous"
            ),
        )
        object.__setattr__(
            self,
            "discrete_action_names",
            tuple(
                name
                for name, info in items
                if info.kind == "action" and info.topology == "discrete"
            ),
        )
        object.__setattr__(
            self,
            "continuous_action_names",
            tuple(
                name
                for name, info in items
                if info.kind == "action" and info.topology == "continuous"
            ),
        )
        object.__setattr__(
            self,
            "state_and_discrete_action_names",
            tuple(
                name
                for name, info in items
                if info.kind == "state" or info.topology == "discrete"
            ),
        )
        object.__setattr__(
            self,
            "process_names",
            tuple(name for name, info in items if info.is_process),
        )

    def __getitem__(self, key: StateOrActionName) -> VariableInfo:
        return self.info[key]

    def __iter__(self) -> Iterator[StateOrActionName]:
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.info)


@dataclasses.dataclass(frozen=True)
class StateActionSpace:
    """The state-action space.

    When used for the model solution:
    ---------------------------------

    The state-action space becomes the full Cartesian product of the state variables and
    the action variables.

    When used for the simulation:
    ----------------------------

    The state-action space becomes the product of state-combinations with the full
    Cartesian product of the action variables.

    In both cases, infeasible state-action combinations will be masked.

    Note:
    -----
    We store discrete and continuous actions separately since these are handled during
    different stages of the solution and simulation processes.

    """

    states: frozendict[StateName, ContinuousState | DiscreteState]
    """Immutable mapping of state variable names to their values."""

    discrete_actions: frozendict[ActionName, DiscreteAction]
    """Immutable mapping of discrete action variable names to their values."""

    continuous_actions: frozendict[ActionName, ContinuousAction]
    """Immutable mapping of continuous action variable names to their values."""

    state_and_discrete_action_names: tuple[StateOrActionName, ...]
    """Names of states and discrete actions in variable info table order."""

    continuous_action_names: tuple[ActionName, ...] = ()
    """Continuous actions in variable order, after the discrete action axes."""

    @property
    def discrete_action_names(self) -> tuple[ActionName, ...]:
        """Return the discrete actions in variable order."""
        return tuple(
            name
            for name in self.state_and_discrete_action_names
            if name in self.discrete_actions
        )

    @property
    def state_names(self) -> tuple[StateName, ...]:
        """Tuple with names of all state variables."""
        return tuple(
            name for name in self.state_and_discrete_action_names if name in self.states
        )

    @property
    def action_names(self) -> tuple[ActionName, ...]:
        """Tuple with names of all action variables."""
        names = self.discrete_action_names + self.continuous_action_names
        if (
            len(names) != len(self.discrete_actions) + len(self.continuous_actions)
            or set(self.continuous_action_names) != self.continuous_actions.keys()
            or len(set(names)) != len(names)
        ):
            raise ValueError("The action layout must name every action once.")
        return names

    @property
    def actions(
        self,
    ) -> frozendict[ActionName, DiscreteAction | ContinuousAction]:
        """Read-only mapping with all action variables."""
        return frozendict(dict(self.discrete_actions) | dict(self.continuous_actions))

    @property
    def actions_grid_shapes(self) -> tuple[int, ...]:
        """Tuple of action grid sizes."""
        actions = self.actions
        return tuple(len(actions[name]) for name in self.action_names)

    def replace(
        self,
        *,
        states: frozendict[StateName, ContinuousState | DiscreteState] | None = None,
        discrete_actions: frozendict[ActionName, DiscreteAction] | None = None,
        continuous_actions: frozendict[ActionName, ContinuousAction] | None = None,
    ) -> StateActionSpace:
        """Replace the states or actions in the state-action space.

        Args:
            states: Read-only mapping with new states. If None, the existing states are
                used.
            discrete_actions: Read-only mapping with new discrete actions. If None, the
                existing discrete actions are used.
            continuous_actions: Read-only mapping with new continuous actions. If None,
                the existing continuous actions are used.

        Returns:
            New state-action space with the replaced states or actions.

        """
        states = first_non_none(states, self.states)
        discrete_actions = first_non_none(discrete_actions, self.discrete_actions)
        continuous_actions = first_non_none(continuous_actions, self.continuous_actions)
        return dataclasses.replace(
            self,
            states=states,
            discrete_actions=discrete_actions,
            continuous_actions=continuous_actions,
        )


# Per-period function and constraint pools a phase's feasibility reads.
type FeasibilityPoolsByPeriod = frozendict[
    int, tuple[EconFunctionsMapping, ConstraintFunctionsMapping]
]


@dataclasses.dataclass(frozen=True, kw_only=True)
class SolutionPhase:
    """Solve-phase view of a canonical regime.

    Owns everything backward induction reads: the solve variables and grids
    (a carried state contributes no axis here — its name is a
    derived function), the compiled function sets, and the state-action
    space. Reading phase-dependent data through this namespace makes the
    phase explicit at every call site.
    """

    current_iid_plans: frozendict[int, CurrentIIDPlan | None] = dataclasses.field(
        default=frozendict({}), metadata={"fingerprint_omit_if_default": True}
    )
    """Exact current-law support; its banks are model-owned native operands."""

    _variables: Variables
    """Solve states and actions, with kind/topology/process tags.

    Private bundle behind the name-tuple properties (`state_names`,
    `action_names`, `discrete_state_names`); read those instead.
    """

    grids: frozendict[StateOrActionName, Grid]
    """Immutable mapping of variable names to grid objects (productmap order)."""

    functions: EconFunctionsMapping
    """Immutable mapping of function names to internal user functions.

    An age-specialized function is resolved here at the regime's first active
    age, which stands in for the regime as a whole. Its consumers — feasibility
    checks and the additional targets a simulation reports — need only a
    concrete function, not the one belonging to a particular period. Pricing a
    continuation does need the period's own age; that reads
    `continuation_functions` instead.
    """

    feasibility_pools_by_period: FeasibilityPoolsByPeriod
    """Function and constraint pools resolved at each of the phase's periods.

    Economic feasibility at a period is the conjunction of that period's
    constraints, evaluated with that period's functions. Periods with equal
    age signatures share one pair.
    """

    _continuation_functions: EconFunctionsMapping | None = None
    """Solve-phase pool with age-specialized functions left unresolved.

    A simulated agent prices its continuation under the law it solved with, and
    an age-specialized belief is a different function at every age. Leaving the
    functions unresolved here lets each period resolve them at its own age.
    Resolving them once, at the regime's first active age, would impose one
    age's belief on the whole regime and can reverse the simulated choice.
    `None` — the regime has nothing age-specialized — falls back to `functions`.
    """

    constraint_order: tuple[str, ...]
    """Constraint names in the order used to build the feasibility DAG."""

    constraints: ConstraintFunctionsMapping
    """Immutable mapping of constraint names to feasibility predicates."""

    post_decision_bounds: tuple[PostDecisionBoundSpec, ...] = dataclasses.field(
        default=(), metadata={"fingerprint_omit_if_default": True}
    )
    """Canonical bound identities, independent of numerical continuation payloads."""

    query_authority: EGMQuerySpec | None = dataclasses.field(
        default=None, metadata={"fingerprint_omit_if_default": True}
    )
    """Expected query meaning constructed from canonical model and route declarations.

    Absent when the model installs no query route. A producer's transported
    layout does not supply this independently owned descriptor.
    """

    query_constraint_functions: ConstraintFunctionsMapping | None = dataclasses.field(
        default=None, metadata={"fingerprint_omit_if_default": True}
    )
    """Canonical DC query predicates, including declarations proved by construction."""

    continuation_reader_capabilities: (
        frozendict[int, frozendict[RegimeName, ContinuationCapabilities]] | None
    ) = dataclasses.field(default=None, metadata={"fingerprint_omit_if_default": True})
    """Per-period capabilities of installed target-specific model-bound readers."""

    query_input_authorities: (
        frozendict[
            int,
            tuple[
                tuple[RegimeName, int, PostDecisionBoundSpec],
                ...,
            ],
        ]
        | None
    ) = dataclasses.field(default=None, metadata={"fingerprint_omit_if_default": True})
    """Canonical child/date and bound authority for each query slot."""

    has_compiled_constraint_boundaries: bool = False
    """Whether the solve route compiles any constraint boundary into its kernel."""

    transitions: TransitionFunctionsMapping
    """Immutable mapping of transition names to transition functions."""

    transition_plans: TargetTransitionPlans
    """Immutable mapping of target regime names to their transition laws."""

    reachability: PhaseReachability
    """Construction-time solve graph shared by every canonical regime."""

    compute_regime_transition_probs: RegimeTransitionFunction | None
    """Regime transition probability function for solve, or `None`."""

    period_kernels: frozendict[int, "PeriodKernel"]  # noqa: UP037 - defer the circular import during claw decoration
    """Immutable mapping of period to the regime's uniform period adapter.

    Every regime — grid search or DC-EGM — exposes one adapter per period; the
    solve loop invokes them the same way and reads each `KernelOutput` by its
    artifact keys without branching on solver type. A grid-search adapter for a
    terminal regime in a model with a DC-EGM regime is wrapped by an engine-owned
    output decorator so it additionally publishes the regime's closed-form
    continuation carry.
    """

    period_signatures: frozendict[int, Hashable]
    """Immutable mapping of period to the hashable signature the engine grouped it by.

    Two groupings are covered: the decision grouping and the gated-edge fold
    grouping. Two periods with equal signatures were built from the same grouped
    engine inputs, so their kernels' programs can share a compiled executable
    once the solver's own period grouping — a separate component of a program's
    identity — also agrees.
    """

    solver_period_group_keys: frozendict[int, Hashable] = frozendict({})
    """Immutable mapping of period to the key its solver grouped it under.

    The solver's own per-period grouping, published beside the engine's. A
    period the solver did not group has no entry. Together with
    `period_signatures` this is what a compiled program's identity is keyed on:
    the engine's groupings say which periods the engine built alike, this one
    says which periods the solver built alike, and neither implies the other.
    """

    submesh_device_ids: tuple[int, ...] = ()
    """Device ids this regime's nodes run on; empty means every device it may use.

    Assigned by the planner at model build, ascending, and a component of every
    lowering key this regime's cores carry.
    """

    sharded_state_names: frozenset[StateName] = frozenset()
    """This regime's states whose grid axis is spread over its devices.

    The engine-side answer to which axes carry a device axis, whether the model
    named the state in `ExecutionConfig.sharded_states` or on the grid itself.
    """

    action_partitions: int = 1
    """Devices sharing this regime's action product, from
    `ExecutionConfig.action_partitions`; one when the actions are not shared.

    Above one, the regime's mesh carries a trailing action axis of this size and
    its devices are its state mesh times this count.
    """

    continuation_spec: ContinuationSpec | None = None
    """Template and identity of the continuation this regime's kernels publish."""

    external_replay_route: ExecutableReplayRoute | None = None
    """Plugin-owned replay implementation, or ``None`` for a built-in adapter."""

    replay_unsupported: bool = False
    """Whether the solver declared its decision unreplayable, so simulation is
    refused for this regime."""

    artifact_authorities: frozendict[ArtifactKey, ArtifactAuthority] = frozendict({})
    """Model-built contracts for custom continuation/replay/auxiliary artifacts."""

    @property
    def continuation_template(self) -> ContinuationPayload | None:
        """Return the opaque payload template used by generic engine code."""
        return (
            None if self.continuation_spec is None else self.continuation_spec.template
        )

    validation_regime_transition_probs: RegimeTransitionFunction | None
    """Probability function retaining declared cells for runtime validation."""

    compute_intermediates: frozendict[
        int, Callable[..., frozendict[str, FloatND | frozendict[RegimeName, FloatND]]]
    ]
    """Immutable mapping of period to intermediate-computation closures.

    Productmap-wrapped and fused with on-device reductions inside a single
    `jax.jit`; invoked only in the error path when `validate_V` detects
    NaN. Each closure returns a flat dict of reductions — scalar
    `{U_nan,CE_nan,Q_nan,F_feasible}_overall` entries, per-dimension
    `{...}_by_{name}` vectors, and `regime_probs` as a dict of per-target
    scalar means — so full-shape U/F/CE/Q arrays never materialise in
    host-visible memory.
    """

    param_checks: tuple[ParamCheck, ...] = ()
    """The regime solver's preconditions that need real parameter values.

    `check_solver_params` passes every parameter draw to every published check;
    each check owns its evaluation schedule and cache. Empty for a solver whose
    scope is decided by structure alone.
    """

    pareto_weights: ParetoWeights | None = None
    """The members' Pareto weight evaluator, or `None` for a singleton regime.

    Kept here so the params-bound preflight can read the weights the solve will
    actually use, rather than re-deriving them from the user declaration.
    """

    resolved_fixed_params: FlatRegimeParams = frozendict({})
    """Flat resolved fixed params, consulted for runtime grid substitution."""

    _base_state_action_space: StateActionSpace = dataclasses.field(repr=False)
    """Base state-action space before runtime grid substitution."""

    period_state_axes: (
        frozendict[int, frozendict[StateOrActionName, Float1D]] | None
    ) = None
    """Per-period node arrays for age-varying (`AgeSpecializedGrid`) states.

    `{period: {state_name: nodes}}` — the current period's grid nodes for each
    age-varying continuous state, used by backward induction to override the
    (representative) base axis so period `t`'s value function is tabulated on
    period `t`'s grid. `None` for age-invariant regimes (the base axis is used
    unchanged)."""

    counts_raise_landings: bool = dataclasses.field(
        default=False, metadata={"fingerprint_omit_if_default": True}
    )
    """Whether the solve kernels count this regime's raw raise-rule landings.

    Set for a regime whose gated edges decide, only once values are known,
    which branches reach a landing. The kernel
    counts those landings in the pass that takes the maximum, so the
    transition preflight leaves the regime alone.
    """

    @property
    def solves_from_continuation(self) -> bool:
        """Whether this regime's V is built from interpolated continuations.

        True exactly for a non-terminal regime that publishes a continuation
        payload — such a regime's kernels solve by reading its targets'
        continuations rather than by the compiled Q-and-F grid program. A
        grid-search regime publishes no continuation, and a terminal
        carry-producing regime publishes one without reading any (no
        regime-transition probs). Downstream consumers ask this capability —
        the brute U/F/E/Q breakdown cannot reproduce such a regime's failure
        rows, and its inversion-internal functions are not simulate-readable
        targets — instead of asking which solver produced the regime.
        """
        return (
            self.compute_regime_transition_probs is not None
            and self.continuation_template is not None
        )

    @property
    def continuation_functions(self) -> EconFunctionsMapping:
        """Solve-phase pool a simulated agent prices its continuation with.

        Falls back to `functions` when the regime has no age-specialized
        function to resolve. Read this rather than `_continuation_functions`,
        so the fallback is applied once.
        """
        return self._continuation_functions or self.functions

    @property
    def state_names(self) -> tuple[StateOrActionName, ...]:
        """Solve-phase state names in canonical (productmap) order."""
        return self._variables.state_names

    @property
    def action_names(self) -> tuple[StateOrActionName, ...]:
        """Solve-phase action names in canonical (productmap) order."""
        return self._variables.action_names

    @property
    def discrete_state_names(self) -> tuple[StateOrActionName, ...]:
        """Solve-phase discrete state names (includes stochastic processes)."""
        return self._variables.discrete_state_names

    @property
    def discrete_grids(self) -> frozendict[StateOrActionName, DiscreteGrid]:
        """Discrete grids (states and actions), for label/code mapping."""
        return frozendict(
            {
                name: grid
                for name, grid in self.grids.items()
                if isinstance(grid, DiscreteGrid)
            }
        )

    def placed_devices(self) -> tuple[jax.Device, ...]:
        """Return the device objects this regime's nodes run on."""
        return placed_devices_for_ids(submesh_device_ids=self.submesh_device_ids)

    def state_action_space(
        self,
        *,
        regime_params: FlatRegimeParams,
        process_grid_resolver: ProcessGridResolver | None = None,
    ) -> StateActionSpace:
        """Use the shared genuine phase-support resolver."""
        return phase_state_action_space(
            phase=self,
            regime_params=regime_params,
            process_grid_resolver=process_grid_resolver,
        )


@runtime_checkable
class PhaseSupport(Protocol):
    """Real declared support/placement operands, independent of solver programs."""

    @property
    def grids(self) -> frozendict[StateOrActionName, Grid]:
        """Read the original immutable grid declarations."""
        ...

    @property
    def _base_state_action_space(self) -> StateActionSpace:
        """Read the original immutable state-action support."""
        ...

    @property
    def resolved_fixed_params(self) -> FlatRegimeParams:
        """Read the resolved fixed parameter namespace."""
        ...

    @property
    def sharded_state_names(self) -> frozenset[StateName]:
        """Read the original sharded state declaration."""
        ...

    @property
    def action_partitions(self) -> int:
        """Read the original action partition count."""
        ...

    def placed_devices(self) -> tuple[jax.Device, ...]:
        """Return the declaration's actual admitted placement."""
        ...


@dataclasses.dataclass(frozen=True, kw_only=True)
class ProcessGridRequest:
    """One runtime process support a phase reads: declaration, layout, operands."""

    name: StateName
    spec: _ContinuousStochasticProcess
    required: jax.sharding.Sharding
    parameters: frozendict[str, ScalarFloat]


def phase_process_grid_requests(
    *,
    phase: PhaseSupport,
    regime_params: FlatRegimeParams,
    process_grid_resolver: ProcessGridResolver,
) -> tuple[ProcessGridRequest, ...]:
    """List the process supports the explicit admission owner covers, in state order."""
    required: jax.sharding.Sharding | None = None
    all_params = {**phase.resolved_fixed_params, **regime_params}
    requests: list[ProcessGridRequest] = []
    for name in phase._base_state_action_space.state_names:  # noqa: SLF001 - shared phase-support data contract
        spec = phase.grids.get(name)
        if (
            not isinstance(spec, _ContinuousStochasticProcess)
            or not spec.params_to_pass_at_runtime
            or not process_grid_resolver.supports(spec)
            or any(
                f"{name}__{param}" not in all_params
                for param in spec.params_to_pass_at_runtime
            )
        ):
            continue
        if required is None:
            devices = phase.placed_devices()
            plan = _build_regime_sharding(
                state_order=phase._base_state_action_space.state_names,  # noqa: SLF001 - shared phase-support data contract
                grids=phase.grids,
                sharded_state_names=phase.sharded_state_names,
                devices=devices,
                action_partitions=phase.action_partitions,
            )
            required = (
                jax.sharding.make_single_device_sharding(devices[0])
                if plan is None
                else jax.sharding.NamedSharding(plan.mesh, jax.sharding.PartitionSpec())
            )
        requests.append(
            ProcessGridRequest(
                name=name,
                spec=spec,
                required=required,
                parameters=frozendict(
                    {
                        param: cast("ScalarFloat", all_params[f"{name}__{param}"])
                        for param in spec.params_to_pass_at_runtime
                    }
                ),
            )
        )
    return tuple(requests)


def resolve_phase_process_grids(
    *,
    phase: PhaseSupport,
    regime_params: FlatRegimeParams,
    process_grid_resolver: ProcessGridResolver,
) -> frozendict[StateName, FloatND]:
    """Resolve only process producers covered by the explicit admission owner."""
    return frozendict(
        {
            request.name: process_grid_resolver(
                spec=request.spec,
                required=request.required,
                parameters=request.parameters,
            )
            for request in phase_process_grid_requests(
                phase=phase,
                regime_params=regime_params,
                process_grid_resolver=process_grid_resolver,
            )
        }
    )


def phase_state_action_space(
    *,
    phase: PhaseSupport,
    regime_params: FlatRegimeParams,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> StateActionSpace:
    """Return the state-action space with runtime grids filled in.

    For IrregSpacedGrid (state or continuous action) with runtime-supplied
    points, the grid points come from params as `{name}__points`. For
    `_ContinuousStochasticProcess` with runtime-supplied params, the grid
    points are computed from process params in the params dict or
    `resolved_fixed_params`.

    Args:
        regime_params: Flat regime parameters supplied at runtime.

    Returns:
        Completed state-action space.

    """
    all_params = {**phase.resolved_fixed_params, **regime_params}
    state_replacements: dict[str, ContinuousState | DiscreteState] = (
        {}
        if process_grid_resolver is None
        else dict(
            resolve_phase_process_grids(
                phase=phase,
                regime_params=regime_params,
                process_grid_resolver=process_grid_resolver,
            )
        )
    )
    action_replacements: dict[str, ContinuousAction] = {}
    for name, spec in phase.grids.items():
        in_states = name in phase._base_state_action_space.states  # noqa: SLF001 - shared phase-support data contract
        in_continuous_actions = (
            name in phase._base_state_action_space.continuous_actions  # noqa: SLF001 - shared phase-support data contract
        )
        if not (in_states or in_continuous_actions):
            continue
        if isinstance(spec, IrregSpacedGrid) and spec.pass_points_at_runtime:
            points_key = f"{name}__points"
            if points_key not in all_params:
                continue
            # Runtime grid-point params are flat JAX arrays — never a
            # `MappingLeaf` / `SequenceLeaf` — so narrow via `cast`.
            points = cast("Array", all_params[points_key])
            if in_states:
                state_replacements[name] = points
            else:
                action_replacements[name] = points
        # `_ContinuousStochasticProcess` is state-only by construction (intrinsic
        # transitions, forbidden as actions per AGENTS.md). The
        # `in_states` gate makes that invariant explicit — a
        # `_ContinuousStochasticProcess` reaching the action branch would be a model
        # bug, not something this method should silently substitute.
        elif (
            in_states
            and isinstance(spec, _ContinuousStochasticProcess)
            and spec.params_to_pass_at_runtime
            and name not in state_replacements
        ):
            all_present = all(
                f"{name}__{p}" in all_params for p in spec.params_to_pass_at_runtime
            )
            if not all_present:
                continue
            process_kw: dict[str, ScalarFloat] = dict(spec.params)
            for p in spec.params_to_pass_at_runtime:
                # Runtime process-grid params are flat JAX scalars — never
                # a `MappingLeaf` / `SequenceLeaf` — so narrow via `cast`.
                process_kw[p] = cast("ScalarFloat", all_params[f"{name}__{p}"])
            state_replacements[name] = spec.compute_gridpoints(**process_kw)

    new_states = (
        dict(phase._base_state_action_space.states) | state_replacements  # noqa: SLF001 - shared phase-support data contract
        if state_replacements
        else dict(phase._base_state_action_space.states)  # noqa: SLF001 - shared phase-support data contract
    )
    new_continuous_actions = (
        dict(phase._base_state_action_space.continuous_actions) | action_replacements  # noqa: SLF001 - shared phase-support data contract
        if action_replacements
        else dict(phase._base_state_action_space.continuous_actions)  # noqa: SLF001 - shared phase-support data contract
    )
    distributed_states = _distribute_states_to_devices(
        state_order=phase._base_state_action_space.state_names,  # noqa: SLF001 - shared phase-support data contract
        states=frozendict(new_states),
        grids=phase.grids,
        sharded_state_names=phase.sharded_state_names,
        devices=phase.placed_devices(),
        action_partitions=phase.action_partitions,
    )
    return phase._base_state_action_space.replace(  # noqa: SLF001 - shared phase-support data contract
        states=distributed_states,
        continuous_actions=frozendict(new_continuous_actions),
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class GridRecomputationRoute:
    """The route of a regime whose simulated decision is recomputed on the grid.

    Nothing is retained from the solve, so each simulated period re-runs the
    argmax over the regime's own action grids at the agent's realized state.
    """

    @property
    def replay_mode(self) -> ReplayMode:
        """The decision is recomputed rather than read from a payload."""
        return ReplayMode.VALID_RECOMPUTATION

    @property
    def payload_type(self) -> None:
        """No payload is retained under this route."""
        return None

    @property
    def policy_applicable(self) -> bool:
        """No payload is structurally published."""
        return False

    @property
    def policy_required(self) -> bool:
        """No solve owes a payload here."""
        return False

    @property
    def consumer_route(self) -> None:
        """No payload reader consumes this route."""
        return None


# The route every regime without a published replay payload declares.
GRID_RECOMPUTATION_ROUTE = GridRecomputationRoute()


@dataclasses.dataclass(frozen=True, kw_only=True)
class UnsupportedReplayRoute:
    """The route of a regime whose solved decision simulation cannot reproduce.

    An external solver declares it when its decision is neither retained as a
    payload nor equal to the argmax over the declared action grids. The solve
    stays available; simulating the regime is refused before any forward step.
    """

    @property
    def replay_mode(self) -> ReplayMode:
        """The decision can be reproduced neither by replay nor by recomputation."""
        return ReplayMode.UNSUPPORTED

    @property
    def payload_type(self) -> None:
        """No payload is retained under this route."""
        return None

    @property
    def policy_applicable(self) -> bool:
        """No payload is structurally published."""
        return False

    @property
    def policy_required(self) -> bool:
        """No solve owes a payload here."""
        return False

    @property
    def consumer_route(self) -> None:
        """No payload reader consumes this route."""
        return None


# The route a regime declares when its solver reports its decision as unreplayable.
UNSUPPORTED_REPLAY_ROUTE = UnsupportedReplayRoute()


@dataclasses.dataclass(frozen=True, kw_only=True)
class EGMPolicyRead:
    """Names for the off-grid read of a published `EGMSimPolicy` in simulate.

    The stored policy maps the endogenous resources value to the optimal
    continuous action; simulation interpolates it at each agent's resources
    instead of argmaxing over the action grid.
    """

    action_name: ActionName
    """The EGM continuous action the interpolated policy value replaces."""

    resources_target: FunctionName
    """DAG function computing the endogenous resources the policy is read at."""

    savings_lower_bound: float
    """Lower bound of the solver's savings grid — the borrowing limit the
    post-read feasibility check enforces (`action <= resources - bound`)."""

    row_discrete_state_names: tuple[StateName, ...]
    """Exact producer-owned discrete-state row axes, in storage order."""

    row_passive_state_names: tuple[StateName, ...]
    """Exact producer-owned passive-state row axes, after discrete states."""

    row_discrete_action_names: tuple[ActionName, ...]
    """Exact producer-owned discrete-action row axes, after state axes."""

    row_axis_lengths_by_period: frozendict[int, tuple[int, ...]]
    """Exact lengths of the ordered row axes in every active period."""

    float_dtype: str
    """Canonical dtype of every numeric array leaf in the payload."""

    n_nodes: int | None = dataclasses.field(
        default=None, metadata={"fingerprint_omit_if_default": True}
    )
    """Length of a published row, or `None` if it is that of the regime's carry."""

    @property
    def replay_mode(self) -> ReplayMode:
        """The stored rows name the decision; simulation reads them off-grid."""
        return ReplayMode.EXACT_REPLAY

    @property
    def payload_type(self) -> type[EGMSimPolicy]:
        """The exact replay payload class this route reads."""
        return EGMSimPolicy

    @property
    def policy_applicable(self) -> bool:
        """A qualifying EGM regime always publishes its policy rows."""
        return True

    @property
    def policy_required(self) -> bool:
        """A successful solve of a qualifying regime must retain the rows."""
        return True

    @property
    def consumer_route(self) -> str:
        """The reader that interpolates the rows at an agent's resources."""
        return "egm_off_grid"


@dataclasses.dataclass(frozen=True, kw_only=True)
class NBEGMPolicyRead:
    """Names for the realized-state read of a published `NBEGMGridPolicy`.

    The stored policy is the optimal inner action on the regime's state grid;
    simulation reads it at each agent's realized state instead of argmaxing
    over the action grid. A discrete action is chosen by the largest read of its
    published conditional value. The reported value is the solved value read the
    same way, and no read crosses a declared jump of the liquid state.
    """

    action_name: ActionName
    """The NB-EGM continuous action the read replaces."""

    resources_target: FunctionName
    """DAG function computing the resources the intrinsic budget bounds."""

    savings_lower_bound: float
    """Lower bound of the solver's savings grid, the borrowing limit of the
    post-read budget check (`action <= resources - bound`)."""

    liquid_state_name: StateName
    """The Euler state, read linearly on its grid."""

    state_names: tuple[StateName, ...]
    """Exact state axes of the published arrays, in storage order."""

    state_axis_lengths_by_period: frozendict[int, tuple[int, ...]]
    """Exact lengths of the ordered state axes in every active period."""

    discrete_action_names: tuple[ActionName, ...]
    """Exact columns of the published branch codes, in declared order."""

    branch_discrete_action_codes: tuple[tuple[int, ...], ...]
    """Exact code rows of the published branch axis, in product order."""

    float_dtype: str
    """Canonical dtype of every floating array leaf in the payload."""

    integer_dtype: str
    """Canonical dtype of the branch-code leaf in the payload."""

    n_jumps: int
    """Number of jump positions the solver publishes for every other state."""

    def jump_shape(self, *, period: int) -> tuple[int, ...]:
        """Return the shape of the published jump positions in one period."""
        return (
            *(
                length
                for name, length in zip(
                    self.state_names,
                    self.state_axis_lengths_by_period[period],
                    strict=True,
                )
                if name != self.liquid_state_name
            ),
            self.n_jumps,
        )

    @property
    def replay_mode(self) -> ReplayMode:
        """The stored policy names the decision; simulation reads it off-grid."""
        return ReplayMode.EXACT_REPLAY

    @property
    def payload_type(self) -> type[NBEGMGridPolicy]:
        """The exact replay payload class this route reads."""
        return NBEGMGridPolicy

    @property
    def policy_applicable(self) -> bool:
        """A qualifying NB-EGM regime always publishes its state-grid policy."""
        return True

    @property
    def policy_required(self) -> bool:
        """A successful solve of a qualifying regime must retain the policy."""
        return True

    @property
    def consumer_route(self) -> str:
        """The reader that interpolates the policy at an agent's state."""
        return "nbegm_grid"


@dataclasses.dataclass(frozen=True, kw_only=True)
class NNBEGMPolicyRead:
    """Realized-state adapter for the NNBEGM joint replay payload."""

    outer_target_function_by_period: frozendict[
        int, Callable[..., frozendict[str, FloatND]]
    ]
    """Resolved simulate-phase target DAG for each active period."""

    outer_post_decision: FunctionName
    """Target whose retained identity is inverted during replay."""

    outer_no_adjustment_target: FunctionName | None
    """Custom keeper target, or ``None`` for the outer-state identity."""

    outer_state_name: StateName
    """State whose realized value is the default keeper target."""

    inner_action_name: ActionName
    """Exact continuous inner-action role published by the solver."""

    outer_action_name: ActionName
    """Exact continuous outer-action role published by the solver."""

    state_names: tuple[StateName, ...]
    """Exact producer-owned state axes of a finite replay bank."""

    state_axis_lengths_by_period: frozendict[int, tuple[int, ...]]
    """Exact lengths of the ordered finite-bank state axes by period."""

    row_discrete_state_names: tuple[StateName, ...]
    """Exact discrete-state row axes of each nested inner policy."""

    row_passive_state_names: tuple[StateName, ...]
    """Exact passive-state row axes of each nested inner policy."""

    row_axis_lengths_by_period: frozendict[int, tuple[int, ...]]
    """Exact lengths of the ordered nested-policy row axes by period."""

    discrete_action_names: tuple[ActionName, ...]
    """Exact finite-bank categorical columns, in producer order."""

    discrete_action_code_domains: frozendict[ActionName, tuple[int, ...]]
    """Exact allowed categorical codes for every finite-bank column."""

    candidate_discrete_action_codes: tuple[tuple[int, ...], ...]
    """Exact outer-tiled categorical rows of a finite candidate bank."""

    candidate_count: int | None
    """Exact finite-bank candidate count, or ``None`` for a nested route."""

    float_dtype: str
    """Canonical dtype of every floating array leaf in the payload."""

    integer_dtype: str
    """Canonical dtype of categorical-code leaves in the payload."""

    outer_grid_values: tuple[float, ...] | None = None
    """Exact finite outer search nodes, or ``None`` for a nested route."""

    n_keeper_candidates: int | None = None
    """Exact finite-bank keeper count, or ``None`` for a nested route."""

    liquid_state_name: StateName | None = None
    """Nested route's inner Euler-state role, if applicable."""

    resources_target: FunctionName | None = None
    """Nested route's intrinsic-budget resources target, if applicable."""

    savings_lower_bound: float | None = None
    """Nested route's model-owned intrinsic borrowing limit, if applicable."""

    finite_query_authority: EGMQuerySpec | None = dataclasses.field(
        default=None, metadata={"fingerprint_omit_if_default": True}
    )
    """Canonical finite NB floor consumed by actual-action Q/F scoring."""

    golden_iterations: int | None = None
    """Nested route's exact outer-refinement iteration budget."""

    value_atol: float | None = None
    """Nested route's exact canonical-Q absolute agreement band."""

    value_rtol: float | None = None
    """Nested route's exact canonical-Q relative agreement band."""

    outer_state_domain_by_period: frozendict[int, tuple[float, float]] = frozendict({})
    """Exact outer-state domain endpoints in every active period."""

    policy_applicable: bool = True
    """Whether this route structurally publishes a simulation policy."""

    policy_required: bool = True
    """Whether every successful solve must retain a payload for this route."""

    fixed_cost_simulation_unsupported: bool = False
    """Whether solution analytically integrates an observed fixed cost whose
    realized keeper/adjuster branch simulation cannot yet replay."""

    replay_policy_is_nested: bool = False
    """Whether the configured outer search publishes the nested continuous-outer
    payload (`NestedEGMSimPolicy`) rather than the finite candidate bank
    (`NNBEGMSimPolicy`). Set by the adaptive mesh, unset by the finite grid; it
    is what lets caller-supplied replay policies be checked against the type the
    solve actually returns."""

    @property
    def replay_mode(self) -> ReplayMode:
        """How simulation obtains this regime's decision.

        - the solve integrates an observed fixed cost simulation cannot draw
          ⇒ `UNSUPPORTED`
        - the configured search publishes no payload ⇒ `VALID_RECOMPUTATION`
        - otherwise the retained candidate bank or nested rows are replayed
          ⇒ `EXACT_REPLAY`
        """
        if self.fixed_cost_simulation_unsupported:
            return ReplayMode.UNSUPPORTED
        if not self.policy_applicable:
            return ReplayMode.VALID_RECOMPUTATION
        return ReplayMode.EXACT_REPLAY

    @property
    def payload_type(self) -> type[NestedEGMSimPolicy | NNBEGMSimPolicy] | None:
        """The exact replay payload class, `None` when none is retained."""
        if self.replay_mode is ReplayMode.VALID_RECOMPUTATION:
            return None
        return NestedEGMSimPolicy if self.replay_policy_is_nested else NNBEGMSimPolicy

    @property
    def consumer_route(self) -> str:
        """The reader this route's payload is dispatched to."""
        return "nnbegm_nested" if self.replay_policy_is_nested else "nnbegm_finite"


@dataclasses.dataclass(frozen=True, kw_only=True)
class SimulationPhase:
    """Simulate-phase view of a canonical regime.

    Owns everything forward simulation reads: the per-agent state set
    (solve states plus carried-only states), the per-agent grids, and the
    compiled function sets. Reading phase-dependent data through this
    namespace makes the phase explicit at every call site.
    """

    composition_queries: frozendict[int, "CompositionSimulationPlan"] = (  # noqa: UP037 - defer the circular import during claw decoration
        dataclasses.field(
            default=frozendict({}), metadata={"fingerprint_omit_if_default": True}
        )
    )
    """Bound original Full and final Participating policies for current decisions
    on the composition."""

    current_iid_draw_plan: CurrentIIDDrawPlan | None = dataclasses.field(
        default=None, metadata={"fingerprint_omit_if_default": True}
    )
    """Native physical realization shared by decision, flow and transitions."""

    _variables: Variables
    """Simulate states (solve states plus carried-only states, appended) and
    actions.

    NOT a productmap order — carried-only states are appended after the solve
    states, so this ordering carries no dispatch meaning; it only fixes column
    order in simulation output. Private bundle behind the name-tuple
    properties (`state_names`, `action_names`, `discrete_state_names`); read
    those instead.
    """

    grids: frozendict[StateOrActionName, Grid]
    """Solve grids plus each carried-only state's simulate-phase grid."""

    grids_by_period: frozendict[int, frozendict[StateOrActionName, Grid]] = (
        dataclasses.field(
            default=frozendict({}), metadata={"fingerprint_omit_if_default": True}
        )
    )
    """Per simulated period, `grids` with each `AgeSpecializedGrid` built at its age.

    Empty for a regime without one. `grids` holds such a state's grid at the
    regime's first active age. Periods with equal grids share one mapping.
    """

    node_only_process_values: frozendict[StateName, tuple[tuple[float, ...], ...]] = (
        dataclasses.field(
            default=frozendict({}), metadata={"fingerprint_omit_if_default": True}
        )
    )
    """Node values of each process whose solved policy holds at its nodes alone.

    These are the processes with `simulated_draws="nodes"` that utility or a constraint
    reads other than through resources, in a regime that simulates its published policy.
    Each has two rows with one value per node, both in the simulation's precision: the
    nodes the solution and the simulated draws use, and the nodes computed in 64 bit and
    then rounded. The rows can differ in the last digits in 32 bit. They are evaluated
    when the model is built, because a compiled program may round the nodes differently.
    """

    carried_only_state_names: frozenset[StateName]
    """States carried only in simulation: derived functions (no grid axis)
    during backward induction, genuine seeded-and-evolved states here."""

    functions: EconFunctionsMapping
    """Immutable mapping of function names to internal user functions."""

    constraint_order: tuple[str, ...]
    """Constraint names in the order used to build the feasibility DAG."""

    constraints: ConstraintFunctionsMapping
    """Immutable mapping of constraint names to feasibility predicates."""

    post_decision_bounds: tuple[PostDecisionBoundSpec, ...] = dataclasses.field(
        default=(), metadata={"fingerprint_omit_if_default": True}
    )
    """Canonical declarations shared with solve, resolved by the active phase pool."""

    feasibility_pools_by_period: FeasibilityPoolsByPeriod
    """Function and constraint pools resolved at each of the phase's periods.

    Economic feasibility at a period is the conjunction of that period's
    constraints, evaluated with that period's functions. Periods with equal
    age signatures share one pair.
    """

    transitions: TransitionFunctionsMapping
    """Immutable mapping of transition names to transition functions."""

    transition_plans: TargetTransitionPlans
    """Immutable mapping of target regime names to their transition laws."""

    reachability: PhaseReachability
    """Construction-time simulate graph shared by every canonical regime."""

    compute_regime_transition_probs: VmappedRegimeTransitionFunction | None
    """Regime transition probability function for simulate, or `None`."""

    programs: SimulationPrograms
    """The decision, transition, and route programs this regime declares.

    Each names the axes the execution planner owns — the per-agent tile every
    family runs in, and the action product a decision streams where its solve
    counterpart streams — so the width a body is compiled at is an engine
    choice rather than a regime-builder one.
    """

    edge_reference_regimes_by_period: frozendict[int, tuple[RegimeName, ...]] = (
        frozendict({})
    )
    """Per period, the regimes whose landing values the decision program reads.

    A leg fallback is read inside the source's own
    decision function — but only where that function carries the gated
    continuation. A regime whose gate is applied by the simulate router
    instead never names them, a period whose edge targets are all inactive has
    no gated continuation to read, and a period where only some of the
    regime's edges land in an active target reads only those edges'
    references: the others name regimes the landing period never solved. The
    two sites that hand the channel over, AOT lowering and the runtime call,
    both consult this mapping, so the compiled program's pytree and the
    call's arguments cannot disagree.
    """

    Q_and_F: frozendict[int, QAndFFunction[PytreeValue]]
    """Immutable mapping of period to pointwise state-action value functions.

    Evaluates the canonical `Q` and its feasibility at one action value per
    agent, rather than maximizing over the action grid. It shares the model
    DAG, transitions, constraints, aggregators, params, and next-period value
    arrays with `programs.decision`, so a value it reports for an off-grid
    candidate action is directly comparable with the grid winner's value.
    """

    next_state: frozendict[int, NextStateSimulationFunction]
    """Immutable mapping of period to next-period-state functions."""

    age_specialized_function_names: frozenset[FunctionName] = frozenset()
    """Function names that were `AgeSpecializedFunction` in the user regime.

    The published `functions` hold these resolved at the regime's representative
    age only — the per-period decision and transition programs
    carry the true per-age closures. Consumers computing period-specific outputs
    from `functions` (e.g. `additional_targets`) must reject targets that depend
    on these names."""

    validation_regime_transition_probs: RegimeTransitionFunction | None = None
    """Grid-evaluable realized regime law, or `None` where it is the solve law.

    Present only for a nonterminal regime whose `Phased` regime transition
    realizes a different law than the one the solve phase reads; the
    regime-selection checker evaluates it on every visited period.
    """

    egm_policy_read: EGMPolicyRead | NBEGMPolicyRead | NNBEGMPolicyRead | None = None
    """Off-grid read of the published EGM simulation policy, or `None`.

    Present only where replaying the solve-phase policy is valid:
    - the regime is solved by an EGM kernel that publishes `EGMSimPolicy`,
      `NBEGMGridPolicy` or an NNBEGM payload;
    - the Koopmans aggregator `W` is phase-invariant (a phase-variant `W`
      changes the simulate-phase FOC, so the stored policy is wrong there);
    - the regime declares no taste shocks.
    `None` keeps the grid-argmax decision path for the continuous action.
    """

    external_replay_route: ExecutableReplayRoute | None = None
    """Plugin route used in place of the engine's built-in replay adapters."""

    replay_unsupported: bool = False
    """Whether the solver declared its decision unreplayable, so the regime
    declares the unsupported route and simulation refuses it."""

    @property
    def replay_route(self) -> ReplayRoute:
        """How this regime's simulated decision is obtained each period.

        Every regime declares exactly one route. A regime that publishes no
        replay payload declares the grid-recomputation route, so simulation
        and the pre-simulation payload check never test for a missing read.
        """
        if self.external_replay_route is not None:
            return self.external_replay_route
        if self.replay_unsupported:
            return UNSUPPORTED_REPLAY_ROUTE
        if self.egm_policy_read is None:
            return GRID_RECOMPUTATION_ROUTE
        return self.egm_policy_read

    @property
    def state_names(self) -> tuple[StateOrActionName, ...]:
        """States carried per agent: solve states plus carried-only states."""
        return self._variables.state_names

    @property
    def action_names(self) -> tuple[StateOrActionName, ...]:
        """Simulate-phase action names."""
        return self._variables.action_names

    @property
    def discrete_state_names(self) -> tuple[StateOrActionName, ...]:
        """Per-agent discrete state names (includes stochastic processes)."""
        return self._variables.discrete_state_names

    @property
    def discrete_grids(self) -> frozendict[StateOrActionName, DiscreteGrid]:
        """Discrete grids (states and actions), for label/code mapping."""
        return frozendict(
            {
                name: grid
                for name, grid in self.grids.items()
                if isinstance(grid, DiscreteGrid)
            }
        )

    @property
    def carried_grids(self) -> frozendict[StateName, Grid]:
        """Grids of the carried-only states (the simulate-phase domains)."""
        return frozendict(
            {
                name: self.grids[name]
                for name in self.state_names
                if name in self.carried_only_state_names
            }
        )


@dataclasses.dataclass(frozen=True)
class _StochasticStateTransition:
    """Metadata for a stochastic state transition, used by automatic validation.

    One entry exists for every `StochasticTransition` state — for each target of a
    per-target dict, and for each phase variant of a `Phased` law. The pre-solve
    state-transition validator consumes these to evaluate the function on the
    regime's grid Cartesian product and check that the output has the expected
    outcome-axis size, lies in [0, 1], and has rows summing to 1.

    A `Phased` law contributes one entry per phase, and both are kept. They are
    different kernels doing different jobs: the perceived one prices every action
    in backward induction, the realized one governs the draw the simulation
    takes. Either is fatal if malformed, so keeping one key for both would leave
    whichever was collected second the only one ever checked.
    """

    func: Callable[..., FloatND]
    """The `StochasticTransition`'s wrapped function."""

    state_name: StateName
    """Name of the state being transitioned."""

    target_regime_name: RegimeName | None
    """Target regime for per-target dicts; `None` for a plain `StochasticTransition`."""

    n_outcomes: int
    """Size of the outcome axis (always the last axis of the function output)."""

    indexing_params: tuple[str, ...]
    """Parameters used to index `probs_array`, in subscript order.

    Derived statically at process time from the function's AST. Empty
    when the function doesn't use the `probs_array[...]` pattern, in
    which case the AST subscript-order check is permissively skipped.
    """

    derived_categorical_codes: frozendict[str, IntND] = frozendict({})
    """Every declared code of each derived categorical the function reads.

    The validator sweeps these codes as extra grid axes. They are a superset of
    the codes the regime functions reach, which is sufficient for the
    pointwise checks on the law's output.
    """

    phase: Literal["solve", "simulate"] | None = None
    """Phase this kernel belongs to; `None` for a phase-invariant law.

    Carried so that a failure names the offending phase — a phase-invariant law
    and the two variants of a `Phased` pair are otherwise validated identically.
    """


@dataclasses.dataclass(frozen=True, kw_only=True)
class Regime:
    """Canonical regime produced by `process_regimes` from a user-facing `Regime`.

    Threaded through the solver and simulator as the engine-side representation.
    The user-facing counterpart with the same name lives in `lcm.regime`.
    """

    name: RegimeName
    """Regime name (key in the regimes dict)."""

    regime_id: int
    """Model-assigned id used to order regimes across solve phases."""

    terminal: bool
    """Whether this is a terminal regime."""

    active_periods: tuple[int, ...]
    """Period indices during which this regime is active."""

    regime_params_template: RegimeParamsTemplate
    """Template for the parameter structure expected by this regime's functions."""

    edge_params_template: EdgeParamsTemplate = frozendict({})
    """Template of the callables this regime's edges declare, as a source.

    Nested by declaration path, so it is the regime's branch of
    `params["edges"]`; empty for a source whose edges declare no parameter.
    """

    solution: SolutionPhase
    """Solve-phase view: variables, grids, compiled functions, state-action space."""

    simulation: SimulationPhase
    """Simulate-phase view: carried states (incl. pairs), grids, compiled functions."""

    stochastic_state_transitions: frozendict[
        TransitionFunctionName, _StochasticStateTransition
    ]
    """Immutable mapping of qualified transition name to validation metadata.

    Populated for every `StochasticTransition` state transition. Per-target
    dict entries appear under qualified names like `next_health__working`.
    Empty for terminal regimes and for regimes whose state transitions
    are all deterministic.
    """

    has_taste_shocks: bool = False
    """Whether the regime declares EV1 taste shocks on its discrete actions."""

    certainty_equivalent: (
        CertaintyEquivalent | frozendict[str, CertaintyEquivalent] | None
    )
    """Nonlinear certainty equivalent declared by the regime, if any; a
    regime with several members may key it by member."""

    resolved_fixed_params: FlatRegimeParams = frozendict({})
    """Flat resolved fixed params for this regime, used by to_dataframe targets."""

    granular_param_expansions: frozendict[FunctionName, tuple[str, ...]] = frozendict(
        {}
    )
    """Immutable mapping of coarse-template law keys to granular qname prefixes.

    A state law whose params the template keys coarsely (`next_<state>`)
    binds granularly in the engine (`<target>__next_<state>`); each entry
    lists every such prefix across both phases so canonical flat params can
    materialize one shared leaf per target. Empty when every law's params
    are user-granular or absent.
    """

    target_grid_params: frozenset[QualifiedName] = frozenset()
    """Names of the targets' grid points and process parameters the parameters supply.

    The regime's kernels read them under the tagged key from `target_grid_param_name`.
    Canonical flat params add each under the regime, sharing the target's leaf.
    """

    declared_state_order: tuple[StateName, ...]
    """The regime's states in the order it declares them.

    It orders the state names and columns of a simulation result and is no
    array layout: the value axes follow `solution.state_names`.
    """

    declared_action_order: tuple[ActionName, ...]
    """The regime's actions in the order it declares them.

    It orders the action names and columns of a simulation result.
    """

    members: tuple[str, ...]
    """Names of the members whose values this regime carries, in axis order.

    The regime's value-function array carries a trailing length-`len(members)`
    axis: the backward-induction V topology appends it so the zero template and
    the roll match the kernel's member-valued output. A regime declared with a
    plain utility function has the one member `"self"`.
    """

    member_names_to_ids: frozendict[str, int] = frozendict({})
    """The model's role vocabulary: every regime's member names, as codes.

    One vocabulary for the whole model, carried on every regime, so a role
    survives a change between regimes that name their members differently and a
    simulated row can carry it as an integer. `NO_ROLE` is what a row in a
    singleton regime carries — it occupies no role.
    """

    edge_reference_regimes: tuple[RegimeName, ...] = ()
    """Regimes a gated edge reads a projected value from, or empty.

    A leg fallback names another regime's value at coordinates a projection
    produces. It is not tabulated on the target's grid, so it is read where the
    source lands — inside the source's own
    kernel — at the value of the period the source lands in. The rolled V
    mapping already carries that array; these names are what pick it out and
    thread each reference regime's OWN grid params beside it.
    """

    gated_edges: frozendict[RegimeName, "ResolvedGatedEdge"] = frozendict({})  # noqa: UP037 - defer the circular import during claw decoration
    """This regime's gated edges keyed by TARGET regime name, or empty.

    Non-empty only for a source regime with
    gated edges: each entry folds a gated continuation object `Wbar` on the
    target regime's grid at each period's end, which this regime's continuation
    reads in place of the raw target V. Empty for every other regime.

    Each entry carries its own compiled callables — the `Wbar` fold, the
    simulate-side gate evaluator, and one fallback state projector per leg —
    so a consumer reads them off the edge it is already holding rather than
    re-pairing parallel mappings by target name or by leg position.
    """

    @property
    def derived_categorical_code_arrays(self) -> tuple[IntND, ...]:
        """Return the code arrays every stochastic law keeps for validation.

        One entry per law, target and phase that reads a derived categorical.
        These are the retained owners themselves, so a residency inventory charges
        their storage for the model's lifetime without allocating anything.
        """
        return tuple(
            code
            for transition in self.stochastic_state_transitions.values()  # noqa: MOR002 - collect all retained owners for byte accounting
            for code in transition.derived_categorical_codes.values()  # noqa: MOR002 - count every buffer
        )


@dataclasses.dataclass(frozen=True)
class _RegimeSharding:
    """Per-regime device-sharding plan for state and value-function arrays.

    The mesh has one axis per distributed state, named after the state, and a
    trailing `ACTION_PARTITION_AXIS` when the regime's action product is shared
    by several devices. `state_sharding` produces the 1-D sharding for a single
    state grid (or array of agents); `V_arr_sharding` produces the multi-axis
    sharding for the V-array given the order of states in the state-action
    space. Neither names the action axis, so both replicate along it.
    """

    mesh: jax.sharding.Mesh
    """Device mesh whose axes are named after the distributed states."""

    distributed_state_names: tuple[StateName, ...]
    """Names of states whose axes appear in `mesh`."""

    action_partitions: int = 1
    """Devices along the trailing action axis; one when the mesh has none."""

    def state_sharding(self, state_name: StateName) -> jax.NamedSharding:
        """Return the sharding for a single state's 1-D grid array."""
        return jax.NamedSharding(mesh=self.mesh, spec=jax.P(state_name))

    def V_arr_sharding(self, state_order: tuple[StateName, ...]) -> jax.NamedSharding:
        """Return the sharding for a V-array whose axes are `state_order`."""
        spec = jax.P(
            *(
                name if name in self.distributed_state_names else None
                for name in state_order
            )
        )
        return jax.NamedSharding(mesh=self.mesh, spec=spec)


def placed_devices_for_ids(
    *, submesh_device_ids: tuple[int, ...], visible_device_ids: tuple[int, ...] = ()
) -> tuple[jax.Device, ...]:
    """Return the device objects of `submesh_device_ids`.

    An empty tuple of ids names no placement, which is every device the model
    uses — the layout a solve without a per-regime placement runs on.

    Args:
        submesh_device_ids: Ascending device ids, or empty for every device the
            model uses.
        visible_device_ids: The model's own device ids, ascending. Empty names
            every device JAX reports, which is what a caller holding no
            resolved configuration runs on.

    Returns:
        Tuple of the device objects, in the order the ids name them.

    Raises:
        ExecutionPlanningError: An id names no visible device.

    """
    devices = visible_devices()
    by_id = {device.id: device for device in devices}
    wanted = submesh_device_ids or visible_device_ids
    if not wanted:
        return devices
    _fail_if_a_device_id_is_not_visible(
        submesh_device_ids=wanted, visible_ids=tuple(device.id for device in devices)
    )
    return tuple(by_id[device_id] for device_id in wanted)


def _fail_if_a_device_id_is_not_visible(
    *, submesh_device_ids: tuple[int, ...], visible_ids: tuple[int, ...]
) -> None:
    """Raise when a placed device id names no device this process can see.

    Args:
        submesh_device_ids: The device ids a regime was placed on.
        visible_ids: The ids of the devices this process sees.

    Raises:
        ExecutionPlanningError: An id names no visible device.

    """
    absent = tuple(
        device_id for device_id in submesh_device_ids if device_id not in visible_ids
    )
    if absent:
        raise ExecutionPlanningError(
            f"Placed device ids {absent} name no visible device. This process "
            f"sees device ids {visible_ids}; a placement resolved against a "
            "different device count cannot be dispatched here."
        )


def _build_regime_sharding(
    *,
    state_order: tuple[StateName, ...],
    grids: frozendict[StateOrActionName, Grid],
    sharded_state_names: frozenset[StateName],
    devices: tuple[jax.Device, ...],
    action_partitions: int = 1,
) -> _RegimeSharding | None:
    """Build a `_RegimeSharding` covering this regime's distributed grids.

    Returns `None` when no state is sharded and the actions are not
    partitioned. Model validation restricts the explicit names to discrete
    states; grids provide only their extents.

    With `action_partitions` above one the mesh gains a trailing
    `ACTION_PARTITION_AXIS` of that size, and the state axes below take the
    remaining factor of `devices`. A regime with no sharded state then has a
    one-axis mesh along which everything is replicated.

    Sharding policy depends on the number of distributed grids:
    - exactly one: build a 1-axis mesh with shape `(n_devices,)`, axis name
      equal to the state name; the grid's axis is split into `n_devices`
      chunks. Requires `n_points % n_devices == 0`.
    - more than one: build a multi-axis mesh whose axes are the grid sizes
      in state order, axis names equal to the state names; each state's
      axis is scattered one element per device. Requires
      `prod(grid_sizes) == n_devices` so every device is used exactly once.

    Args:
        state_order: State axes of the value array.
        grids: Immutable mapping of state and action names to their grids.
        sharded_state_names: Explicit state names assigned a device axis.
        devices: Tuple of the devices the placement assigned to this regime;
            the mesh spans exactly them.
        action_partitions: Devices sharing the regime's action product.

    Returns:
        The regime's sharding plan, or `None` if no grid is distributed and the
        actions are not partitioned.

    """
    state_names = tuple(name for name in state_order if name in sharded_state_names)
    if not state_names and action_partitions == 1:
        return None
    if len(devices) % action_partitions != 0:
        raise PyLCMError(
            f"An action group of {action_partitions} devices does not divide the "
            f"{len(devices)} devices placed for the regime."
        )
    if not state_names:
        mesh = jax.make_mesh(
            (action_partitions,),
            (ACTION_PARTITION_AXIS,),
            axis_types=(jax.sharding.AxisType.Auto,),
            devices=devices,
        )
        return _RegimeSharding(
            mesh=mesh, distributed_state_names=(), action_partitions=action_partitions
        )
    n_devices = len(devices) // action_partitions

    grid_sizes = tuple(grids[name].to_jax().shape[0] for name in state_names)

    if len(state_names) == 1:
        n_points = grid_sizes[0]
        if n_points % n_devices != 0:
            raise PyLCMError(
                "When distributing over one grid, the number of points must be "
                "a multiple of the available devices. "
                f"Gridpoints: {n_points} Available devices: {n_devices}"
            )
        mesh_shape: tuple[int, ...] = (n_devices,)
    else:
        product = math_prod(grid_sizes)
        if product != n_devices:
            raise PyLCMError(
                "When distributing over multiple grids, the product of the "
                "number of points in the grids must equal the number of "
                f"available devices. Gridpoints product: {product} "
                f"Available devices: {n_devices}"
            )
        mesh_shape = grid_sizes

    action_axes = (ACTION_PARTITION_AXIS,) if action_partitions > 1 else ()
    mesh = jax.make_mesh(
        (*mesh_shape, *((action_partitions,) if action_axes else ())),
        (*state_names, *action_axes),
        axis_types=tuple(
            jax.sharding.AxisType.Auto for _ in (*state_names, *action_axes)
        ),
        devices=devices,
    )
    return _RegimeSharding(
        mesh=mesh,
        distributed_state_names=state_names,
        action_partitions=action_partitions,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _TemplateLeafPlacement:
    """Place state-shaped leaves by state axes and replicate other array leaves."""

    state_shape: tuple[int, ...]
    """Leading extents in the regime's stored-value state order."""

    state_sharding: jax.sharding.Sharding
    """Partitioning for a leaf whose leading axes match the state shape."""

    replicated_sharding: jax.sharding.Sharding
    """Placement for scalars and leaves with another leading shape."""

    def __call__[Leaf](self, leaf: Leaf) -> Leaf:
        """Preserve non-array leaves and place each array on the assigned devices."""
        if not isinstance(leaf, Array):
            return leaf
        sharding = (
            self.state_sharding
            if leaf.shape[: len(self.state_shape)] == self.state_shape
            else self.replicated_sharding
        )
        return cast("Leaf", jax.device_put(leaf, sharding))


def place_template_on_regime_devices[Template](
    *,
    template: Template,
    state_order: tuple[StateName, ...],
    grids: frozendict[StateOrActionName, Grid],
    sharded_state_names: frozenset[StateName],
    states: frozendict[StateName, FloatND | IntND],
    submesh_device_ids: tuple[int, ...],
    action_partitions: int = 1,
) -> Template:
    """Place a continuation pytree using the regime's stored-value layout."""
    devices = placed_devices_for_ids(submesh_device_ids=submesh_device_ids)
    plan = _build_regime_sharding(
        state_order=state_order,
        grids=grids,
        sharded_state_names=sharded_state_names,
        devices=devices,
        action_partitions=action_partitions,
    )
    replicated = (
        jax.sharding.make_single_device_sharding(devices[0])
        if plan is None
        else jax.NamedSharding(plan.mesh, jax.P())
    )
    return jax.tree.map(
        _TemplateLeafPlacement(
            state_shape=tuple(states[name].size for name in state_order),
            state_sharding=(
                replicated if plan is None else plan.V_arr_sharding(state_order)
            ),
            replicated_sharding=replicated,
        ),
        template,
    )


def _fail_if_template_is_misplaced(
    *,
    regime_name: RegimeName,
    template: ContinuationPayload | None,
    expected_device_ids: tuple[int, ...],
) -> None:
    """Require every continuation array leaf to use the regime's assigned devices."""
    expected = tuple(
        sorted(
            device.id
            for device in placed_devices_for_ids(submesh_device_ids=expected_device_ids)
        )
    )
    for leaf in jax.tree.leaves(template):
        if not isinstance(leaf, Array | jax.ShapeDtypeStruct) or leaf.sharding is None:
            continue
        found = tuple(sorted(device.id for device in leaf.sharding.device_set))
        if found != expected:
            raise ExecutionPlanningError(
                f"Regime {regime_name!r} published a continuation template leaf on "
                f"devices {found!r}; its placement is {expected!r}. Place it with "
                "SolverBuildContext.place_on_regime_devices."
            )


def _distribute_states_to_devices(
    *,
    states: frozendict[StateName, FloatND | IntND],
    state_order: tuple[StateName, ...],
    grids: frozendict[StateOrActionName, Grid],
    sharded_state_names: frozenset[StateName],
    devices: tuple[jax.Device, ...],
    action_partitions: int = 1,
) -> frozendict[StateName, FloatND | IntND]:
    """Place each distributed state's array on its device mesh.

    States explicitly assigned a device axis are placed via
    `jax.device_put` onto the per-regime mesh; other states pass through
    unchanged. The input mapping is treated as immutable.

    Args:
        states: Immutable mapping of state names to their 1-D arrays.
        state_order: State axes of the value array.
        grids: Immutable mapping of state and action names to their grids.
        sharded_state_names: Explicit state names assigned a device axis.
        devices: Tuple of the devices the placement assigned to this regime.
        action_partitions: Devices sharing the regime's action product.

    Returns:
        Immutable mapping with distributed states placed on the mesh and
        every other state untouched.

    """
    sharding_plan = _build_regime_sharding(
        state_order=state_order,
        grids=grids,
        sharded_state_names=sharded_state_names,
        devices=devices,
        action_partitions=action_partitions,
    )
    if sharding_plan is None:
        return states
    placed = dict(states)
    for state_name in sharding_plan.distributed_state_names:
        placed[state_name] = jax.device_put(
            states[state_name],
            sharding_plan.state_sharding(state_name),
        )
    return frozendict(placed)


#: Highest rank a simulated value array can carry: the agent axis, plus at
#: most one trailing member axis for a collective regime.
_MAX_SIMULATED_V_RANK = 2


@dataclasses.dataclass(frozen=True)
class PeriodRegimeSimulationData:
    """Raw simulation data for one period in one regime."""

    shocks: frozendict[str, FloatND | IntND] = dataclasses.field(
        default=frozendict({}),
        kw_only=True,
        metadata={"fingerprint_omit_if_default": True},
    )
    """Realized current innovations, separate from persistent state coordinates."""

    V_arr: FloatND
    """Value function array for all agents at this period.

    Shape `(n_agents, n_members)`: each member's own value at the regime's
    shared argmax, mirroring the solve-side V's trailing member axis.

    The grid-argmax value: where the off-grid policy read replaces the
    continuous action, this value belongs to the pre-replacement gridded
    action combination, not to the recorded action — the pair is not a
    consistent (action, value) evaluation there.
    """

    actions: frozendict[ActionName, FloatND | IntND]
    """Immutable mapping of action names to optimal action arrays for all agents."""

    states: frozendict[StateName, FloatND | IntND]
    """Immutable mapping of state names to state value arrays for all agents."""

    in_regime: Bool1D
    """Boolean mask indicating which agents are in this regime at this period."""

    own_member: Int1D
    """The role each agent occupies here, as a code in the model's role
    vocabulary (`Regime.member_names_to_ids`).

    A row in a collective regime carries the member it IS — the wife's row
    her role, the husband's his — which is what decides the leg it follows when
    the composition changes. A row in a singleton regime occupies no role and
    carries `NO_ROLE`.
    """

    nested_policy_fallback: Bool1D
    """Per-agent flag that the continuous-outer (nested) off-grid policy read
    was refused and fell back to the grid-argmax action pair at this period.

    True only for agents in a regime whose simulation published a nested
    (continuous-outer) policy where the runtime replay could not certify the
    off-grid read: the branch read left its live row support, a non-affine outer
    transition surfaced at the recovered action, or the inner action came out
    non-finite, non-positive, or over budget.
    All-False for every other path: no nested payload, the flat single-EGM
    read, passive rows, or the grid path. Inference on the continuous-outer
    path must refuse whenever any entry is True — the recorded action there is
    the gridded fallback, not the model's off-grid optimum.
    """

    def __post_init__(self) -> None:
        """Check `V_arr` against the per-agent axis every other field carries.

        `V_arr` is rank-polymorphic so a collective regime can publish one value
        per member, which means its annotation admits any rank and cannot
        state the agreement the record depends on: a leading agent axis
        matching `in_regime`, and at most one trailing role axis. A `V_arr` that
        disagrees misaligns every value in the simulated frame against the
        actions and states beside it, and nothing downstream re-derives the
        pairing.

        Raises:
            ValueError: `V_arr` has no agent axis, has more than one axis
                beyond it, or its leading axis is not the agent axis.
        """
        # Reached with a non-array leaf whenever a pytree traversal rebuilds the
        # record from something other than arrays — a shape-dtype struct still
        # answers, an arbitrary placeholder does not. Topology is only defined
        # for a leaf that carries a shape.
        V_shape = getattr(self.V_arr, "shape", None)
        mask_shape = getattr(self.in_regime, "shape", None)
        if V_shape is None or mask_shape is None:
            return
        if not 1 <= len(V_shape) <= _MAX_SIMULATED_V_RANK:
            msg = (
                f"V_arr must be a per-agent value array, optionally with a "
                f"trailing member axis for a collective regime, so its "
                f"rank is 1 or 2; got shape {V_shape}."
            )
            raise ValueError(msg)
        if V_shape[0] != mask_shape[0]:
            msg = (
                f"V_arr's leading axis is the agent axis and must match the "
                f"per-agent `in_regime` mask: V_arr has {V_shape[0]} rows, "
                f"`in_regime` has {mask_shape[0]}."
            )
            raise ValueError(msg)


# Register as a JAX pytree so traversals like `jax.block_until_ready` and
# `jax.tree.map` recurse into the fields instead of treating the dataclass
# as an opaque leaf. Without registration, an outer drain over a
# `dict[regime][period] -> PeriodRegimeSimulationData` skips the inner
# `V_arr` / `in_regime` / `actions` / `states` — the per-agent lazy
# compute graphs build up across periods and only fire at access time,
# whose materialisation workspace dwarfs the per-period output.
jax.tree_util.register_dataclass(
    PeriodRegimeSimulationData,
    data_fields=(
        "V_arr",
        "actions",
        "states",
        "shocks",
        "in_regime",
        "own_member",
        "nested_policy_fallback",
    ),
    meta_fields=(),
)

#: Names under which `PeriodRegimeSimulationData` fields are written to saved
#: simulation results and component-job fragments, where they differ from the
#: field name. `own_member` keeps the literal `own_stakeholder` until the
#: engine paths for regimes with one and with several members merge, so files
#: saved for any model keep their format.
PERSISTED_FIELD_NAMES: frozendict[str, str] = frozendict(
    {"own_member": "own_stakeholder"}
)
