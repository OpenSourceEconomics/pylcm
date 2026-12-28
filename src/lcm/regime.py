"""The user-facing `Regime` definition.

The validators and the identity transition live behind a leading underscore in
`_lcm.user_regime_validation` and `_lcm.regime_building.transitions`. This
module is intentionally thin: the public class definition. A non-terminal
regime that declares no `koopmans_aggregator` takes the model-level one at
model build.

"""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar, Literal, TypedDict, Unpack, cast

from beartype import beartype

import lcm.solvers as _solvers
from _lcm.beartype_conf import REGIME_CONF
from _lcm.constraints.processed import ConstraintLike
from _lcm.entry_validation import check_fields_first, fail_if_fields_mistyped
from _lcm.grids import Grid
from _lcm.post_decision_bound import _PostDecisionLowerBound
from _lcm.processes.joint_normal_lowering import lower_joint_normal_processes
from _lcm.regime_building.transitions import collect_state_transitions
from _lcm.regime_law import RegimeLaw
from _lcm.typing import ActionName, FunctionName, RegimeName, StateName
from _lcm.utils.containers import ensure_containers_are_immutable, in_message_order
from _lcm.utils.error_messages import format_messages, path_segment_name_errors
from lcm.certainty_equivalent import CertaintyEquivalent
from lcm.collective import CollectiveUtility, ParetoObjective
from lcm.composition_actions import CompositionAction
from lcm.decoupled import (
    Decoupled,
    resolve_koopmans_aggregator,
)
from lcm.exceptions import RegimeInitializationError
from lcm.grids import DiscreteGrid
from lcm.phased import Phased
from lcm.processes import JointNormalIIDProcess
from lcm.shocks import ShockGroupName
from lcm.taste_shocks import ExtremeValueTasteShocks
from lcm.transition import (
    AgeSpecializedGrid,
    JointTransition,
    PeriodSpecializedGrid,
    StochasticTransition,
)
from lcm.typing import UserFunction
lazy from _lcm.constraints.dynamic_bound import get_floor_node, get_floor_source
lazy from _lcm.constraints.processed import (
    normalize_constraints,
    resolved_constraint_declarations,
)
lazy from _lcm.user_regime_validation import validate_regime
lazy from lcm._role_annotations import regime_roles
lazy from lcm.condition import Ref

# One `Regime.states` value; `None` masks a model-level state of the same name.
type StateEntry = (
    Grid
    | JointNormalIIDProcess
    | Phased
    | AgeSpecializedGrid
    | PeriodSpecializedGrid
    | None
)

# One `Regime.state_transitions` value: a law, a stochastic law, a phase pair, or
# a per-target mapping of laws; `None` masks a model-level law. `Phased` inside a
# per-target mapping passes the type check so the validator can reject it with
# the outermost-only explanation.
type StateTransitionEntry = (
    UserFunction
    | StochasticTransition
    | Phased
    | Mapping[RegimeName, UserFunction | StochasticTransition | Phased]
    | None
)

# One `Regime.actions` value: a grid, or one continuous grid per phase; `None` masks
# a model-level action.
type ActionEntry = Grid | Phased | None

# One `Regime.functions` value; `None` masks a model-level function.
type FunctionEntry = UserFunction | Phased | CollectiveUtility | None

# One `Regime.constraints` value; `None` masks a model-level constraint. `Phased`
# passes the type check so the validator can reject it with an explanation.
type ConstraintEntry = ConstraintLike | Phased | None


class _SlotsBesideFunctions(TypedDict, total=False):  # noqa: IMM001 - types `**other_slots` per keyword (PEP 692 `Unpack`); Python passes keyword arguments as a dict
    """The replaceable slots other than `functions`, each with its declared type.

    `Regime.with_engine_functions` writes `functions` itself and takes these
    beside it.
    """

    states: Mapping[StateName, StateEntry]
    state_order: tuple[StateName, ...]
    action_order: tuple[ActionName, ...]
    constraint_order: tuple[FunctionName, ...]
    state_transitions: Mapping[StateName, StateTransitionEntry]
    joint_transitions: Mapping[RegimeName, Mapping[str, JointTransition | Phased]]
    actions: Mapping[ActionName, ActionEntry]
    constraints: Mapping[FunctionName, ConstraintEntry]
    output_only_functions: tuple[FunctionName, ...]
    derived_categoricals: Mapping[FunctionName, DiscreteGrid]
    solver: _solvers.Solver
    taste_shocks: ExtremeValueTasteShocks | None
    shocks: tuple[ShockGroupName, ...]
    composition_action: CompositionAction | None
    koopmans_aggregator: (
        UserFunction | Phased | Decoupled | Mapping[str, UserFunction | Phased] | None
    )
    certainty_equivalent: CertaintyEquivalent | Mapping[str, CertaintyEquivalent] | None
    description: str


# The attribute under which a regime holds its decomposed functions. Not a
# field: equality, hashing, `dataclasses.replace` and fingerprints do not see it.
_DECOMPOSED_FUNCTIONS = "_decomposed_functions"


class RegimeReplacement(_SlotsBesideFunctions, total=False):
    """The slots `Regime.replace` may replace, each with its declared type.

    These are the slots a regime is constructed from. The derived slots
    (`members` and `pareto_objective`) are read off a regime and
    are not among them.
    """

    functions: Mapping[FunctionName, FunctionEntry]


def _declaration_order[V](
    *, slot: frozendict[str, V], order: tuple[str, ...]
) -> tuple[str, ...]:
    """Use an explicit layout on any mapping, or capture a fresh declaration."""
    if not order:
        return tuple(slot)  # noqa: MOR002 - public declaration boundary
    if len(order) != len(slot) or set(order) != slot.keys():
        raise RegimeInitializationError(
            f"Declaration order {order!r} must name each slot entry exactly once."
        )
    return order


# The mapping and tuple fields whose every entry is held to its annotation.
ENTRY_CHECKED_FIELDS = (
    "states",
    "state_transitions",
    "joint_transitions",
    "actions",
    "functions",
    "constraints",
    "output_only_functions",
    "derived_categoricals",
    "koopmans_aggregator",
    "certainty_equivalent",
    "shocks",
    "state_order",
    "action_order",
    "constraint_order",
)


@check_fields_first(fields=ENTRY_CHECKED_FIELDS, error=RegimeInitializationError)
@beartype(conf=REGIME_CONF)
@dataclass(frozen=True, kw_only=True)
class Regime:
    """User-facing regime definition.

    `Model` processes instances of this class into the canonical regime form
    (`_lcm.engine.Regime`) used internally by the solver and simulator.

    State transitions are specified via `state_transitions`, mapping state names to
    transition functions. A bare state callable is deterministic; wrap in
    `StochasticTransition` for stochastic transitions. `fixed_transition(state_name)`
    marks a fixed state
    (identity law). Stochastic processes have intrinsic transitions and must not
    appear in `state_transitions`.

    Movement between regimes is declared only in `Model(edges=...)`: a source
    with one outgoing edge per age moves along it, and a `Transition` carries
    the law wherever an age has several. A regime with no outgoing edges is
    terminal.

    """

    _accepts_margin_solver: ClassVar[bool] = False

    states: Mapping[StateName, StateEntry] = field(
        default_factory=lambda: frozendict({})
    )
    """Mapping of state variable names to grids or phase-variant declarations.

    A plain `Grid` value is a state shared by both phases.
    `Phased(solve=callable, simulate=Grid)` declares a carried state: a
    derived function (no grid axis) in the solve phase and a seeded, evolved
    state in the simulate phase, whose law of motion is its regular
    `state_transitions` entry.
    `Phased(solve=process, simulate=process)` keeps the perceived process for
    values and decisions and draws from the separate simulation process. Distinct
    phase laws use continuous draws; runtime parameter names shared by both
    declarations share one value, while constructor parameters may differ.
    An `AgeSpecializedGrid` value is a continuous state whose grid bounds vary
    with age (fixed `n_points`); it is resolved to a concrete grid per period at
    model build.
    A `JointNormalIIDProcess` value declares correlated physical shocks. It
    stays here as declared; `lower_joint_normal_processes` gives the
    coordinate states and generated functions the engine runs.
    """

    state_transitions: Mapping[StateName, StateTransitionEntry] = field(
        default_factory=lambda: frozendict({})
    )
    """Mapping of state names to transition functions or per-target dicts.

    Every non-process target-state cell must have exactly one producer: an ordinary
    entry here or an output of `joint_transitions`. `fixed_transition(state_name)`
    marks a fixed state (identity law). Wrap in
    `StochasticTransition` for stochastic transitions. Per-target dicts map target
    regime names to transition functions. Every reachable target that carries the
    state must be listed, unless a joint transition produces its cell; a target
    that does not carry the state may be left out, and a law listed for one is
    unused.
    `Phased` gives each phase its own law of motion; it wraps the whole entry
    (outermost only, never inside a per-target dict).
    """

    joint_transitions: Mapping[RegimeName, Mapping[str, JointTransition | Phased]] = (
        field(default_factory=lambda: frozendict({}))
    )
    """Correlated finite-support transitions owned by explicit target edges.

    The outer key names a reachable target regime and the inner key names the
    sampled transition node supplied to every output law of that kernel. A
    `JointTransition` shares one probability draw across all of its output
    states. Terminal regimes declare none, and the current implementation is
    limited to `GridSearch` and `FactoredGridSearch` source regimes.

    `Phased` may wrap the whole joint transition. Its solve and simulation
    declarations must have identical output-state keys and `support_size`; two
    literal supports must also have identical pytree structure, leaf event
    shapes, and dtypes. Callable-support schemas must remain identical across
    active periods and both phases after params bind. Output laws are compiled
    against the applicable phase grids. Probability rows are numerically
    validated there, including carried-only simulation states, and must be
    finite, in `[0, 1]`, and unit mass.
    """

    actions: Mapping[ActionName, ActionEntry] = field(
        default_factory=lambda: frozendict({})
    )
    """Mapping of action variable names to grid objects.

    `Phased(solve=grid, simulate=other_grid)` lets the simulation and
    `Model.lookup_policy` choose a continuous action from a grid of its own, usually
    a finer one. Both grids must cover the same range.
    """

    functions: Mapping[FunctionName, FunctionEntry] = field(
        default_factory=lambda: frozendict({})
    )
    """Mapping of function names to callables; must include 'utility'.

    `Phased` gives each phase its own implementation. A collective regime
    declares a `CollectiveUtility` under `"utility"`; that object remains in
    this raw mapping, while `decomposed_functions` exposes its per-member
    bodies under `utility_<s>` for the engine.
    """

    constraints: Mapping[FunctionName, ConstraintEntry] = field(
        default_factory=lambda: frozendict({})
    )
    """Mapping of constraint names to constraints.

    A constraint is either a `Condition` built from `lcm.ref`, or an ordinary
    predicate. The two mean the same thing and are evaluated identically; a
    condition additionally carries what it says, so a solver can prove or
    refuse it instead of only being able to call it.

    Constraints are phase-invariant: a phase-specific feasible set would let
    the simulated argmax range over actions the value function was never
    computed for, so `Phased` is rejected here.
    """

    output_only_functions: tuple[FunctionName, ...] = ()
    """Functions retained solely for reporting after simulation.

    Declare each name on the model or on this regime. A function read by the
    model needs no declaration and cannot be named here.
    """

    derived_categoricals: Mapping[FunctionName, DiscreteGrid] = field(
        default_factory=lambda: frozendict({})
    )
    """Categorical grids for DAG function outputs not in states/actions."""

    solver: _solvers.Solver = field(default_factory=_solvers.GridSearch)
    """Solution algorithm for this regime during backward induction.

    The solver must match the regime declaration that supplies its structural
    roles:

    - `Regime`: `GridSearch()` (the default), or another `Solver` that does
      not require margin binding.
    - `ConsumptionSavingsRegime`: `GridSearch()` or a `OneMarginSolver`,
      such as `EGM(...)`, `DCEGM(...)`, or `NBEGM(...)`.
    - `NestedConsumptionSavingsRegime`: `GridSearch()` or a
      `TwoMarginSolver`, such as `NEGM(...)` or `NNBEGM(...)`.

    Endogenous-grid solvers validate their structural contracts during
    `Model(...)`; the specialized regime owns the state, action, resources,
    and post-decision role names bound into the solver.
    """

    taste_shocks: ExtremeValueTasteShocks | None = None
    """EV1 taste shocks on the regime's discrete-action combinations.

    The solve first maximizes the continuous actions conditional on each
    discrete-action combination, then replaces the hard maximum across those
    combinations by `scale * logsumexp(Q / scale)`. Simulation adds one
    mean-zero `scale * (Gumbel(0, 1) - EULER_GAMMA)` draw per discrete
    combination and agent before choosing the realized argmax. For a fixed
    candidate-value array, centering makes the expected latent perturbed
    maximum equal its log-sum. The shock affects the choice; simulation
    publishes the selected unshocked value. DCEGM simulation is
    grid-restricted, so its candidates need not equal the off-grid solve
    candidates.

    The shock scale is the runtime param
    `{"taste_shocks": {"scale": ...}}` and must be strictly positive; omit
    `taste_shocks` for a hard maximum. At least one discrete action is required.
    Taste shocks are currently supported by `GridSearch` and `DCEGM`. A regime
    with several members (a `CollectiveUtility`) admits them when exactly one
    member has a positive Pareto weight: that member decides, its value is its
    own smoothed maximum, and every other member's value is its mean action value
    under the deciding member's choice. They are rejected on a regime with more
    than one positive Pareto weight, on the source of a `Gate`, with a nonlinear
    certainty equivalent, and with `NEGM`, `NBEGM`, or `NNBEGM`.
    """

    koopmans_aggregator: (
        UserFunction | Phased | Decoupled | Mapping[str, UserFunction | Phased] | None
    ) = None
    """Combines current-period utility with the certainty equivalent into `Q`.

    Signature `W(utility, CE, ...)`; further arguments are runtime params
    under the pseudo-function name `koopmans_aggregator`, or outputs of
    regime functions of the same name. `Phased(solve=..., simulate=...)`
    gives the two phases different aggregators. `Decoupled(objective=...,
    value=...)` chooses actions with one aggregator and stores the value of
    another (time-inconsistent agents); in a regime with several members, the
    members choose on the Pareto-weighted sum of its members' objectives and stores each
    member's value. `None` means the regime takes the model-level aggregator
    (`lcm.LinearAggregator` unless the `Model` says otherwise). Terminal regimes
    have no continuation and take none.

    A regime with several members (a `CollectiveUtility`) may instead give each
    member its own aggregator, as a mapping from every member name to an aggregator or a
    `Phased` one; member `m`'s params live under `koopmans_aggregator_<m>`. A
    bare aggregator is the same function, with the same params, for every
    member. A `Decoupled` aggregator cannot be given per member.
    """

    certainty_equivalent: (
        CertaintyEquivalent | Mapping[str, CertaintyEquivalent] | None
    ) = None
    """Nonlinear certainty equivalent over the next-period value distribution.

    When set, the solve aggregates the continuation as
    `g⁻¹(Σ_r p_r · E_w[g(V')])` instead of the linear expectation, and the
    transform parameters become runtime params under the pseudo-function
    name `certainty_equivalent`. `LinearExpectation()` is supported by every
    solver. `GridSearch` supports any otherwise-supported
    certainty-equivalent declaration. `NBEGM` and `NNBEGM` support the
    nonlinear `PowerMean()` paired with `CESAggregator()` only on ride-along
    routes that pass their remaining structural gates; the single-liquid
    route, current-period jumps, and liquid-dependent continuation reads are
    rejected. Other EGM-family solvers reject a nonlinear certainty
    equivalent. Terminal regimes have no continuation and cannot declare one.

    A regime with several members may instead give each member its own
    certainty equivalent, as a mapping from every member name to one; member
    `m`'s params live under `certainty_equivalent_<m>`, and linear and nonlinear
    members may be mixed.
    A bare certainty equivalent is the same one, with the same params, for every
    member.
    """

    shocks: tuple[ShockGroupName, ...] = ()
    """Model-level IID shock-group references, separate from state processes.

    Each name references a `Model(shocks=...)` group. Reading a shock `x` reads
    this period's realization, known at the choice, and gives the group a node
    axis. A group the regime reads only as `next_x`, the draw after the choice,
    has no axis: the solve integrates it out of the continuation. Utility and
    constraints cannot read `next_x`. `repr(model)` lists, per regime, which
    groups carry an axis and which are integrated out.
    """

    composition_action: CompositionAction | None = None
    """The members' decision on the composition in the current period.

    It is taken before the action and leads to the destinations' policies.
    """

    description: str = ""
    """Description of the regime."""

    state_order: tuple[StateName, ...] = ()
    """State declaration order, before grouping by topology and sharding."""

    action_order: tuple[ActionName, ...] = ()
    """Action declaration order, including the tie-breaking layout."""

    constraint_order: tuple[FunctionName, ...] = ()
    """Constraint declaration order, before removing broadcast masks."""

    members: tuple[str, ...] = field(init=False, default=("self",))
    """Names of the members whose individual values this regime carries.

    Every regime has at least one member, and its value array carries a
    trailing axis over them. A regime declared with a plain utility function
    has the one member `"self"`. A regime with several members, such as a
    couple, is declared with a `CollectiveUtility`, whose `utilities` keys are
    its members, in the order its `tie_order` names. The members solve one argmax of
    the Pareto-weighted sum of their values and read off each member's own value
    there; the regime's composition action compares each member's value
    (consent, divorce).

    The `decomposed_functions` view of a regime with several members carries a
    per-member `utility_<s>` for each member `<s>`, together with a
    `pareto_objective`, and a non-terminal one aggregates each member's
    continuation `Q^κ = W^κ(u^κ, CE^κ)`. The transition targets of such a
    non-terminal regime must all have the identical `members` tuple. A
    `CompositionAction` declares each member's outside option in the current
    period. EV1 taste shocks with more than one member carrying a positive
    Pareto weight raise `NotImplementedError`, as does a solver that does not
    declare `supports_several_members` on a regime with more than one member.

    Two things to know before simulating a regime with several members:

    - The population is one fixed-size cohort of independent rows. A
      dissolution does not split a row into two independently tracked
      agents; each row records where every member would land and then
      continues as one of them.
    - Every row carries its own role. `simulate` reads it from
      `initial_conditions["own_member"]`, so one cohort may hold both partners.
    """

    pareto_objective: ParetoObjective | None = field(init=False, default=None)
    """How this regime trades its members off.

    Derived from `CollectiveUtility.objective`. The solve maximizes the
    Pareto-weighted scalarization `O = Σ_κ λ_κ Q^κ` over the feasible action set.
    When omitted (the default), equal weights `1/len(members)` are used —
    the symmetric-couple case, `λ = 0.5` on each partner. Declare a
    `ParetoObjective` to weigh one member more, to let the weights depend
    on a state, or to estimate them.
    """

    @property
    def _certainty_equivalent(
        self,
    ) -> CertaintyEquivalent | frozendict[str, CertaintyEquivalent] | None:
        """Read the member declarations during validation and after freezing."""
        declared = self.certainty_equivalent
        return frozendict(declared) if isinstance(declared, Mapping) else declared

    def _init_immutable_field(self, *, name: str) -> None:
        """Replace the named mapping field with its immutable form."""
        value = ensure_containers_are_immutable(getattr(self, name))
        object.__setattr__(self, name, value)

    def __post_init__(self) -> None:
        # A subclass's `@dataclass` writes its own `__init__`, which the check above
        # does not wrap: every regime kind passes here.
        fail_if_fields_mistyped(
            cls=type(self),
            fields=ENTRY_CHECKED_FIELDS,
            arguments=frozendict(
                {name: getattr(self, name) for name in ENTRY_CHECKED_FIELDS}
            ),
            error=RegimeInitializationError,
        )
        if len(set(self.shocks)) != len(self.shocks) or any(
            not name.isidentifier()
            or path_segment_name_errors(kind="Shock group", names=(name,))
            for name in self.shocks
        ):
            raise RegimeInitializationError(
                "shocks must contain unique ordinary group names."
            )
        object.__setattr__(
            self,
            "state_order",
            _declaration_order(slot=frozendict(self.states), order=self.state_order),
        )
        object.__setattr__(
            self,
            "action_order",
            _declaration_order(slot=frozendict(self.actions), order=self.action_order),
        )
        object.__setattr__(
            self,
            "constraint_order",
            _declaration_order(
                slot=frozendict(self.constraints), order=self.constraint_order
            ),
        )
        self._init_collective_members()
        self._fail_if_egm_solver_has_no_margin_declaration()
        # An attribute rather than a field: equality, hashing and fingerprints
        # read the declaration it is computed from.
        object.__setattr__(self, _DECOMPOSED_FUNCTIONS, self._decompose_functions())
        # What depends on the law is validated once the model binds it from
        # `Model(edges=...)`; completeness (a `utility` entry, aggregator
        # injection, transition coverage) is validated when the model finalizes
        # its regimes, since model-level slots may still satisfy it. A regime
        # declaring a joint process is validated in the form the engine runs,
        # which constructing that form does.
        if self.lower_joint_normal_processes() is self:
            validate_regime(self)
        self._init_immutable_field(name="functions")
        self._init_immutable_field(name="states")
        self._init_immutable_field(name="state_transitions")
        self._init_immutable_field(name="joint_transitions")
        self._init_immutable_field(name="actions")
        self._init_immutable_field(name="constraints")
        self._init_immutable_field(name="derived_categoricals")
        # A slot keyed by member is held in member order, the order of the
        # member axis it is applied along.
        for name in ("koopmans_aggregator", "certainty_equivalent"):
            declared = getattr(self, name)
            if isinstance(declared, Mapping):
                object.__setattr__(
                    self,
                    name,
                    frozendict({member: declared[member] for member in self.members}),
                )

    def lower_joint_normal_processes(self) -> Regime:
        """Return the regime the engine runs for its joint normal declarations.

        Each `JointNormalIIDProcess` in `states` becomes one standard-normal
        coordinate state `<group>_normal_<d>` per dimension, and `functions`
        gains the generated `<group>` vector and one function per physical
        shock. The declarations themselves stay in this regime's `states` and
        `functions`, so `replace` swaps a joint process or a function without
        meeting the generated names.

        Returns:
            This regime when it declares no joint process; otherwise a new
            regime holding the lowered states and functions.

        Raises:
            RegimeInitializationError: If a generated name collides with a
                declaration of this regime.
        """
        if not any(
            isinstance(state, JointNormalIIDProcess) for state in self.states.values()
        ):
            return self
        states, functions, state_order = lower_joint_normal_processes(
            state_order=self.state_order,
            states=frozendict(self.states),
            functions=frozendict(self.functions),
            other_names=frozenset(self.actions)
            | frozenset(self.constraints)
            | frozenset(self.state_transitions),
        )
        return self.rebuild(states=states, state_order=state_order, functions=functions)

    @property
    def decomposed_functions(
        self,
    ) -> frozendict[FunctionName, UserFunction | Phased | None]:
        """`functions` with any `CollectiveUtility` taken apart.

        Computed when the regime is built; see `_decompose_functions`.
        """
        return vars(self)[_DECOMPOSED_FUNCTIONS]

    def _decompose_functions(
        self,
    ) -> frozendict[FunctionName, UserFunction | Phased | None]:
        """Return `functions` with any `CollectiveUtility` taken apart.

        A `CollectiveUtility` under `"utility"` is replaced by one
        `utility_<s>` entry per member, in the order the declaration
        names them — so the mapping an engine stage reads never holds a
        declaration object, whatever order the entries reached the regime in. A
        member whose body is delegated keeps an entry the regime already
        carries and is otherwise omitted. Model finalization merges any
        model-level body and then validates that every member is complete.

        Deterministic and idempotent: a regime that declares no
        `CollectiveUtility` is returned unchanged, and reading the view never
        changes the regime.
        """
        functions = dict(decompose_functions(self.functions))
        # Each bound generates its own `<name>_lower`, so no two collide with each
        # other and every collision is with a declared node.
        occupied = (
            set(functions)
            | set(self.constraints)
            | set(self.states)
            | set(self.actions)
            | set(self.derived_categoricals)
            | {
                f"{prefix}_{state}"
                for state in set(self.states) | set(self.state_transitions)
                for prefix in ("next", "support_next", "weight_next", "key_next")
            }
        )
        bounds = frozendict(
            {
                name: cast("UserFunction", constraint.lower_bound)
                for name, constraint in self.constraints.items()
                if isinstance(constraint, _PostDecisionLowerBound)
                and callable(constraint.lower_bound)
            }
        )
        errors = tuple(
            f"Borrowing bound '{name}' generates '{name}_lower', which collides "
            "with a declared node."
            for name in in_message_order(bounds)
            if f"{name}_lower" in occupied
        )
        if errors:
            raise RegimeInitializationError(format_messages(errors))
        for name, lower_bound in bounds.items():
            functions[f"{name}_lower"] = get_floor_node(
                function=lower_bound, constraint_name=name
            )
        margin = getattr(self, "liquid", None)
        if margin is not None:
            normalized = normalize_constraints(
                constraints=resolved_constraint_declarations(
                    constraints=self.decomposed_constraints
                )
            )
            for name, constraint in normalized.items():
                surfaces = constraint.boundary_surfaces
                if (
                    surfaces is None
                    or len(surfaces) != 1
                    or isinstance(constraint.declaration, _PostDecisionLowerBound)
                ):
                    continue
                surface = surfaces[0]
                if (
                    surface.op != ">="
                    or not isinstance(surface.left, Ref)
                    or surface.left.name != margin.post_decision_state
                    or not isinstance(surface.right, Ref)
                ):
                    continue
                target = surface.right.name
                producer = functions.get(target)
                if isinstance(producer, Phased):
                    functions[target] = Phased(
                        solve=(
                            get_floor_node(
                                function=producer.solve, constraint_name=name
                            )
                            if callable(producer.solve)
                            else producer.solve
                        ),
                        simulate=(
                            get_floor_node(
                                function=producer.simulate, constraint_name=name
                            )
                            if callable(producer.simulate)
                            else producer.simulate
                        ),
                    )
                elif callable(producer):
                    functions[target] = get_floor_node(
                        function=producer, constraint_name=name
                    )
        return frozendict(functions)

    @property
    def decomposed_constraints(
        self,
    ) -> frozendict[FunctionName, ConstraintLike | Phased | None]:
        """`constraints` in the form the engine evaluates.

        A post-decision lower bound whose bound is a function names the target
        that publishes it. Deterministic and idempotent, like
        `decomposed_functions`.
        """
        return decompose_constraints(self.constraints)

    def _init_collective_members(self) -> None:
        """Derive member metadata from `functions["utility"]`."""
        declaration = self.functions.get("utility")
        if not isinstance(declaration, CollectiveUtility):
            return
        # A delegated (`None`) body may still arrive from the model level.
        # Whether one ever does is completeness, which the model reports once its
        # regimes are merged.
        errors = tuple(
            f"The member {member!r} of this regime's `CollectiveUtility` and the "
            f"function 'utility_{member}' would both supply {member}'s utility. "
            "Declare it once, in the `CollectiveUtility`."
            for member in declaration.tie_order
            if (utility := declaration.utilities[member]) is not None
            and f"utility_{member}" in self.functions
            and self.functions[f"utility_{member}"] is not utility
        )
        if errors:
            raise RegimeInitializationError(format_messages(errors))
        object.__setattr__(self, "members", declaration.tie_order)
        if declaration.objective is not None:
            object.__setattr__(self, "pareto_objective", declaration.objective)

    def _fail_if_egm_solver_has_no_margin_declaration(self) -> None:
        if self._accepts_margin_solver:
            return
        if isinstance(self.solver, _solvers.OneMarginSolver | _solvers.TwoMarginSolver):
            raise RegimeInitializationError(
                "EGM-family solvers require regime-owned margin declarations: use "
                "ConsumptionSavingsRegime for a OneMarginSolver or "
                "NestedConsumptionSavingsRegime for a TwoMarginSolver."
            )

    def _validate_finalized_structure(self, *, regime_name: RegimeName) -> None:
        """Validate subclass-owned structure after model-level slots are merged."""
        _ = regime_name

    def get_koopmans_aggregator(
        self,
        phase: Literal["solve", "simulate"] = "solve",
    ) -> UserFunction | frozendict[str, UserFunction] | None:
        """Get the Bellman aggregator this phase runs.

        Args:
            phase: Which variant to use when the declaration is `Phased`.

        Returns:
            The aggregator, each member's aggregator by member name when the
            declaration is keyed by member, or `None` when the regime declares
            none (a terminal regime, or one taking the model-level value).

        """
        value, _ = resolve_koopmans_aggregator(
            declaration=self.koopmans_aggregator, phase=phase
        )
        return value

    def get_objective_aggregator(
        self,
        phase: Literal["solve", "simulate"] = "solve",
    ) -> UserFunction | None:
        """Get the aggregator this phase chooses actions with, if separate.

        Args:
            phase: Which variant to use when the objective is `Phased`.

        Returns:
            The objective aggregator of a `Decoupled` declaration, or `None`
            when the Koopmans aggregator also chooses.

        """
        _, objective = resolve_koopmans_aggregator(
            declaration=self.koopmans_aggregator, phase=phase
        )
        return objective

    def get_all_functions(
        self,
        *,
        phase: Literal["solve", "simulate"] = "solve",
        law: RegimeLaw | None = None,
    ) -> frozendict[str, UserFunction]:
        """Get all regime functions including utility, constraints, and transitions.

        Collect functions from four sources:

        - `self.functions` (utility and helpers)
        - `self.constraints`
        - state transitions from `self.state_transitions`
        - the regime transition (`law`, keyed as `"next_regime"`, or
          `"next_regime__<target>"` per target)

        For `Phased` entries, the variant matching `phase` is used. A
        carried-state declaration in `states` (`Phased(solve=...,
        simulate=Grid)`) contributes its `solve` variant as a derived
        function under the state's name and its law of motion under
        `next_<name>`, mirroring how ordinary state transitions are keyed.

        Args:
            phase: Which variant to use for phase-variant entries.
            law: The law the model binds for this regime from its edges
                (`model.graph.laws[name]`). Without
                one the regime's state laws are collected and no regime
                transition; a terminal law contributes neither.

        Returns:
            Read-only mapping of all regime functions.

        """

        result: dict[str, UserFunction] = {
            name: _resolve_phase_variant(value=func, phase=phase)
            for name, func in self.decomposed_functions.items()
        }
        for name, spec in self.states.items():
            if isinstance(spec, Phased) and callable(spec.solve):
                # Carried state: the solve variant is its derived-function
                # imputation; the law of motion is its regular
                # `state_transitions` entry, collected below.
                result[name] = cast("UserFunction", spec.solve)
        result |= cast("Mapping[str, UserFunction]", self.decomposed_constraints)
        if law is None or not law.terminal:
            joint_output_names = frozenset(
                state_name
                for kernels in self.joint_transitions.values()
                for raw in kernels.values()
                for joint in (
                    (raw.solve if phase == "solve" else raw.simulate)
                    if isinstance(raw, Phased)
                    else raw,
                )
                for state_name in cast("JointTransition", joint).outputs
            )
            collected = collect_state_transitions(
                states=frozendict(self.states),
                state_transitions=frozendict(
                    {
                        state: frozendict(law) if isinstance(law, Mapping) else law
                        for state, law in self.state_transitions.items()
                    }
                ),
                joint_output_names=joint_output_names,
                phase=phase,
            )
            result |= {
                name: _resolve_phase_variant(value=func, phase=phase)
                for name, func in collected.items()
            }
            transition = None if law is None else law.decomposed_transition
            if isinstance(transition, Phased):
                transition = (
                    transition.solve if phase == "solve" else transition.simulate
                )
            if isinstance(transition, Mapping):
                # Per-target regime transition: one entry per declared target,
                # mirroring how per-target state laws are keyed.
                for target_regime_name, cell in transition.items():
                    result[f"next_regime__{target_regime_name}"] = cast(
                        "UserFunction", cell
                    )
            elif transition is not None:
                result["next_regime"] = cast("UserFunction", transition)
        normalized = normalize_constraints(
            constraints=resolved_constraint_declarations(
                constraints=self.decomposed_constraints
            )
        )
        for name, constraint in normalized.items():
            if isinstance(constraint.declaration, _PostDecisionLowerBound) and callable(
                constraint.declaration.lower_bound
            ):
                result[name] = constraint.as_function(
                    pool=frozendict(result),
                    roles=regime_roles(regime=self, phase=phase),
                )
        return frozendict(result)

    def _augment_phase_functions(
        self, functions: frozendict[FunctionName, UserFunction]
    ) -> frozendict[FunctionName, UserFunction]:
        """Add internal functions required by a specialized regime declaration."""
        return functions

    def _restore_floor_sources(
        self,
        engine_functions: frozendict[FunctionName, UserFunction | Phased | None],
    ) -> frozendict[FunctionName, UserFunction | Phased | None]:
        """Keep original declarations behind the engine's scalar checked views."""
        restored = dict(engine_functions)
        for name, producer in engine_functions.items():
            raw = self.functions.get(name)
            if (
                callable(producer)
                and get_floor_source(function=cast("UserFunction", producer)) is raw
            ) or (
                isinstance(producer, Phased)
                and isinstance(raw, Phased)
                and all(
                    current is declared
                    or (
                        callable(current)
                        and get_floor_source(function=cast("UserFunction", current))
                        is declared
                    )
                    for current, declared in (
                        (producer.solve, raw.solve),
                        (producer.simulate, raw.simulate),
                    )
                )
            ):
                restored[name] = raw
        return frozendict(restored)

    def with_engine_functions(
        self,
        *,
        engine_functions: Mapping[FunctionName, UserFunction | Phased | None],
        **other_slots: Unpack[_SlotsBesideFunctions],
    ) -> Regime:
        """Overlay engine-composed functions without disturbing the declarations.

        Regime building reads a regime's functions through
        `decomposed_functions`, composes more of them, and hands the result
        back. Writing that result straight into `functions` would put the
        decomposition where the declaration was, and the `CollectiveUtility`
        would be gone. This writes back by provenance instead: an entry the declaration
        produced is the declaration's, and is left to it; everything else is
        the engine's, and is overlaid on the slot the author wrote.

        Args:
            engine_functions: The complete mapping the engine intends the
                regime's `decomposed_functions` to be.
            **other_slots: Further slots to replace, as `replace` takes them.

        Returns:
            A new regime carrying the engine's additions, whose declarations
            are the ones this regime was written with.

        Raises:
            RegimeInitializationError: If the engine mapping rewrites a
                member's declared utility, replaces a declaration object,
                or does not reproduce what the resulting regime decomposes to.
        """
        declaration = self.functions.get("utility")
        engine_functions = self._restore_floor_sources(frozendict(engine_functions))
        expected_function_names = frozenset(engine_functions)
        generated = generated_floor_names(self.constraints)
        # Which bound is refused first: sorted at the message boundary.
        for target in sorted(generated):
            if (
                target in engine_functions
                and engine_functions[target] is not self.decomposed_functions[target]
            ):
                raise RegimeInitializationError(
                    f"Borrowing bound '{target.removesuffix('_lower')}' owns "
                    f"'{target}'; the engine mapping supplies a different producer."
                )
        engine_functions = frozendict(
            {
                name: func
                for name, func in engine_functions.items()
                if name not in generated
            }
        )
        if not isinstance(declaration, CollectiveUtility):
            return self.rebuild(functions=engine_functions, **other_slots)

        if "utility" in engine_functions:
            raise RegimeInitializationError(
                "The engine mapping supplies a plain 'utility' for a regime "
                "whose utility is a `CollectiveUtility`. Writing it back "
                "would replace the members' utilities by a single utility."
            )
        declared_bodies = frozendict(
            {
                f"utility_{member}": body
                for member in declaration.tie_order
                if (body := declaration.utilities[member]) is not None
            }
        )
        errors = tuple(
            f"The engine mapping supplies a different body for {name!r}, which "
            "this regime's `CollectiveUtility` declares. A member's utility is "
            "hers to declare."
            for name in (f"utility_{member}" for member in declaration.tie_order)
            if name in declared_bodies
            and name in engine_functions
            and engine_functions[name] is not declared_bodies[name]
        )
        if errors:
            raise RegimeInitializationError(format_messages(errors))
        overlay = frozendict(
            {
                name: func
                for name, func in engine_functions.items()
                if name not in declared_bodies
            }
        )

        raw = {
            name: func
            for name, func in self.functions.items()
            if name not in declared_bodies
        }
        written = self.rebuild(functions=frozendict({**raw, **overlay}), **other_slots)
        disagreement = sorted(
            expected_function_names ^ set(written.decomposed_functions)
        )
        if disagreement:
            raise RegimeInitializationError(
                f"Writing the engine mapping back would not reproduce it: "
                f"{disagreement} appears on one side only. The write-back "
                "overlays engine additions on the declarations, so it can add "
                "a function but never drop what a declaration produces."
            )
        return written

    def rebuild(self, **kwargs: Unpack[RegimeReplacement]) -> Regime:
        """Rebuild engine declarations, filtering removed names in the saved layout.

        A transformation adding names supplies their full layout. Validate it
        before the new regime can run any nested lowering or validation.
        """
        layouts: RegimeReplacement = {
            **self._rebuilt_states(kwargs),
            **self._rebuilt_actions(kwargs),
            **self._rebuilt_constraints(kwargs),
        }
        return dataclasses.replace(self, **{**kwargs, **layouts})

    def _rebuilt_states(self, kwargs: RegimeReplacement) -> RegimeReplacement:
        """The rebuilt states and their layout, if `kwargs` replaces the states."""
        if "states" not in kwargs:
            return {}
        states, order = _rebuilt_layout(
            slot=frozendict(kwargs["states"]),
            order=kwargs.get("state_order"),
            previous=self.state_order,
            kind="states",
        )
        return {"states": states, "state_order": order}

    def _rebuilt_actions(self, kwargs: RegimeReplacement) -> RegimeReplacement:
        """The rebuilt actions and their layout, if `kwargs` replaces the actions."""
        if "actions" not in kwargs:
            return {}
        actions, order = _rebuilt_layout(
            slot=frozendict(kwargs["actions"]),
            order=kwargs.get("action_order"),
            previous=self.action_order,
            kind="actions",
        )
        return {"actions": actions, "action_order": order}

    def _rebuilt_constraints(self, kwargs: RegimeReplacement) -> RegimeReplacement:
        """The rebuilt constraints and their layout, if `kwargs` replaces them."""
        if "constraints" not in kwargs:
            return {}
        constraints, order = _rebuilt_layout(
            slot=frozendict(kwargs["constraints"]),
            order=kwargs.get("constraint_order"),
            previous=self.constraint_order,
            kind="constraints",
        )
        return {"constraints": constraints, "constraint_order": order}

    def replace(self, **kwargs: Unpack[RegimeReplacement]) -> Regime:
        """Replace the attributes of the regime.

        A new states, actions or constraints mapping declares a new order unless
        a nonempty layout is supplied alongside it. Direct `dataclasses.replace`
        inherits the previous layout. When changing keys, use this method or
        pass the corresponding order to `dataclasses.replace` as well.

        Replacing a slot that carries a `CollectiveUtility` replaces the
        declaration itself, and the members are derived again from what the
        new slot says. `members` and `pareto_objective` are those
        derived values, so naming one here is an error: they are read off a
        regime, never written to it.

        Args:
            **kwargs: Keyword arguments to replace the attributes of the regime.

        Returns:
            A new regime with the replaced attributes.

        """
        # A new mapping declares a new order unless a layout is supplied with it.
        fresh_layouts: RegimeReplacement = {
            **({"state_order": ()} if "states" in kwargs else {}),
            **({"action_order": ()} if "actions" in kwargs else {}),
            **({"constraint_order": ()} if "constraints" in kwargs else {}),
        }
        try:
            return dataclasses.replace(self, **{**fresh_layouts, **kwargs})
        except (TypeError, ValueError) as e:
            raise RegimeInitializationError(
                f"Failed to replace attributes of the regime. The error was: {e}"
            ) from e


def _rebuilt_layout[V](
    *,
    slot: frozendict[str, V],
    order: tuple[str, ...] | None,
    previous: tuple[str, ...],
    kind: str,
) -> tuple[frozendict[str, V], tuple[str, ...]]:
    """Return a rebuilt slot and its layout, keeping the saved order of its names.

    Without a supplied `order`, the names of `previous` still in `slot` keep
    their place; a name it lacks makes the layout incomplete.
    """
    layout = (
        tuple(name for name in previous if name in slot) if order is None else order
    )
    if len(layout) != len(slot):
        raise RegimeInitializationError(
            f"Rebuilding {kind} requires a complete layout."
        )
    return slot, layout


def decompose_functions(
    functions: Mapping[FunctionName, FunctionEntry],
) -> frozendict[FunctionName, UserFunction | Phased | None]:
    """Replace a `CollectiveUtility` by one utility entry per member.

    Args:
        functions: A regime's `functions` as declared.

    Returns:
        The same mapping with any `CollectiveUtility` under `"utility"`
        replaced by one `utility_<s>` entry per member, emitted in the
        declaration's `tie_order` so that the result does not depend on
        the order the entries reached the regime in. A member whose body
        is delegated keeps the entry the mapping already carries. A mapping
        declaring no `CollectiveUtility` is returned with the same entries, which
        makes the transformation idempotent.
    """
    declaration = functions.get("utility")
    if not isinstance(declaration, CollectiveUtility):
        return frozendict(
            {
                name: cast("UserFunction | Phased | None", func)
                for name, func in functions.items()
            }
        )
    member_entries = {f"utility_{member}" for member in declaration.utilities}
    decomposed: dict[FunctionName, UserFunction | Phased | None] = {
        name: cast("UserFunction | Phased | None", func)
        for name, func in functions.items()
        if name != "utility" and name not in member_entries
    }
    for member in declaration.tie_order:
        entry = f"utility_{member}"
        utility = declaration.utilities[member]
        if utility is None:
            # A delegated body that never arrived leaves no entry at all, so
            # completeness reports it by name when the model finalizes.
            if entry in functions:
                decomposed[entry] = cast(
                    "UserFunction | Phased | None", functions[entry]
                )
            continue
        decomposed[entry] = cast("UserFunction | Phased | None", utility)
    return frozendict(decomposed)


def generated_floor_names(
    constraints: Mapping[FunctionName, ConstraintEntry],
) -> frozenset[FunctionName]:
    """Return the `<name>_lower` functions that lower bounds in `constraints` own."""
    return frozenset(
        f"{name}_lower"
        for name, constraint in constraints.items()
        if isinstance(constraint, _PostDecisionLowerBound)
        and callable(constraint.lower_bound)
    )


def decompose_constraints(
    constraints: Mapping[FunctionName, ConstraintEntry],
) -> frozendict[FunctionName, ConstraintLike | Phased | None]:
    """Return a regime's constraints in the form the engine evaluates.

    Args:
        constraints: A regime's `constraints` as declared.

    Returns:
        The same constraints, with every post-decision lower bound whose bound
        is a function naming the target `<name>_lower` that publishes it.
    """
    return frozendict(
        {
            name: (
                dataclasses.replace(constraint, lower_target=f"{name}_lower")
                if isinstance(constraint, _PostDecisionLowerBound)
                and callable(constraint.lower_bound)
                else cast("ConstraintLike | Phased | None", constraint)
            )
            for name, constraint in constraints.items()
        }
    )


def _resolve_phase_variant(
    *, value: UserFunction | Phased | None, phase: Literal["solve", "simulate"]
) -> UserFunction:
    """Return the variant of a possibly `Phased` entry that applies in `phase`."""
    if isinstance(value, Phased):
        value = value.solve if phase == "solve" else value.simulate
    return cast("UserFunction", value)
