"""Published continuous-action policy for off-grid EGM forward simulation.

A plain EGM regime publishes one row, its solved points over liquid wealth. The text
below describes the DC-EGM rows, which carry further axes and conditions.

The DC-EGM solve recovers the optimal continuous action off the action grid:
Euler inversion plus the upper envelope give it exactly at each node of the
endogenous (resources-space) grid. `EGMSimPolicy` is the per-period snapshot of
those nodes — a refined off-grid policy interpolant under the selected envelope
convention, which a simulated agent's continuous action *could* be read from
at its resources, rather than an argmax snapped to the action grid. Between
nodes the read carries the interpolation error of a finite row; the envelope
gate below buys branch faithfulness at the switches, not exactness within a
branch.

A requesting solve can retain it alongside the value-function arrays. Forward
simulation requests it only for a regime whose declared route names this class
as its `payload_type` (`SimulationPhase.replay_route`): the agent's row —
indexed by
its discrete states — is interpolated at the agent's resources, replacing the
action-grid argmax value of the continuous action, subject to a post-read
feasibility check (in-support, finite, positive, within the intrinsic budget).

Regimes with discrete actions publish one conditional row per discrete-action
combination — value and policy per branch, on that branch's own endogenous
grid. Simulation then *re-decides* the branch at the agent's state: each
branch's conditional value is interpolated at that branch's own resources
(discrete-only constraints mask infeasible branches to `-inf`), the feasible
branch of highest interpolated value wins, and only the winner's policy is
read. The value read uses the cubic Hermite interpolant with the
`marginal_utility` row supplied as the node-slope input (the economic marginal
at each node, Fritsch-Carlson-limited inside the interpolant) — the same
convention the solve uses to publish values — so the ranking the re-decision
sees is the ranking the solve convention implies.

The gate exists because the stored rows are the **solve-phase** optimum of
one conditional problem each, and a read is faithful only where the rows
carry the coordinates and branch topology they are interpolated over. Kept on
the grid-argmax path:
- regimes with any `Phased` declaration — a phase-variant utility, budget,
  transition, or state domain (not only `W`, e.g. naive present bias) makes
  the stored policy solve the wrong simulate-phase FOC or puts the policy
  rows on the wrong coordinates;
- every currently shipped upper-envelope backend — none has yet passed the
  crossing- and support-completeness contract required by the read. FUES can merge
  branches when its slope heuristic misses a switch; RFC and LTM leave
  switches between retained nodes; and the exact backend does not yet publish
  a support verdict for compacted gaps;
- regimes with a passive continuous state — each row is the envelope policy
  conditional on one passive node, so blending rows across a passive-dimension
  branch switch would read an action from neither branch;
- regimes with a continuous stochastic-process state whose nodes arrive as
  runtime params or whose law is state-conditioned. A process with fixed,
  unconditioned nodes is a node-valued row axis; an off-node simulated value
  blends its two bracketing node rows linearly in the node coordinate, the
  rule the process's transition weights follow off node;
- asset-row DC-EGM regimes (a savings-stage function reads the Euler state) —
  the per-node solve publishes one point per exogenous asset node, not a
  crossing-complete row, so interpolating across nodes would mix branches;
- regimes with EV1 taste shocks, whose realized draws perturb the decision.
Publishing per-passive-node conditional values and re-deciding across those
axes the way the discrete-action axis already is lifts the passive and
asset-row exclusions (the tracked follow-up).

Unlike the rolling `EGMCarry` (the cross-period continuation channel, overwritten
each period), this is retained only when inspection or an eligible simulation
read requests it. Its rows are shared with the period's carry; only the `policy`
row is additional state.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

import jax
from beartype.vale import Is

from _lcm.egm.outer_replay_capability import OuterReplayCapability
from lcm.typing import ActionName, FloatND, IntND, StateName
lazy from _lcm.typing import PytreeChild

if TYPE_CHECKING:
    from _lcm.execution.output_layout import OutputRoleLeaf
else:
    lazy from _lcm.execution.output_layout import OutputRole, StateAxesLeading

    # Resolve roles after core_program has finished importing the policy types.
    type OutputRoleLeaf = Annotated[
        object, Is[lambda role: isinstance(role, OutputRole | StateAxesLeading)]
    ]


@dataclass(frozen=True, kw_only=True)
class EGMSimPolicy:
    """Per-regime refined continuous-action policy on the resources grid.

    Leading axes match the regime's combo layout (discrete states, then passive
    states, then discrete actions, as in `EGMCarry`); the trailing axis is the
    static refined-grid length. All rows are NaN-padded in lockstep in the tail,
    except dead rows (an infeasible combo, or one whose continuation is `-inf` at
    every candidate): they carry the finite placeholder grid `0, 1, ..., n_pad - 1`
    and policy `0.0` across every slot, with value `-inf`.

    A row whose upper envelope reports no read support (an interior coverage
    gap: NaN-dead candidates or a finite value decrease split the segment
    chain, so a linear read would bridge the gap with fabricated values) is
    published fully NaN — the simulation's acceptance check then rejects it
    and falls back to the grid-argmax decision. The solve-side carry keeps
    its compacted rows; only the published read fail-closes.
    """

    endog_grid: FloatND
    """Endogenous grid in resources space, NaN-padded in the tail.

    Shared with the period's `EGMCarry.endog_grid`; weakly ascending per row.
    Dead rows carry the finite placeholder `0, 1, ..., n_pad - 1` instead.
    The off-grid read requires duplicated one-sided records at every switch
    and an explicit support verdict for every compacted gap. No shipped
    envelope currently proves both properties, so every backend remains on the
    grid-argmax simulation path.
    """

    policy: FloatND
    """Optimal continuous action at `endog_grid`.

    NaN on padding slots; `0.0` across every slot of a dead row.
    """

    value: FloatND
    """Conditional value at `endog_grid` (NaN on padding slots).

    Shared with the period's `EGMCarry.value`: the row's combo-conditional
    value function on the refined resources grid. Simulation compares the
    interpolated conditional values across discrete-action rows to re-decide
    the branch at the agent's state.
    """

    marginal_utility: FloatND
    """Marginal utility at `endog_grid` (NaN on padding slots).

    Shared with the period's `EGMCarry.marginal_utility`: the economic
    marginal `u'(c)` at each node — the value row's slope by the envelope
    theorem at solve nodes. Simulation passes it as the slope input of the
    cubic Hermite value read (Fritsch-Carlson-limited inside the
    interpolant), matching the interpolation convention the solve publishes
    values under.
    """

    row_discrete_state_names: tuple[StateName, ...] = ()
    """Names of the leading discrete-state row axes, in axis order."""

    row_passive_state_names: tuple[StateName, ...] = ()
    """Names of the passive continuous-state row axes, after the discrete
    states."""

    row_discrete_action_names: tuple[ActionName, ...] = ()
    """Names of the discrete-action row axes, after the passive states."""


_EGM_SIM_POLICY_ARRAY_FIELDS = ("endog_grid", "policy", "value", "marginal_utility")
_EGM_SIM_POLICY_STATIC_FIELDS = (
    "row_discrete_state_names",
    "row_passive_state_names",
    "row_discrete_action_names",
)

# The row-axis names an `EGMSimPolicy` keeps as pytree aux data, in
# `_EGM_SIM_POLICY_STATIC_FIELDS` order.
type _EGMSimPolicyAux = tuple[
    tuple[StateName, ...], tuple[StateName, ...], tuple[ActionName, ...]
]


def _flatten_egm_sim_policy(
    policy: EGMSimPolicy,
) -> tuple[tuple[PytreeChild, ...], _EGMSimPolicyAux]:
    children = tuple(getattr(policy, name) for name in _EGM_SIM_POLICY_ARRAY_FIELDS)
    aux = tuple(getattr(policy, name) for name in _EGM_SIM_POLICY_STATIC_FIELDS)
    return children, aux


# keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node
def _unflatten_egm_sim_policy(
    aux: _EGMSimPolicyAux,
    children: tuple[PytreeChild, ...],
) -> EGMSimPolicy:
    return _assemble_egm_sim_policy(aux=aux, children=children)


def _assemble_egm_sim_policy(
    *, aux: _EGMSimPolicyAux, children: tuple[PytreeChild | OutputRoleLeaf, ...]
) -> EGMSimPolicy:
    """Set the policy's fields in flatten order, bypassing its checked constructor."""
    policy = object.__new__(EGMSimPolicy)
    for name, child in zip(_EGM_SIM_POLICY_ARRAY_FIELDS, children, strict=True):
        object.__setattr__(policy, name, child)
    for name, value in zip(_EGM_SIM_POLICY_STATIC_FIELDS, aux, strict=True):
        object.__setattr__(policy, name, value)
    return policy


jax.tree_util.register_pytree_node(
    EGMSimPolicy, _flatten_egm_sim_policy, _unflatten_egm_sim_policy
)


def egm_sim_policy_role_tree(
    *,
    row: OutputRoleLeaf,
    row_discrete_state_names: tuple[StateName, ...],
    row_passive_state_names: tuple[StateName, ...],
    row_discrete_action_names: tuple[ActionName, ...],
) -> EGMSimPolicy:
    """Build an `EGMSimPolicy`-shaped tree of output roles.

    A kernel declares its policy outputs with the same pytree structure as the
    policy it publishes, row names included: one role for each of the four
    refined-grid rows. The leaves are role declarations rather than arrays, so
    the tree is assembled field by field rather than through the
    runtime-checked constructor.
    """
    return _assemble_egm_sim_policy(
        aux=(
            row_discrete_state_names,
            row_passive_state_names,
            row_discrete_action_names,
        ),
        children=(row, row, row, row),
    )


@dataclass(frozen=True, kw_only=True)
class NBEGMGridPolicy:
    """Inner NBEGM action on the regime state grid.

    A standalone ride-along NB-EGM regime retains it as its simulation policy,
    read at each agent's realized state (`NBEGMPolicyRead`). A nested outer
    solver stacks one instance per candidate before publishing the joint replay
    payload. The solved value goes with the action: a smooth solve retains `value`,
    and a discrete inner envelope retains every branch's conditional action and
    value instead.
    """

    action: FloatND
    """Collapsed optimal inner action, aligned with ``state_names`` axes."""

    state_names: tuple[StateName, ...]
    """State-grid axis names in the array order of ``action``."""

    branch_inner_action: FloatND | None = None
    """Shape ``(n_discrete, *state_shape)`` before the branch upper envelope."""

    branch_value: FloatND | None = None
    """Conditional values on exactly the same branch/state axes."""

    branch_discrete_actions: IntND | None = None
    """Exact code matrix of shape ``(n_discrete, n_discrete_actions)``."""

    discrete_action_names: tuple[ActionName, ...] = ()
    """Columns of ``branch_discrete_actions`` in declared product order."""

    value: FloatND | None = None
    """The period's solved value, shape ``(*state_shape, 1)`` with its member axis.

    Absent with discrete actions, whose ``branch_value`` holds the values."""

    jumps: FloatND | None = None
    """Liquid positions of the declared jumps, shape ``(*other_state_shape, n_jumps)``.

    A state at or above a position lies above that jump. Absent if the solver
    publishes no jump. Action and value are smooth in the liquid state only between
    two positions, so a read must not use nodes on both sides of one."""


@dataclass(frozen=True, kw_only=True)
class NNBEGMSimPolicy:
    """Candidate-aligned NNBEGM joint policies for forward replay.

    Candidate order is outer-major: the state-specific keeper first, then
    ``NNBEGM.outer_grid`` order; within each outer candidate, the inner
    solver's declared discrete Cartesian-product order. Continuous surfaces
    and represented solve values share that leading candidate axis. Discrete
    codes are exact metadata and are selected, never interpolated. Simulation
    retains this finite-set ordering and canonical-scores the complete selected
    tuple once.
    """

    candidate_inner_action: FloatND
    """Shape ``(n_candidates, *state_shape)`` in solve candidate order."""

    candidate_outer_target: FloatND
    """Outer post-decision target identity on the candidate/state axes.

    Read for its finiteness, which carries the solve's own drop of a candidate
    it could not reconstruct. An adjuster candidate's *value* comes from
    `outer_grid_values` instead: this surface is constant along the state axes,
    yet interpolating it returns the declared node only to within a rounding,
    and a target that is a node to within a rounding is not the node."""

    candidate_value: FloatND
    """Conditional solve value on exactly the same candidate/state axes."""

    outer_grid_values: FloatND
    """The declared outer search nodes, in solve candidate order.

    The adjuster candidates target these nodes exactly, so replay takes them
    from here rather than from an interpolated surface."""

    state_names: tuple[StateName, ...]
    """State-grid axis names following the leading candidate axis."""

    inner_action_name: ActionName
    outer_action_name: ActionName

    n_keeper_candidates: int
    """Number of leading candidates belonging to the state-specific keeper."""

    replay_capability: OuterReplayCapability
    """The solve's settled verdict on what this replay may assume.

    Carries the certified inverse of the declared outer map and the stock
    domain a recovered action must land in. Replay reads them here rather than
    certifying the map again, so an admission the solve made cannot be
    re-decided at a realized state."""

    candidate_discrete_actions: IntND | None = None
    """Exact shape ``(n_candidates, n_discrete_actions)`` code metadata."""

    discrete_action_names: tuple[ActionName, ...] = ()
    """Columns of ``candidate_discrete_actions`` in declaration order."""


# The axis names an `NBEGMGridPolicy` keeps as pytree aux data.
type _GridPolicyAux = tuple[tuple[StateName, ...], tuple[ActionName, ...]]


def _flatten_grid_policy(
    policy: NBEGMGridPolicy,
) -> tuple[tuple[PytreeChild, ...], _GridPolicyAux]:
    aux = (policy.state_names, policy.discrete_action_names)
    return (
        policy.action,
        policy.branch_inner_action,
        policy.branch_value,
        policy.branch_discrete_actions,
        policy.value,
        policy.jumps,
    ), aux


# keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node
def _unflatten_grid_policy(
    aux: _GridPolicyAux,
    children: tuple[PytreeChild, ...],
) -> NBEGMGridPolicy:
    state_names, discrete_action_names = aux
    policy = object.__new__(NBEGMGridPolicy)
    object.__setattr__(policy, "action", children[0])
    object.__setattr__(policy, "branch_inner_action", children[1])
    object.__setattr__(policy, "branch_value", children[2])
    object.__setattr__(policy, "branch_discrete_actions", children[3])
    object.__setattr__(policy, "value", children[4])
    object.__setattr__(policy, "jumps", children[5])
    object.__setattr__(policy, "state_names", state_names)
    object.__setattr__(policy, "discrete_action_names", discrete_action_names)
    return policy


# The static fields an `NNBEGMSimPolicy` keeps as pytree aux data: state names,
# inner and outer action names, keeper-candidate count, replay capability and
# discrete-action names.
type _NNBEGMPolicyAux = tuple[
    tuple[StateName, ...],
    ActionName,
    ActionName,
    int,
    OuterReplayCapability,
    tuple[ActionName, ...],
]


def _flatten_nnbegm_policy(
    policy: NNBEGMSimPolicy,
) -> tuple[tuple[PytreeChild, ...], _NNBEGMPolicyAux]:
    aux = (
        policy.state_names,
        policy.inner_action_name,
        policy.outer_action_name,
        policy.n_keeper_candidates,
        policy.replay_capability,
        policy.discrete_action_names,
    )
    return (
        policy.candidate_inner_action,
        policy.candidate_outer_target,
        policy.candidate_value,
        policy.outer_grid_values,
        policy.candidate_discrete_actions,
    ), aux


# keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node
def _unflatten_nnbegm_policy(
    aux: _NNBEGMPolicyAux,
    children: tuple[PytreeChild, ...],
) -> NNBEGMSimPolicy:
    (
        state_names,
        inner_action_name,
        outer_action_name,
        n_keeper_candidates,
        replay_capability,
        discrete_action_names,
    ) = aux
    policy = object.__new__(NNBEGMSimPolicy)
    object.__setattr__(policy, "candidate_inner_action", children[0])
    object.__setattr__(policy, "candidate_outer_target", children[1])
    object.__setattr__(policy, "candidate_value", children[2])
    object.__setattr__(policy, "outer_grid_values", children[3])
    object.__setattr__(policy, "candidate_discrete_actions", children[4])
    object.__setattr__(policy, "state_names", state_names)
    object.__setattr__(policy, "inner_action_name", inner_action_name)
    object.__setattr__(policy, "outer_action_name", outer_action_name)
    object.__setattr__(policy, "n_keeper_candidates", n_keeper_candidates)
    object.__setattr__(policy, "replay_capability", replay_capability)
    object.__setattr__(policy, "discrete_action_names", discrete_action_names)
    return policy


jax.tree_util.register_pytree_node(
    NBEGMGridPolicy, _flatten_grid_policy, _unflatten_grid_policy
)
jax.tree_util.register_pytree_node(
    NNBEGMSimPolicy, _flatten_nnbegm_policy, _unflatten_nnbegm_policy
)
