---
title: Solvers and capabilities
---

# Solvers and capabilities

All solver-related names live under `lcm.solvers`:

```python
from lcm.solvers import DCEGM, EGM, GridSearch, NBEGM, NEGM, NNBEGM
```

A solver object contains numerical configuration. Specialized economic roles are
declared on the regime.

## Regime pairing

| Regime declaration               | Accepted solver family                                     |
| -------------------------------- | ---------------------------------------------------------- |
| `Regime`                         | `GridSearch` or another non-margin `Solver`                |
| `ConsumptionSavingsRegime`       | `GridSearch` or `OneMarginSolver`: `EGM`, `DCEGM`, `NBEGM` |
| `NestedConsumptionSavingsRegime` | `GridSearch` or `TwoMarginSolver`: `NEGM`, `NNBEGM`        |

Collective regimes and transition-local `JointTransition` lotteries currently require
`GridSearch` or `FactoredGridSearch`. EV1 taste shocks are supported by `GridSearch` and `DCEGM`; `NEGM`,
`NBEGM`, and `NNBEGM` reject them. Model construction validates the concrete solver's
remaining prerequisites.

## Grid-search lottery contraction

`GridSearch(lottery_contraction=True)` sums a draw into the next-period value function
once per period when the draw only selects a slice of that value: its probabilities read
no state or action of the regime other than the drawn state itself, and no law of motion
reads the drawn value. Spousal income, a Markov health state or an income process are
typical cases. The solve then reads one pre-averaged value per candidate instead of
averaging over the draw at every state-action candidate. Values agree with the
per-candidate expectation to rounding relative to the largest next-period value
magnitude across the draws, not relative to the expectation itself: with large
cancelling values, either summation order can lose a small term. The contraction applies
only under the linear expectation, and not to a stochastic process whose nodes come
from runtime parameters. A next-period
value of `+inf` is outside the supported domain: where one meets an infeasible `-inf`
across draws, the contracted read is `-inf`, while per-draw enumeration gives NaN.

The simulation and the public `Model.lookup_policy`, which runs the simulation's
decision, contract the same draws as the solve, with one exception: a stochastic process
whose probabilities read the agent's current value. A simulated value may lie between
the process's nodes, and which draws are contracted is fixed when the simulation is
built, so this process draw stays enumerated in the simulation for every agent, even
for one exactly on a node. Other eligible draws in the same continuation are still
contracted. Where no such process draw is contracted in the solve, the simulation
maximizes the Q the solve maximized, cancelling values included. Where one is, the
simulated choice can differ from the solve's by more than a tie with cancelling values,
even at a node.

The contraction applies in every kernel of a regime that declares it: the ordinary one,
the separation and consent queries that solve a regime with a composition action, and a
collective regime's, where each member's value is contracted on its own. A query
evaluates its regime at projected states, so, like the simulation, it keeps a process
draw whose probabilities read the current value enumerated. It binds the current
shocks per row after building its tables, so it also keeps a draw whose probabilities
read a current shock, directly or through a helper. The query of a composition action
reads its regime's own kernel, so a regime with a composition action keeps such a draw
there too; a regime without one sums it. A query also keeps every draw toward a target
whose `off_grid="raise"` landings it counts on the nodes.

A regime with a gated edge contracts nothing in either phase.

The contraction is off by default, and off it leaves every program unchanged. The
ordinary kernel builds its table inside its tile loops, and on GPU the compiler does not
hoist it out of them, so it is rebuilt for every cell, action and agent tile. A period
solved in a few wide tiles gains, while one split into many narrow tiles, as fixed
`axis_widths` or unbudgeted widths can force, loses. A query builds each table once per
call, before its loops, and so trades compile time and host memory for solve time: in a
model with composition actions and collective regimes, whose queries each prepare their
own tables, compile time and host memory rise while each period can solve faster.

(grid-search-action-refinement)=
## Grid-search action refinement

`GridSearch(action_refinement_steps=n)` improves the continuous actions between the
points of their grids. The default, 0, chooses every action from its grid.

At each state, the solver first searches the whole action grid. It then searches each
continuous action between the chosen point and its two neighbours on the grid. Discrete
actions stay as the grid search chose them. Each step evaluates the action value halfway
between the points around the best one found so far, and keeps the best point. After `n`
steps the points are `2 ** n` times closer than on the grid.

**What you can rely on:**

- The value function, the simulation and `Model.lookup_policy` run the same search, so
  an agent's simulated action is the one its value belongs to. `lookup_policy` with
  `action_grids` searches between the points you give it.
- The refined action satisfies the constraints. If a constraint binds between two grid
  points, the search moves to the boundary from the feasible side.
- The value is never below the value on the grid. If the search finds nothing better,
  the grid point stays.
- Several continuous actions are searched jointly. This matters if they share a
  constraint such as `consumption + investment <= wealth`: where it binds, neither
  action can rise alone, and a search over one action at a time would stop.

**When to use it:** The search finds the best action between the neighbours if the
action value has a single peak there. Consumption and saving with a smooth utility
function is the typical case. If the action value has jumps or several peaks between two
grid points, for example because of a means test, use a finer grid instead. The search
also cannot leave the interval around the grid's best action, so the grid has to be fine
enough to find the right peak and the right discrete action. A state at which no grid
point is feasible stays infeasible, even if a point between two grid points is feasible.

**What it costs:** With `d` continuous actions, each state needs `(2 * n + 3) ** d` more
evaluations of the action value. With `n = 6` that is 15 evaluations for one continuous
action, 225 for two and 3375 for three. The grid search itself needs as many as there
are combinations of actions on the grid. The refinement does not store values for the
action grid, and it is part of the program whose memory the solver plans.

The option is refused when the model is built if a regime

- has no continuous action, or only one combination of actions,
- has taste shocks, which need the best continuous action for every discrete action,
- has a `Decoupled` aggregator,
- has a composition action or is evaluated by one, because these compare values on the
  action grid,
- divides its actions over several devices with `ExecutionConfig.action_partitions`,
- can move to a state whose grid has `off_grid="raise"`, because the solve checks this
  at the points of the action grid only, or
- combines a gated edge with a sharded state that never changes.

`FactoredGridSearch` does not take the option.

## Capability table

<!-- capability tables: rendered, do not edit by hand -->

| Solver               | Required declaration                                         | Problem shape                                                                | Hard prerequisites and supported constraints                                                                                                                                                                                                 | Main tradeoff                                                                                                   |
| -------------------- | ------------------------------------------------------------ | ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `GridSearch`         | Regime or a specialized regime                               | General discrete-continuous action product                                   | Ordinary callable constraints; EV1 taste shocks; transition-local joint lotteries                                                                                                                                                            | Broad representation; eligible hard-max routes stream actions, while EV1 reductions use dense actions           |
| `FactoredGridSearch` | Regime or a specialized regime                               | General discrete-continuous action product                                   | Constructs the IR lowers (`UnsupportedModelError` names any other); EV1 taste shocks with one member; several members; transition-local joint lotteries; composition actions under PCOnActions, PCOnWeight or Consent                        | Narrow tables and early expectations from exact rewrites; the first solve plans and compiles every period group |
| `EGM`                | ConsumptionSavingsRegime with one LiquidMargin               | Smooth concave one-state/one-action cash-on-hand problem                     | One continuous state and action; no discrete/process axes; identity resources; additive continuation; provable post-decision lower bound                                                                                                     | Narrow structural contract with no upper envelope                                                               |
| `DCEGM`              | ConsumptionSavingsRegime with one LiquidMargin               | One liquid Euler margin and optional discrete choice                         | Valid resources and post-decision roles; lower bound; supported passive states and continuation layout; EV1 taste shocks; no finite NNBEGM successor regime                                                                                  | Constrained candidates and upper envelope; simulation may re-optimize on the action grid                        |
| `NBEGM`              | ConsumptionSavingsRegime with one LiquidMargin               | Supported declared kinks, jumps, hard boundaries or smooth discrete branches | Supported case-piece or piecewise-affine declaration; proven constraint routes; nonlinear CE only on eligible ride-along routes; no EV1 taste shocks; marginal donation only on an unsharded self-carry main program with eligible ownership | Preserves declared topology; structural probes and candidate geometry add cost                                  |
| `NEGM`               | NestedConsumptionSavingsRegime with liquid and outer margins | DCEGM inner solve conditional on a finite outer grid                         | Inner DCEGM contract plus outer state/action, post-decision, no-adjustment and cost roles; no EV1 taste shocks                                                                                                                               | Exact relative to the outer candidate set; retained candidates can dominate memory                              |
| `NNBEGM`             | NestedConsumptionSavingsRegime with liquid and outer margins | NBEGM inner solve inside a finite or adaptive outer search                   | Inner NBEGM contract plus compatible outer search and branch aggregation; no EV1 taste shocks                                                                                                                                                | Declared budget topology inside each outer candidate adds structural and computational cost                     |

## Execution axes

| Solver               | Reduced axes                            | Tiled axes                                              | Host axes         | Host-repeated programs             | Donation candidates | EV1 taste shocks | Nonlinear CE | Several members |
| -------------------- | --------------------------------------- | ------------------------------------------------------- | ----------------- | ---------------------------------- | ------------------- | ---------------- | ------------ | --------------- |
| `GridSearch`         | `action_product`                        | `cell`                                                  | —                 | —                                  | —                   | Yes              | Yes          | Yes             |
| `FactoredGridSearch` | `action_product`                        | —                                                       | —                 | —                                  | —                   | Yes              | Yes          | Yes             |
| `EGM`                | —                                       | —                                                       | —                 | —                                  | —                   | No               | No           | No              |
| `DCEGM`              | `stochastic_node`                       | `cell`, `savings_point`, `euler_point`, `envelope_cell` | —                 | —                                  | —                   | Yes              | No           | No              |
| `NBEGM`              | `stochastic_node`, `interval`, `branch` | `cell`                                                  | —                 | —                                  | `main`              | No               | Yes          | No              |
| `NEGM`               | `stochastic_node`, `outer_candidate`    | `cell`, `savings_point`, `euler_point`, `envelope_cell` | —                 | —                                  | —                   | No               | No           | No              |
| `NNBEGM`             | `stochastic_node`, `interval`, `branch` | `cell`                                                  | `outer_candidate` | `adjuster:main`, `adjuster:replay` | —                   | No               | Yes          | No              |

<!-- end capability tables -->

Potential axes depend on the selected solver configuration. Model construction accepts
only axes declared by its actual programs; these tables do not waive structural
validation. Host-repeated programs may contain planned compiled cores. Regime submesh
placement and simulation agent tiling are separate execution policies.

(unsupported-solver-combinations)=
## Unsupported combinations

A `DCEGM` regime cannot be followed by a non-terminal regime solved by `NNBEGM` with a
`FiniteOuterGrid`. Simulating the DCEGM regime would evaluate actions whose next-period
states lie outside the domain the NNBEGM regime was solved on. `Model(...)` therefore
refuses the pairing with a `ModelInitializationError`. Solve the preceding regime with
one of:

- `NBEGM` or `GridSearch`
- `NNBEGM`, declaring the regime as a `NestedConsumptionSavingsRegime`

An `NBEGM` regime whose only state is its liquid state cannot be followed by a regime
that does not carry that state, such as a terminal regime without states. `Model(...)`
refuses the pairing with a `RegimeInitializationError`. There are three alternatives:

- Solve the regime with `DCEGM`.
- Solve it with `GridSearch` and add the borrowing limit as a constraint, for example
  `savings >= 0`. `GridSearch` has no savings grid to take the limit from. Remove
  `inverse_marginal_utility` if the regime declares it, because `GridSearch` does not
  read it.
- Give the next regime the liquid state and let its utility read it, for example as
  `value + 0.0 * liquid`. `Model(...)` refuses a state that nothing reads.

An `NBEGM` regime with a further state may be followed by a terminal regime without
states.

(current-iid-egm)=
## Named current-IID shocks in endogenous-grid regimes

A `ShockGroup` named in `Regime(shocks=...)` by a regime solved with `DCEGM`, `NBEGM`,
`NEGM` or `NNBEGM` is solved on the node-state axis: each shock of the group is an
internal IID node state of every regime that reads the group, `GridSearch` readers
included, and the continuation integrates that axis with the rule's weights. Every
shape the node-state route supports is therefore supported with `shocks=` too: several
states, deterministic discrete states carried into the terminal, discrete actions,
chains of endogenous-grid regimes over several periods, shocks in resources, and a
literal savings-grid floor. A shock that enters utility other than through resources is
refused, and in `DCEGM` and `NBEGM` regimes also one that enters a constraint; see
[process states in utility and constraints](#egm-process-utility). Groups read only by
`GridSearch` regimes keep the integrated current-IID route. A plain `EGM` regime
publishes a one-dimensional continuation and refuses named shocks; solve it with `DCEGM`
instead.

What users see does not change:

- `solve` publishes values integrated over the shocks; no value array, `value_array`
  coordinate or saved archive has a shock axis.
- `simulate` draws each shock from the same addressed stream as the current-IID route
  (shock name, original agent row and period), and applies `BaseInnovations` and
  `PhysicalValues` inputs with the same rules: an entry record at the row's entry
  period, a path at every period it covers, superseding the entry. Every current
  function reads the realized physical draw.
- A saved solution simulates like the solve it came from.

The decision at a realized draw is made as for node-state models of the same solver.
An `NBEGM` regime takes the argmax over its declared action grid, so its simulated
continuous action lies on that grid. An `NNBEGM` regime over a `FiniteOuterGrid` reads
its candidate bank at the draw, linearly in the node coordinate between the two
bracketing nodes and along the edge segment beyond the outer ones.

The node-state axis represents fixed scalar laws (`Normal`, `LogNormal`, `Uniform`,
`NormalMixture`) under an independent `Product` rule, and one-shock groups under any
age-independent rule (`UserNodes`). `Model(...)` raises a
`ShockDeclarationError` for a group an endogenous-grid regime reads that has
correlated shocks, a joint non-product rule over several shocks, a
`MonteCarlo` or `QuasiMonteCarlo` rule, a `Discrete` law, or law parameters that are
runtime slots, callables or `StateConditioned`. Such a group remains available to
`GridSearch` regimes.

## Nonlinear certainty equivalents

| Solver                 | Nonlinear certainty-equivalent support                                                                                                                                                           |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `GridSearch`           | Any supported certainty-equivalent callable; values are aggregated directly on the action grid                                                                                                   |
| `EGM`, `DCEGM`, `NEGM` | None; their Euler inversions assume `LinearExpectation()`                                                                                                                                        |
| `NBEGM`, `NNBEGM`      | `PowerMean()` paired with `CESAggregator()`, only on NBEGM ride-along routes that pass the remaining structural gates; current-period jumps and liquid-dependent continuation reads are rejected |

`NBEGM` and `NNBEGM` implement the recursive Euler equation through the NBEGM inner
kernel. Here, a ride-along route means that the continuation varies over at least one
supported non-liquid state; the single-liquid NBEGM route remains additive and rejects a
nonlinear certainty equivalent. This capability does not waive their budget,
state-layout, taste-shock, or smoothness restrictions. See
[Preference aggregation and certainty equivalents](../methods/preferences.md) before
choosing the solver.

A valid declaration is part of the model, not a hint. Start with
[Authoring for EGM-family solvers](../user_guide/authoring_specialized_solvers.md).

## Constructors

(api-grid-search)=
### `GridSearch`

```python
GridSearch()
```

Covers the complete represented state-action product and applies constraints directly.
It is the broadest route and the default solver on `Regime`. Eligible JIT solve-value
routes evaluate bounded C-order action blocks while preserving the complete support.

An eligible streamed core declares the reduced axis `action_product`, the flattened
Cartesian product of the regime's actions. `ExecutionConfig(axis_widths=
{"action_product": n})` fixes the width every such core is compiled at; a width above
the product's extent selects the whole product. With no fixed width and no
device-memory budget (`device_memory_bytes=None`, or the default on a device that
reports no pool limit, such as a CPU), pylcm streams every eligible core at its
bootstrap width: the largest power of two below the action product, capped at 64. Under
an [`ExecutionConfig`](runtime_and_results.md#compiler-workspace-budgets) budget ---
the default on a GPU or TPU --- the planner instead walks a deterministic width frontier widest-first and dispatches the
first candidate whose compiler reservation plus accounted residency fits. Supplying both makes the fixed width
the only candidate, which must fit the budget. A route whose action reduction is
deliberately dense, unsupported, or trivial declares no `action_product` axis.

The separate `cell` axis tiles the flattened Cartesian product of inner states.
`ExecutionConfig(axis_widths={"cell": n})` bounds the number of state cells evaluated
together. Each output leaf recovers its state axes; values also retain their
trailing member axis.
Sharded states stay outside this loop; fixed states also retain their co-mapping with
continuation values, preserving device-local reads. Empty and singleton state products
declare no `cell` axis. A core
with this axis is planned even when its action reduction remains deliberately dense.

This matrix uses exactly three disposition labels:

(gridsearch-jit-route-matrix)=
#### Solve route matrix

| Route shape | Disposition | Meaning |
| --- | --- | --- |
| Hard max | streamed | Action blocks feed the hard-max reduction, which keeps candidate identity, member readout, and dissolution. |
| EV1 with at least one discrete action | deliberately dense | Dense action reduction preserves canonical floating-point reduction order and winner identity; the blocked reference does not yet preserve that contract. |
| Edge references or gated targets without a co-mapped state | streamed | Each target artifact and its exact source argument path is declared; the resolved transfer supplies it as a dynamic input to the streamed solve core. |
| Ordinary co-mapped state route without a separate reference channel | streamed | Continuation leaves co-map with the state cell while actions stream. |
| Co-mapped state plus a separate edge-reference channel | deliberately dense | The two data transports are not yet represented together by the streamed program. |
| No action, or an action product containing at most one candidate | deliberately dense | Blocking a trivial product adds no useful execution choice. |
| `Decoupled` Koopmans aggregator | deliberately dense | The reduction selects on the objective and reads the stored value at the selected action. |
| A read of a grid with `off_grid="raise"` whose landings the solve counts | deliberately dense | The dense reduction sums each action's landings over the feasible actions in the pass that takes the maximum. |
| EV1 without a discrete action | unsupported | The GridSearch EV1 reduction requires a discrete-choice axis. |
| Any simulation-policy construction | deliberately dense | Simulation lies outside this solve-route classifier and continues to recompute policies on the dense action product. |

The streamed rows assume a nontrivial action product and no applicable unsupported
composition. `enable_jit=False` resolves the same programs and evaluates them eagerly.
When several rows describe one route, an unsupported composition takes precedence, followed by a deliberately dense condition; only the
remaining eligible route is streamed.

Here, **unsupported** is a disposition of the action-streamed solve program, not a new
public solver capability verdict. Model validation may reject the corresponding
declaration; where the declaration is otherwise valid, the existing dense GridSearch
core remains the compatibility path. Streamed programs publish only solve-time `VALUE`;
replay and policy artifacts are not integrated. Runtime and peak-memory effects require measurement; bounded action
evaluation alone is not a performance claim.

For planned GridSearch solve cores, a continuation or reference declaration identifies
both the stored target artifact and the exact channel and tree path at which the source
core consumes it. Planning resolves each read either as a local pass-through that keeps
the value's stored partitioning on the shared source mesh, or as an explicit copy into a
supported layout on the source core's mesh. The resolved plan is applied identically to
lowering and runtime arguments, and unsupported layout conversions or mismatched array
metadata are errors. Each declaration's `(source_regime, source_period, core_key)` must
also match the actual compiled core before its channel and argument-tree path are
resolved. Remaining-consumer counts are committed only after successful dispatch.
The scheduler releases an eligible temporary after its final consumer, while retained
outputs, aliases, and undeclared host reads keep their owners live. Donation additionally
requires a declared program candidate, sole eligible ownership, and a compiler-accepted
alias; a zero consumer count alone does not authorize it. The current built-in donation
route is the unsharded NBEGM self-carry main program described above. Dense programs
without declared value reads and other unplanned consumers remain pinned.

With EV1 taste shocks, GridSearch first maximizes over the continuous-action axes within
each discrete-action combination and then applies the discrete log-sum. Simulation uses
the corresponding Gumbel-max choice rule. See
[`ExtremeValueTasteShocks`](model_and_regime.md#api-extreme-value-taste-shocks) for the complete
feature boundary.

(api-factored-grid-search)=
### `FactoredGridSearch`

```python
FactoredGridSearch(verbose=False)
```

Computes the same values as `GridSearch`, to rounding, with the Bellman step split into
small dense steps. Each regime is lowered to a factor graph of its functions and
rewritten with exact rules: narrower scopes and utility split into additive terms. Each
sum and each maximization carries only the tables that read its variable; maximizations
are reordered among themselves, and draws among themselves. The cheapest plan whose
memory fits the model's per-device budget
([`ExecutionConfig.device_memory_bytes`](runtime_and_results.md#execution-configuration),
after its headroom; when it budgets nothing, as by default on CPU, the plan is
unbounded) is compiled, checked against XLA's own memory report at the first solve.
The plan, and with it the order of the sums, depends on the budget and the device, so
values can differ by rounding between machines and budgets, as `GridSearch`'s do
between action-block widths. Up to five actions every legal order of their
maximizations is planned; above five, pylcm's own order (discrete actions before
continuous ones, under taste shocks the continuous ones first) and one greedy order per
legal first action (each next action the legal one whose maximization merges the
smallest table), so planning time grows polynomially with the number of actions. Fixed
parameters are read as pylcm binds them, like supplied ones. `verbose=True` logs each
regime's planning and admission to the `lcm` logger at INFO.

Simulation recomputes each agent's choice from the stored values, as for `GridSearch`:
per agent and action, the current utility and the expected next-period value at the
agent's next states. Its memory grows with the agents' actions and next-period
outcomes, not with the regime's state grid. At a near-tie, where two actions' values
agree to rounding, the simulated choice can differ from the solve's argmax, because the
solve sums in another order. A saved solution simulates the same way under any budget.
Policy lookup reads a regime solved here, taste shocks included, as under `GridSearch`.

A regime with several members ([`CollectiveUtility`](collective_regimes.md#api-collective-utility)) is solved
with every table carrying the member axis: each maximization picks the members' common
choice by the Pareto-weighted objective, with GridSearch's tie-breaking, and keeps each
member's own value at it. The Pareto weights can be constants or functions of states,
parameters, `age` and `period`. Taste shocks and nonlinear aggregators in such a regime
are not lowered yet.

A regime's Koopmans aggregator `W(utility, CE, ...)` can be any function, and its other
arguments can be parameters, regime functions, states, actions, `age` and `period`:

- `utility + weight * CE` is recognized from the function's body, whatever the weight is
  called and reads. It is solved like the default aggregator, and it works with taste
  shocks, current-period shocks and several members who share it.
- Any other function is evaluated at every combination of states and actions that its
  utility, continuation and arguments read, before the first maximization, so it saves
  less than a discounted sum. It is refused with taste shocks, with current-period
  shocks and in a regime with several members.
- `Decoupled(objective=..., value=...)` follows the same two rules: if both functions are
  discounted sums, it also works with taste shocks. At a near-tie of the objective, where
  two actions agree to rounding, the solve can take the other action than `GridSearch`,
  and the stored value is then the other action's, which can differ by more than rounding.
  It is refused in a regime with several members.
- A different aggregator for each member is refused.

A [`ConditionalAction`](../user_guide/grids.md#conditional-actions) is solved as the
constraint it stands for: the action's whole grid is evaluated, and only
`inactive_value` is feasible where the action is inactive.

A regime with a [composition action](collective_regimes.md) is solved by evaluating each
destination's ordinary problem exactly at the projected state, as its own factored
program over the source grid, and applying the composition rule to those values:
`PCOnActions`, `PCOnWeight`, and `Consent` with an `available` predicate. Under
`PCOnWeight` with a Pareto-weight `state`, the couple's problem is solved once at every
node of that state, and the weight moves over those values. Where the couple's objective
is undefined at a feasible choice, or a member's outside option is undefined, the value is NaN and the solve stops with
`InvalidValueFunctionError`. The value is the current-shock expectation of the Full answer,
as under `GridSearch`. A shock group that the action `observes` and only a destination
draws is integrated out after the decision: the destination is solved and the rule
applied at every row of the group. A group that the regime draws too is one draw for
both, as long as the decision sees it: the action `observes` it, or a function of the
regime reads it. Refused by name: `MutualConsent` (a transfer), sampled outside options (`nodes`), `Phased`
projections, a destination whose shock laws read its states or whose edges are gated, a
destination's shock group of which the decision sees only some shocks, and destination
grids that clip or raise on the projected state.

A regime using a construct the compiler does not support raises
`lcm.exceptions.UnsupportedModelError`; it is never solved by another solver.
Constructs visible in the declaration are refused when the model is built: the source
regime of a gated edge, a regime whose action product is shared between devices
(`ExecutionConfig.action_partitions`), sharded states, and the composition refusals
above. The functions are lowered from the parameters' shapes, so a refusal that depends
on what a function computes, and a regime no plan fits the budget for, arrive at the
first solve.

(api-egm)=
### `EGM`

```python
EGM(savings_grid=...)
```

Plain one-margin EGM. It validates the exact cash-on-hand identity summarized in the
capability table and takes no upper envelope.

`simulate` reads the solved consumption function at each agent's wealth. The solution
holds consumption and value at the wealth levels that the solver found, one per point of
`savings_grid`. Below the first of them the borrowing limit binds, and the agent consumes
all wealth above the limit. Simulated consumption therefore does not lie on the action
grid, and the `savings_grid` sets its accuracy.

An agent decides on the declared action grid only if there is nothing to read: with
wealth above the last solved point, or if some savings level has no finite value next
period and wealth lies below the first solved point. The conditions on the regime, and
the checks that each read must pass, are those of `DCEGM`; see
[Solved and simulated continuous actions](#simulated-continuous-actions).

(api-dcegm)=
### `DCEGM`

```python
from lcm.solvers import DCEGM, LTMEnvelope

solver = DCEGM(
    savings_grid=...,
    envelope=LTMEnvelope(),
    refined_grid_factor=2.0,
    n_constrained_points=20,
)
```

`DCEGM` supports a genuine resources node and optional discrete choice.
It does not require a nontrivial discrete choice: it is also the supported route
for a smooth liquid problem whose genuine resources node, passive states, or stochastic
processes make plain `EGM` ineligible.

Named current-IID shocks in a DC-EGM regime are solved on the node-state axis; see
[Named current-IID shocks in endogenous-grid regimes](#current-iid-egm).

The supported typed envelope configurations are `SegmentEnvelope` (the default),
`ExactEnvelope`, `FUESEnvelope`, `RFCEnvelope`, and `LTMEnvelope`; MSS was removed.
String selectors are not part of the public API. The node cells of `SegmentEnvelope` and
`ExactEnvelope` are tiled
through the model's `ExecutionConfig(axis_widths={"envelope_cell": width})`; the axis is
exported as `ENVELOPE_CELL_AXIS`. FUES uses a fixed scan unroll factor of one, recorded
in the compiled program identity. See [Upper envelopes](envelopes.md) for their distinct
contracts.

`refined_grid_factor` provides NaN-padded storage headroom for ownership changes in each
envelope row. A row that needs more slots is reported as overflow and NaN-poisoned; this
field does not change the density of the policy read-out grid. `n_constrained_points`
controls the borrowing-corner segment.

The value DC-EGM publishes at a binding floor is exact: below the lowest Euler candidate
the constrained branch is the only candidate, and its value is evaluated in closed form.
A parent regime reads that child through its carry rows, which hold the constrained
branch as `n_constrained_points` points joined by cubic Hermite interpolation. The
parent's value near the floor therefore carries an interpolation error. It shrinks as
the savings grid is refined, and raising `n_constrained_points` reduces it further.

DC-EGM owns no block-size field. Each loop it could stream is an execution axis its
value and replay programs declare, and the width is fixed with
`ExecutionConfig(axis_widths=...)`:

- `stochastic_node` folds the child stochastic-node expectation. It is a weighted sum,
  so two widths reorder floating-point adds and the values they publish agree to the
  working format's rounding rather than bit for bit.
- `cell` tiles the per-combo solve over the regime's output state cells — its discrete
  and passive states. Discrete actions stay outside it: the action aggregation needs
  every action's value at once.
- `savings_point` tiles the per-savings-node continuation, the dominant working buffer.
- `euler_point` tiles the per-node solve of the asset-row kernel, which runs when a
  savings-stage function reads the current Euler state.
- `envelope_cell` tiles adjacent-candidate resource cells inside `SegmentEnvelope` and
  `ExactEnvelope`;
  other envelope backends declare no such loop.

The last four concatenate their tiles rather than folding them, so every width names
the same result. A loop of a single cell has nothing to tile and carries no
declaration, so its name is refused for such a model. Grids declare economic support;
execution widths belong in `ExecutionConfig.axis_widths`.

(simulated-continuous-actions)=

:::{important} Solved and simulated continuous actions
With the default `replay="candidate"`, `simulate` reads a plain DC-EGM regime's solved
policy at each agent's realized state (policy-first). For every discrete-action branch
it reads the conditional value at that branch's resources; the branch with the largest
value wins, and its policy row supplies the continuous action. Value, action and
transitions therefore belong to the same branch.

An agent keeps that read when it passes cheap acceptance checks:

- every live branch's read lies inside its row support
- the winning value and action are finite and the action is positive
- the action is within the intrinsic budget, `resources - savings lower bound`
- the action is feasible under the regime's constraints
- every process that utility or a constraint reads other than through resources is
  [at one of its nodes](#egm-process-utility)

Only rejected agents take the argmax on the regime's declared action grid. The
reported value is the read value: the canonical evaluation at the emitted action
supplies only feasibility, and the default path runs no ownership audit.

A process state (an IID or AR(1) shock declared as a state, for example
`NormalIIDProcess`) is a node axis of the published rows, and its simulated value can
fall between nodes. Each branch then reads the two bracketing node rows at the agent's
resources and blends them linearly in the node coordinate, extrapolating along the edge
segment beyond the outer nodes. The process's transition weights follow the same rule
off node, so the blended continuation is the one the grid argmax scores. A value on a
node reads that node's row alone. When the process enters only resources, every node
row is the same function of resources and the read is the continuous optimum.

(egm-process-utility)=

A process state drawn off its nodes may enter an endogenous-grid regime (`DCEGM`,
`NBEGM`, `NEGM`, `NNBEGM`) only through its resources function. `Model(...)` raises a
`ModelInitializationError` when `utility` reads such a process (IID or AR(1), for example
`TauchenAR1Process`, `RouwenhorstAR1Process` or `TauchenAR1Process.on_nodes`) or a
`shocks=` draw any other way, directly or through a helper function, even if it also
enters resources and whatever the law's parameters. Every process simulates continuous
draws by default. A process declared with `simulated_draws="nodes"` may enter utility
freely, because every draw is a node and each read then takes that node's row.

In `DCEGM` and `NBEGM` regimes the same rule holds for the constraints: a constraint
that reads the process allows an action at one node and may forbid it at the next, so
the two solutions cannot be blended. The borrowing limit is an exception. A function
given as `lower` in `post_decision_lower_bound` may read a process with both kinds of
draws, because such a regime reads no solved policy and simulates by the action-grid
argmax at the actual value. The simulated action is then as exact as the action grid.
Constraints of `NEGM` and `DCEGM(replay="grid")` regimes may read a process for the
same reason. `NNBEGM` accepts no constraint that reads a process.

An agent can still hold another value of such a process: an initial condition, a value
in `shock_paths` or a state passed to `lookup_policy` may lie between the nodes. In
`DCEGM` and `NBEGM` regimes that read the solved policy, this agent takes the best
action on the action grid at the actual value, also if the process has only one node. A
value counts as a node if it equals the node in the precision of the simulation or is
the node computed in 64 bit and rounded to it. One agent between the nodes makes the
search over the action grid run for all agents simulated together in that regime and
period, which takes longer; agents on a node keep their solved policy.

If utility or a constraint reads a process with continuous draws, the remedies are:

- for a process state: move it into resources, declare it with
  `simulated_draws="nodes"`, or solve the regime with `GridSearch`;
- for a shock of a `shocks=` group, which has no draw mode of its own: move it into
  resources, declare it as an IID process state with `simulated_draws="nodes"`, or solve
  the regime with `GridSearch`;
- for a constraint in a `DCEGM` regime also: solve it with `DCEGM(replay="grid")`.

(egm-process-law)=

The discount factor and the law of next wealth may read a process freely, but in
`DCEGM` and `NBEGM` regimes that read the solved policy, the blend between two nodes is
then an approximation. If the function is smooth in the process, the error is small and
falls with the number of nodes. If the function has a jump, consumption, value and the
discrete choice can be far off for every agent between the two nodes around the jump.
There are three remedies:

- More nodes make the error of a smooth function smaller. With a jump, they only make
  the range of affected values smaller.
- `simulated_draws="nodes"` puts every simulated draw on a node, where the read is not
  blended. It does not help an initial condition, a value in `shock_paths` or a state
  passed to `lookup_policy` that lies between the nodes: these are still blended.
- `GridSearch`, or `DCEGM(replay="grid")`, searches the action grid at the actual value.

Policy-first needs a regime whose actions are the EGM action plus discrete actions, with
a scalar savings floor and process states with fixed, unconditioned nodes. It does not
apply with taste shocks, phase-specific declarations, carried-only states, passive
continuous states, a process whose law arrives as runtime params or is state-conditioned,
or a savings stage that reads the Euler state. Such DC-EGM regimes simulate by the
action-grid argmax, so their continuous action can differ from the off-grid solve policy.
With taste shocks, simulated choice frequencies follow the grid-restricted
choice-specific values.

An `NBEGM` regime that carries a state besides its liquid state (a discrete state or a
process state riding along) reads its solved policy the same way, under the same
eligibility. Its policy and value are published on the regime's state grid: the liquid
state reads linearly between its two bracketing grid nodes, and a process state between
its nodes blends the bracketing node rows as above. If a declared jump lies between the
two nodes, the read uses the two nearest nodes on the agent's side of the jump instead.
With `jump_read="bridged"` the solver publishes no jumps, and the read stays linear
across them. With discrete actions, the branch whose
published conditional value reads largest wins and its conditional policy supplies the
continuous action. Acceptance requires the liquid state inside its grid, a live branch,
and a finite, positive action within the intrinsic budget that the regime's constraints
admit; rejected agents take the action-grid argmax. The reported value is the solved
value, read with the same weights as the action, so on a grid node it equals the value
in the solution. Only next to a node whose value is minus infinity is the value computed
from the emitted actions. The read is a linear interpolation: where the solved policy
itself jumps or bends, for example because agents begin to save up to an asset limit, it
is not the optimum at the realized state, and no rescoring against the grid argmax
corrects it. An `NBEGM` regime whose only state is its liquid state publishes no
state-grid policy and simulates by the action-grid argmax.

The action-grid argmax ranks actions by utility plus next period's value, interpolated
linearly between grid nodes. It does not know a declared jump of the next period. An
agent who saves up to a jump can therefore get a value that is too low, and possibly
another action. This concerns agents whose read was rejected and `NBEGM` regimes whose
only state is liquid. An `NNBEGM` regime reports a value computed the same way.

A named current-IID shock is a process state with continuous draws, and simulation reads
the solved policy at the realized draw under the same rules; see
[Named current-IID shocks in endogenous-grid regimes](#current-iid-egm).

`DCEGM(replay="grid")` restores the action-grid argmax for plain DC-EGM regimes.
`accuracy="certified"` refuses it.
:::

(api-negm)=
### `NEGM`

```python
NEGM(inner=..., outer_grid=...)
```

Runs the bound `DCEGM` inner solve for every finite outer-grid node and includes the
keeper. The sweep declares those nodes as the `outer_candidate` execution axis, so how
many candidate values are evaluated at once is a planner width
(`ExecutionConfig(axis_widths={"outer_candidate": k})`) rather than a solver field. A
narrow width reduces temporary evaluation memory, but it does not in general cap the
size of the candidate bank retained for later envelope or ordered-fold operations. Peak
memory can therefore continue to grow with the full candidate set. Measure both
temporary and retained arrays for the exact model and solver profile.

In the finite nested conditional-query path, an exact maximum-value tie involving a
legal borrowing corner uses canonical outer order: keeper first, then the declared
outer nodes. Within the same outer choice, an ordinary row precedes its corner. The
selected value retains its associated marginal. This is a pointwise tie convention;
that marginal need not differentiate the approximate value interpolant or identify
a winner throughout a neighboring interval. Ties involving only ordinary rows retain
the existing one-sided germ ordering. Equality uses the represented values directly.

`NEGM` rejects EV1 taste shocks. Its outer durable-margin maximum currently wraps the
inner DCEGM solve, but a taste-shocked discrete choice must be the outermost aggregation:
`max_outer logsumexp_discrete` is not `logsumexp_discrete max_outer`. Use `GridSearch`,
or remove the taste shocks when the NEGM structure is required.

Named current-IID shocks in an NEGM regime are solved on the node-state axis; see
[Named current-IID shocks in endogenous-grid regimes](#current-iid-egm).

(api-nbegm)=
### `NBEGM`

```python
NBEGM(
    savings_grid=...,
    jump_read="one_sided",
    envelope_arithmetic="ordinary",
    probe_failure="reject",
    probe_schedule="never",
)
```

`jump_read` selects topology-preserving one-sided continuation reads or a faster bridged
finite-grid read. `probe_failure="assume_declared"` turns an unexecutable structural
probe into an author assertion and warning; it does not relax the mathematical
prerequisite. The structural probes check, among other things, that a budget puts the
threshold of each jump on the side that its `equality` declares. They run only when `probe_schedule` selects them:
`"never"` (the default) skips them, `"first_solve"` runs them once per model and
`"every_solve"` on every parameter draw.

A choice may lead to liquid wealth outside the next period's liquid grid. Below the first
grid point NBEGM continues the value along the first segment of the grid, also when a
declared jump lies below that point. There are two exceptions. If one of the first two
points is infeasible, the first value is held. The first value is also held if liquid
wealth is the only state, a declared jump lies between the first two points or on the
second, and the next regime is terminal or solved by `GridSearch`; values
are then too high for agents who choose to land below the grid, so put a grid point
between the first point and the jump. With a further state, NBEGM follows the first
segment across the jump. Above the last grid point the last value is held. Start the
liquid grid at or below the lowest wealth that the borrowing limit allows next period;
see [Values outside a state grid](../user_guide/grids.md#values-outside-a-state-grid).

Some grid points of the next period can have no feasible choice, so that their value is
`-inf`. The value is also `-inf` between such a point and the next one, unless a declared
jump lies between them. NBEGM finds these regions only at the points of `savings_grid`.
This has two consequences. First, an agent who can pay for a feasible amount between two
savings points, but for no savings point with a finite value, gets the value `-inf`, as
with `GridSearch` on the same savings points. Second, if an infeasible region lies between
two neighbouring savings points, NBEGM can choose savings inside it, and the value is too
high. Choose `savings_grid` so that neighbouring points lead to liquid wealth at most one
step of the next period's liquid grid apart.

NBEGM keeps the value on both sides of each jump that a regime declares. An earlier NBEGM
regime can therefore save into an interval between two jumps, also if no liquid grid
point lies inside. If the earlier regime has a further state and a jump-free budget, a
point of its `savings_grid` must lead into the interval. A regime solved by `GridSearch`
reads the next value at the liquid grid points only, so an interval without a grid point
stays invisible to it.

If liquid wealth is the only state, NBEGM must also know where the value of the *next*
regime jumps upward. Otherwise it does not consider saving just enough to get above the
jump. The value is then much too low, also with finer grids, and there is no error or
warning. This holds for every kind of next regime, for example a terminal regime with a
bonus above a wealth limit. There are three remedies:

- Declare the jump in the budget of the regime that decides, not only in the next one.
  Use a breakpoint with `kind="jump"` and the threshold in terms of next period's liquid
  wealth. The budget itself need not change there: a term such as `0.0 * limit` makes the
  function read the threshold. This works for a next regime that is terminal or is solved
  by `NBEGM` or `GridSearch`, whether or not that regime declares the jump.
- Give the regime a further state, if its own budget has no declared jump. NBEGM then
  compares all points of `savings_grid`. With a declared jump in its budget it does not.
- Solve the regime with `GridSearch`.

The last two remedies read the next value linearly between grid points. Put a liquid grid
point on the threshold and one close below it. `DCEGM` misses such a jump as well.

Named current-IID shocks in an NB-EGM regime are solved on the node-state axis; see
[Named current-IID shocks in endogenous-grid regimes](#current-iid-egm).

The default `envelope_arithmetic="ordinary"` compares candidates in the working
floating format: the largest value wins, and the first candidate if values are exactly
equal. Near a crossing it can choose a different owner or shift the crossing slightly;
each published value still comes from one candidate together with its policy and
marginal. On the CPU, a value closer to zero than the smallest normal number (about
1e-38 in 32 bit and 2e-308 in 64 bit) counts as zero when candidates are compared, so
the choice between two candidates that differ by less can be wrong; the certified mode
keeps the exact choice. With `envelope_arithmetic="certified"`, candidate ownership is
ordered from the stored floating-point operands using fixed-width integer arithmetic.
Exact affine value comes first, followed by deterministic geometric and stable-index
tie-breaks. NaNs and other non-finite or invalid geometry are not ordinary ordered
values: the query is rejected and remains uncovered/NaN so runtime validation can
surface it.

**Native capability.** `"certified"` uses pylcm's installed exact-affine CPU/CUDA
payload; it is not a pure-JAX numerical option. A compatible payload must exist for the
active JAX backend. NBEGM never silently falls back: if the payload is absent or
unloadable, certified mode raises `ExactAffineKernelUnavailableError` before returning a
certified result. The same requirement applies when this NBEGM is the inner solver of
`NNBEGM`. The default `envelope_arithmetic="ordinary"` needs no payload.

Compiled widths belong to the model's `ExecutionConfig`, with constants imported from
`lcm.solvers`. Only axes a program actually uses are declared:

- `stochastic_node` (`STOCHASTIC_NODE_AXIS`) folds the child stochastic-node expectation
  where the child mesh is also present in the program's state grids. Absent, singleton,
  and cross-grid meshes keep a complete expectation and declare no such axis.
- `interval` (`INTERVAL_AXIS`) streams the continuation read and the candidate-envelope fold
  together. A positive width reads only that many interval rows, folds their candidates
  into one standing winner per query, then requests the next block. The standing winner
  retains its global stored-link index. All candidates of a query lie in one block, in
  the order of the one-shot layout, so given the candidate records every partition finds
  the same owner under both envelope arithmetics. The step reports the owner of
  every node on request (`return_owner=True`) so a partition test asserts it exactly.
  What a width does change is the compiled vmap width the records are produced at, and
  the backend vectorizes each one differently: the published levels agree to within a
  few units in the last place rather than bit for bit, and two candidates whose reads
  tie to within that spacing are ordered by the records each width produced. The one
  place this is visible on a regular grid is a node where a savings-node point candidate
  coincides with an interior candidate: the two are the same point, and which of them
  is named the owner can differ between widths while the published level does not.
  This axis exists only when continuation reads the liquid state across multiple
  declared intervals. Omitting a width lets the planner choose the streamed width.
- `cell` (`CELL_AXIS`) tiles independent ride cells inside each co-mapped carry slice;
  it excludes the distributed states the carry is co-mapped over.
- `branch` (`BRANCH_AXIS`) batches discrete branches before their maximum, retaining
  the conditional banks needed for replay. The continuation read behind the branch axis runs
  once per class of branches that agree on every discrete action reaching the
  continuation (the regime transition, a law of motion, stochastic-state transition
  weights, a child's resources, the discount factor, or a schedule variable), so a
  budget-only action costs one read per cell however many branches it declares;
- Singleton meshes and routes without the corresponding computation omit its axis.

For a model that declares continuation intervals, the execution setting is:

```python
from lcm import ExecutionConfig
from lcm.solvers import INTERVAL_AXIS

execution_config = ExecutionConfig(axis_widths={INTERVAL_AXIS: 2})
```

Widths must be positive; values above an axis's extent clamp to that extent. The
canonical interval stream has no separate segment-width loop, and certified envelope
queries own their internal partition, so NBEGM exposes no envelope-segment axis.
These widths bound their named work, not surrounding arrays, retained branch banks,
compilation memory, or total device memory. The interval reduction remains a declaration
of the existing stable-identity fold (`INTERVAL_ENVELOPE_REDUCTION`).

(api-nnbegm)=
### `NNBEGM`

```python
NNBEGM(inner=..., outer_search=...)
```

Nests an `NBEGM` liquid solve inside a configurable outer search. The inner solver must
use a bridged carry compatible with the outer fold. See
[Outer search and branch aggregation](outer_search.md).

The nested period kernel publishes no traced body of its own: its core-program graph
republishes the inner NB-EGM programs as `keeper:main`, `keeper:replay`,
`adjuster:main`, and `adjuster:replay`, each with the inner program's output roles and
scope. Both roles retain the inner planned disposition, including under
`AdaptiveOuterMesh`: the host decides which outer nodes to request, and each request
dispatches a compiled inner program with its planner axes and continuation transfers.
Both roles declare the leaves they read,
so the nested dispatch node has no undeclared reader. The keeper programs are built from
the period's own inputs; the adjuster programs bind the outer post-decision at the first
outer node, the same shape every per-node call rebinds. A values-only solve dispatches
the inner `main` programs and the nested collapse publishes the value and the carry
alone; a replay-retaining solve dispatches the inner `replay` programs and assembles the
nested policy from their banks.

Both outer-search routes declare `outer_candidate` as a host-dispatch axis. Set its
width when building the model with
`execution_config=ExecutionConfig(axis_widths={"outer_candidate": k})`. The host loop
dispatches at most `k` pending nodes per step, preserving their order; without a fixed
width it dispatches all pending nodes in one step. A finite values-only solve
releases each completed chunk's per-node
value temporaries before dispatching the next chunk. It still retains every
continuation carry, and a replay-retaining solve also keeps all node results.
The adaptive search retains its exact-node bank. The width therefore limits
dispatch chunks, not the memory occupied by these complete banks.

How the keeper and adjuster branches combine is an economic declaration, not a solver
setting: it lives on [`OuterContinuousMargin.adjustment_cost`](consumption_savings.md).

With `FiniteOuterGrid`, NNBEGM replays the keeper-plus-outer-grid candidates ranked
during the solve. That bank lives on the regime's own state grids and is not
extrapolated: `simulate` raises an `OffGridStateError` for an agent whose continuous
state (other than a stochastic process) lies outside its grid, whether it started there
or a predecessor regime's choice landed it there. Widen that grid to cover every start
and every landing.

If none of the candidates is feasible with a finite value at an agent's state,
`simulate` raises a `NoFeasibleActionError` that names the state. This can happen
although the state has a feasible action:

- A neighbouring grid node has no feasible action.
- Resources are curved between grid nodes, for example with a consumption floor or a
  convex or concave adjustment cost. Where the borrowing limit binds, the consumption
  read between nodes can then exceed the budget by more than rounding, and the candidate
  is dropped. If another candidate is left, the agent gets that worse choice without a
  warning. With a consumption floor, a finer grid makes this rarer but does not remove
  it; with a concave adjustment cost it need not help.

With `AdaptiveOuterMesh`, simulation republishes the mesh policies and the
search settings, and re-refines per agent at that agent's own resources. The
adaptive replay reads the exact generated mesh, whose nodes the result carries as the
candidate axis of the policy's descriptor, so both the adaptive policy and the finite
candidate bank are self-contained, retained under every replay-retaining
`ResultRetention`, and persist in the complete archive. Every
declaration that can affect that replay must therefore be phase-invariant by object
identity: a bare declaration and `Phased(solve=f, simulate=f)` are accepted, while
distinct solve/simulate functions, state or regime transitions, Koopmans aggregators,
and carried-only states are rejected during `Model(...)` construction. Use identical
declaration objects, remove the carried-only state, or use `GridSearch` until
phase-specific NNBEGM replay is implemented. In the `Phased` spelling, `f` must be the
exact same callable object in both fields; two distinct functions that compute the same
formula still count as phase variation.

NNBEGM searches the outer margin over post-decision **targets** — the outer stock a
candidate reaches — so simulation recovers the outer **action** that reached a stored
target by inverting the declared post-decision map. That inversion is exact or refused,
never approximate, so the map must be affine in the outer action with a constant
coefficient that is exactly a power of two, positive or negative:

- **accepted:** `new = old + action`, `new = old + 2 * action`,
  `new = old + 0.5 * action`, and `new = offset(states, params) + action` for an
  arbitrarily nonlinear `offset`. Anything the action does not enter is unrestricted, so
  depreciation, returns, and fixed transfers are all free.
- **refused:** a non-affine dependence — `action ** 2`, `exp(action)`,
  `clip(action, ...)`, `jnp.where(action > 0, ...)`, or division by the action.
- **refused:** a coefficient of zero, i.e. a map the action does not enter. Such a map
  retains no information about the action that reached the target, so none can be
  recovered.
- **refused:** a constant but non-dyadic slope. `3`, `1.5`, and `0.9` all fail.
- **refused:** a state-dependent slope, such as `old + (1 + 0.1 * old) * action`.

Recovery divides the coefficient out of the retained target, and binary division is
exact only by a power of two. Any other factor rounds, and a rounded action reassembles
a stock away from the node the solve ranked — at the edge of the outer state's declared
grid, or off the declared domain entirely, where there is no value function to read.
Each refusal is a `RegimeInitializationError` raised where the map is declared, rather
than a candidate dropped silently during the solve.

The restriction excludes any **state-dependent conversion technology**: a scale economy
in durable investment, a portfolio-size-dependent transaction cost, increasing-returns
installation — any adjustment cost that does not separate into a state-only offset plus
a dyadic multiple of the action. That is a modelling restriction, not a formatting one.
A constant non-dyadic price is usually recoverable by choosing units so the action is
the stock increment itself and moving the conversion factor into the budget's cost term,
which the inversion never reads. A state-dependent slope has no single coefficient to
divide out, so it is not recoverable that way. Both solve under `GridSearch`, which
searches the outer action directly and so never inverts it.

## Capability is validated, not inferred from class names

The selected solver inspects finalized declarations before numerical lowering. A model
that violates its state/action count, budget form, constraint route, continuation
layout, shock, or boundary assumptions fails during `Model(...)` or the first
parameter-dependent validation. There is no supported “try EGM and see whether it runs”
workflow.

Start with [Choosing a solver](../user_guide/choosing_a_solver.md). The mathematical map
is [Solver families](../methods/solver_families.md).
