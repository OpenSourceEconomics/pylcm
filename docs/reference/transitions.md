---
title: Transitions and phase specialization
---

# Transitions and phase specialization

(api-state-transitions)=

## State transitions

For every reachable target that carries an ordinary non-process state, a non-terminal
regime needs exactly one producer for that `(target, state)` cell: an ordinary
`state_transitions` law or a `JointTransition` output. In `state_transitions`:

- an ordinary callable is deterministic;
- `DeterministicTransition(func=func)` explicitly marks the same deterministic law;
- `StochasticTransition(func=func)` wraps a probability-vector function;
  `fixed_component=` declares a component the law never changes (see
  [tuning](../user_guide/tuning.md));
- `fixed_transition("state_name")` declares the identity law;
- a per-target mapping gives different laws for different reachable target regimes.

Stochastic process states already own their transitions and must not appear in
`state_transitions`. A terminal regime has no state transitions.

Per-target state-transition mappings must cover exactly the reachable targets that carry
the state. Reachability comes from `Model.edges`; extra or missing target handoffs are
errors.

(api-additive-shock-transitions)=

## Additive shock transitions

`AdditiveShockTransition(base="base", shock="shock", conditioners={...})` declares a
continuous-state law `next_<state> = base + shock` in `state_transitions`. Both names
refer to functions of the source regime. The shock may read next period's stochastic
draws; the base must not read them. `conditioners` declares the finite integer or
Boolean support of every source function or discrete variable that the shock reads. Its
other inputs must be draws, time coordinates, or parameters. The averaged value carries
one axis per conditioner, in the order in which the shock's signature, and the
signatures of the helpers it reads, declare them; the order of the `conditioners` keys
plays no part.

The solve averages the target's value over the shock on the merged points
`{a_j - shock_k}`, where `a_j` are the target's continuous-state nodes, and reads that
average at the base. This preserves the piecewise-linear interpolation of the target's
value while avoiding a separate interpolation at every shock draw for each source
state-action point.

(api-regime-transitions)=

## Regime transitions and graph support

`Model` snapshots its edge mappings, and `Transition`, `ByAge`, and `ByPeriod` snapshot
their nested law mappings, including phase-specific mappings. These published mappings
are read-only. Reusing a source dictionary for another model cannot change an existing
model's declarations. Callables keep their identity; their captured data must remain
unchanged while the model is in use.

`Model(edges=...)` declares every regime transition, structure and law; a `Regime`
declares none. A source maps to either

- a plain `{target: source_ages}` mapping, when it has exactly one outgoing edge at
  every source age — the graph is the law; or
- `Transition(targets={target: source_ages, ...}, law=..., gates=...)`, required when
  some source age has several outgoing edges, or when a destination is gated.

A regime with no outgoing edges is terminal. A `Transition` law is one of

- a regime name, a deterministic destination;
- a plain function or `DeterministicTransition(func=func)` returns a global regime code;
- `StochasticTransition(func=func)` returns probabilities in full global regime-code
  order;
- a per-target mapping supplies scalar `StochasticTransition` probability functions;
- `ByAge(...)` selecting one of these per source age, or
  `Phased(solve=..., simulate=...)`.

A `Transition` law is evaluated at every source age with outgoing edges, including ages
with a single declared destination or a single one left after fixed-zero pruning; there
it must put unit mass on that destination. Write such a law horizon-aware, or let
`ByAge` (e.g. `ByAge.until`) leave those ages unselected: a `ByAge` law must select
every age with several outgoing edges, and an age it does not select uses its one edge.
A law short of unit mass is caught by the probability check at `log_level="debug"`,
which names the cells dropped for lack of an edge; run a model at that level at least
once.

`targets` is optional when the law names its targets: a per-target mapping, a regime
name, or a `ByAge` / `Phased` whose every case and side is one of these. The
destinations are then derived from the law against the model's age grid:

- a plain mapping or name reaches each of its keys at every non-final source age;
- a `ByAge` case reaches its keys at the non-final ages that case selects, and a
  `default` covers every age no other case selects;
- the cases and sides of `ByAge` and `Phased` laws contribute their union;
- each route fallback regime of a gate is reached at the ages of its gated target.

Supplied anyway, `targets` must equal the derived destinations and source ages exactly;
otherwise `Model(...)` raises a `ModelInitializationError` that lists both the supplied
and the derived targets. A law over all targets — a function, a
`DeterministicTransition`, a full-vector `StochasticTransition`, or a `ByAge` with any
such case — names none, so it requires `targets`.

`gates={target: Gate(...)}` makes the transition into a target state-dependent: the law
supplies the probability of reaching the target as for any other destination, and the
target's [`Gate`](collective_regimes.md#api-gate) decides whether a row stays there or
takes its route's fallback. One gate per target holds at every age the target is reached
and in both phases; a gate is never wrapped in `ByAge` or `Phased`. Two routes of one
gate may name the same fallback regime in a phase only when their fallbacks there name
the same member and the same projection function for every state, and none of those
functions reads a parameter, so that both routes write the same row.

`roles={target: member}` is the plain edge from a singleton source into a collective
target: a row taking it continues as that member of the target, and its continuation
value toward the target is the target's value for that member. Like a gate, a role holds
at every age the target is reached and in both phases. A row that lands where the target
has no feasible action raises `NoFeasibleActionError`, as on any plain edge; a `Gate` is
what sends such a row elsewhere. `Model(...)` raises a `ModelInitializationError` naming
the source, the target and the role for

- a target that is not collective, or a role it has no member of;
- a source that is itself collective;
- a target the transition never reaches;
- a target that also has a gate.

A singleton source reaching a collective target with neither a role nor a gate is
refused. A role is lowered into the always-open gate whose fallback is the target itself
in the same role, so its source has the scope of a gated source: `GridSearch`, no taste
shocks, no `Decoupled` aggregator and a certainty equivalent that aggregates linearly.

The targetless factories `@deterministic_transition()` and `@stochastic_transition()`
produce the same wrappers for state and regime laws and preserve DAG signatures.
`stochastic_transition` also accepts the state-law option `fixed_component`.

```python
# Fragment: use these edges with the corresponding regimes and age grid.
edges = {
    "working": Transition(
        targets={
            "working": AgeRange(start=25, exclusive_stop=62),
            "retired": (61, 62),
        },
        law=DeterministicTransition(func=retire_if_eligible),
    ),
    "retired": {"dead": AgeRange(start=62, exclusive_stop=75)},
}
```

Each destination appears once, paired with its permitted **source ages**. An edge lands
at the next grid coordinate. A deterministic law must select an available destination; a
full vector must be exactly zero outside graph support. Scalar probability mappings
supply graph-selected cells without declaring topology themselves. Terminal regimes have
no outgoing edges. A law that differs between the phases is phased inside one
`Transition`, `Transition(targets=..., law=Phased(solve=..., simulate=...))`, on targets
both phases share. `Model(edges=Phased(solve={...}, simulate={...}))` gives the model
different perceived and actual edges, each phase's mapping with its own `Transition`;
state handoffs stay phase-specific on the source regime. A lone edge in one phase,
paired with a per-target probability mapping in the other, counts as a probability-one
cell for its destination.

(api-edge-parameters)=

### Edge parameter paths

The regime-transition law belongs to the edges, and so do its parameters: the parameter
path of an edge-declared callable is its declaration path under `params["edges"]`.

```text
params["edges"][source][arg]                       # a law over all targets
params["edges"][source][target][arg]               # a per-target cell, gated or not
params["edges"][source][target]["predicate"][arg]  # the target's Gate
params["edges"][source][target]["routes"][route]["fallback"][state][arg]
params["edges"][source][target]["routes"][route]["fallback"]["solve" | "simulate"][state][arg]
```

The last line is a `Phased` fallback. A law over all targets has no `law` segment;
`ByAge` cases and `Phased` sides of one law share its slot and union their arguments. A
source without a law has no `params["edges"]` entry. `get_params_template()` lists each
slot at this declaration path, the most specific of three levels; a value may instead be
given once at `params["edges"][source][arg]`, which covers every callable below the
source that reads `arg`, or at the model level. Each slot takes its value from exactly
one level. A value under the source regime, `params[source][arg]`, never reaches an edge
callable. Per-target state laws belong to the source regime and keep their paths under
`params[source][target]`. The slots are read off the declared `Transition`, so they do
not depend on the horizon or on fixed-zero pruning.

(api-dated-regime-transitions)=

### Age-indexed laws

For a period model, the corresponding declaration is
`ByPeriod(cases={selector: law, ...}, default=...)`. Case selectors are integer periods,
tuples or ranges of integers, `Periods(values=...)`, or
`PeriodRange(start=..., exclusive_stop=...)`. `ByPeriod.until` takes
`start_period_inclusive` and `stop_period_exclusive`; the last selected source period
uses `then`. Plain graph edge selectors require `Periods` or `PeriodRange`. Age and
period declarations cannot be mixed. See
[Periods and temporal parameters](../user_guide/period_time.md).

`ByAge(cases={selector: law, ...}, default=...)` selects complete numerical laws by
source age inside a `Transition`. Its selectors are exact ages, tuples, integer ranges,
or half-open `AgeRange(start=..., exclusive_stop=...)` intervals. `ByAge.until` uses
`law` before `stop_age_exclusive`, except that the last selected source age uses `then`.
It does not declare topology or initial nodes. `AgeGrid(inclusive_stop=...)` includes
its final coordinate, where no effective edge originates; a declared selector may still
name it as dormant metadata alongside earlier source ages.

Ordinary scalar cells can be pruned from the effective graph when their complete DAG
uses only construction-fixed leaves and yields exactly represented zero. Dynamic leaves
and coordinate-indexed fixed parameters retain edges; positive subnormals also remain
live. Invalid or all-zero laws retain probability validation, and pruning never
renormalizes mass. `model.graph.edges` retains declared support;
`model.graph.pruned_edges` records the phase-specific proof reasons. See
[Age-indexed regimes](../user_guide/dated_regime_graph.md).

(api-joint-transitions)=

## Joint transitions

Use `JointTransition` when one random event affects several states. For example, an
illness can reduce both health and wealth. PyLCM uses the same draw for both states.

`JointTransition(*, support_size, support, probabilities, outputs, output_order=())`

- `support_size` is the number of possible outcomes.
- `support` lists the outcomes. Entries at the same position belong together. You can
  supply the values directly or write a function that computes them. If the function
  returns a dictionary, use `frozendict`. For literal records, use named tuples or
  frozen dataclasses registered with JAX. Keep static labels immutable and expose each
  array field as a child. If you write a custom reconstruction function, store the
  children JAX supplies unchanged.
- `probabilities` gives the probability of each outcome in the same order.
- `outputs` gives the function that computes each state in the next period.
- `output_order` lists the state names. Include each name once. You can omit it for a
  single state.

Use keyword arguments. In this example, the first wealth value goes with the first
health value, and the second wealth value goes with the second health value.

```python
source = Regime(
    joint_transitions={
        "target_regime": {
            "joint_draw": JointTransition(
                support_size=2,
                support={
                    "wealth": wealth_nodes,
                    "health": health_nodes,
                },
                probabilities=joint_probabilities,
                outputs={
                    "wealth": next_wealth,
                    "health": next_health,
                },
                output_order=("wealth", "health"),
            )
        }
    },
    functions={"utility": utility},
)
```

Declare the transition to `target_regime` in `Model(edges=...)`. The name `joint_draw`
tells PyLCM which argument to pass to `next_wealth` and `next_health`. For example,
`next_wealth` can read `joint_draw["wealth"]`.

Specify only one rule for each state in each destination regime. A general rule in
`state_transitions` still applies to destinations where you did not specify a joint
transition for that state.

Use `GridSearch` or `FactoredGridSearch` for a regime with a joint transition. The EGM
solvers do not support joint transitions.

If beliefs differ from the actual distribution, wrap the whole `JointTransition` in
`Phased`. Keep the same state names and number of possible outcomes. The values,
probabilities, and functions that compute the next states can differ.

### What each function can use

- A `support` function can use parameters and the current period. It can also use age if
  the model has an age grid.
- The probability function can also use current states, actions, and helper functions.
- A function in `outputs` can use the shared draw, current values, and any
  `next_<state>` already computed for the same destination.

### Checks on outcomes and probabilities

Each array in `support` must have `support_size` entries along its first axis. Use
finite numbers or Boolean values. Keep the same structure, array shapes, and data types
across periods and between solution and simulation. Each probability vector must have
`support_size` finite entries between zero and one and sum to one.

PyLCM checks the declaration when you build the model. With `runtime_checks=True`, it
also checks the outcomes and probabilities for every active period after you supply the
parameters. It uses the grid for each phase. In simulation this includes states that the
model tracks only during simulation if the probabilities depend on them. If PyLCM cannot
evaluate a rule, the check fails at any log level.

With `runtime_checks=False`, PyLCM skips the numerical checks. It still normalizes the
probabilities when it computes expectations.

### Parameter paths

Set the parameters in the regime where the household starts the period. In the example
above, `target` is `"target_regime"` and `kernel` is `"joint_draw"`.

```text
params[source][target][kernel]["support"]
params[source][target][kernel]["probabilities"]
params[source][target]["next_wealth"]
```

### Outputs onto a stochastic process

An output may target a stochastic process as well as an ordinary grid, which is how
correlated innovations land on a grid pylcm discretized rather than one discretized by
hand. The output law still names a physical value. Because the target's value function
is stored on the process's nodes, that value reaches the continuation as its
coefficients in the node basis — the hat weights of linear interpolation. Naming a node
reads that node alone; naming a point between nodes reads the linear interpolation of
the target's value function, which is the only reading its nodes support. Those weights
are not probabilities, so they never enter the lottery a certainty equivalent is taken
over: see
[Preference aggregation](../methods/preferences.md#interpolation-is-not-a-lottery).

The output law displaces the process's own law on that edge, so the correlation the
kernel imposes is what the target is entered at. The support is the contract: a value
outside the process's grid has no representation in that basis and yields `NaN`, which
the caller's value function reports rather than extrapolating.

(api-age-specialization)=

## Age specialization

`AgeSpecializedFunction(build, signature)` and
`AgeSpecializedGrid(build, signature=None)` produce age-specific declarations during
model construction. `build(age)` returns the function or continuous grid for that age.
`signature(age)` returns a stable hashable key; equal keys must mean identical resolved
behavior because those periods may share one compiled program. A function requires
`signature`. A grid may omit it: the key is then the built grid's class, node dtype and
exact node bytes. Because model construction may resolve the same age multiple times,
`build(age)` must also be deterministic and side-effect-free.

Exact function placement:

- accepted in `functions` and `constraints` of non-terminal regimes, as a member's
  utility in a `CollectiveUtility`, and as the `lower` argument of
  `post_decision_lower_bound`;
- not accepted as a Pareto weight, a Koopmans aggregator, a function in a
  `JointTransition`, a `Gate` or a `CompositionAction`, the predicate inside a
  `Condition`, or a parameter of a shock law; the error names the place, and a plain
  function that reads `age` works there;
- not accepted as the regime transition, inside `StochasticTransition`, or directly as a
  state-transition value;
- a state law may be a plain function that reads an age-specialized helper;
- terminal regimes do not accept age-specialized functions;
- additional DataFrame targets may not depend on them because published target functions
  use a representative age.

`AgeSpecializedGrid` is accepted only as a top-level continuous-state grid. It is not an
action, discrete/process grid, runtime-points grid, or a member of a carried
`Phased(solve=callable, simulate=Grid)` state. Grid class, node count, shape, dtype and
`off_grid` rule remain constant across ages.

Factories run while the model is built. Solve, simulation, compilation, and diagnostics
select the already-resolved period objects and never call `build(age)`.

(api-solve-and-simulation-phases)=

## Solve and simulation phases

`Phased(solve=..., simulate=...)` is the outermost wrapper for declarations that may
differ by phase:

- `Model.edges` accepts perceived and actual source–destination topology, each phase
  with its own `Transition` laws; ordinary per-target mappings may declare different
  solve and simulate target keys, and a `Transition` law may itself be `Phased` with
  matching transition forms;
- `functions` and `state_transitions` accept phase-specific variants;
- `koopmans_aggregator` accepts one callable per phase;
- `states` accepts the special carried-state form
  `Phased(solve=callable, simulate=Grid)`.
- `joint_transitions[target][kernel]` accepts `Phased` around the whole
  `JointTransition`.

Constraints, actions and derived categoricals are phase-invariant and reject `Phased`.
Ordinary nested phase wrappers and wrappers inside per-target transition mappings are
invalid. Structured declarations own two additional, explicit seams:
`CollectiveUtility.utilities[member]` may hold a phase-specific utility, and a
`MemberRoute` may use a phase-specific `fallback`. These field-specific seams and the
whole-joint-kernel seam above are not permission to place `Phased` arbitrarily inside
mappings.

A carried state is derived during backward induction, so it adds no solve-grid axis, but
is seeded and evolved as a genuine simulation state. Its law of motion still belongs in
`state_transitions`.

Decisions use the solve law, while actual transitions use the simulate law. Every
simulation-visited node is solved with its own perceived continuation dependencies;
value-only nodes do not create realized visits. Each phase supplies valid probabilities
and state handoffs for its own edges. Use outer `Phased` state-transition mappings when
the two phases need different destination handoffs. A `Gate` is shared by both phases: a
target reached in both phases carries the equal `Gate` in both or none, and only the law
supplying its probability may differ.

Workflow: [Transitions](../user_guide/transitions.ipynb) and
[Age-specialized functions and grids](../user_guide/age_specialized.md). Rationale:
[Phase-dependent model structure](../explanations/phase_grammar.ipynb).
