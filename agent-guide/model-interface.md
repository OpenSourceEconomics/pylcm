## Model and Regime Interface

### Regime Definition

The `Regime` class defines a single regime in the model. The regime name is specified as
the key in the `regimes` dict passed to `Model`:

```python
# Non-terminal regime (its outgoing edges live in `Model(edges=...)`)
Regime(
    states={  # Pure outcome-space grids
        "wealth": LinSpacedGrid(...),
        "education": DiscreteGrid(category_class=EduStatus),
    },
    state_transitions={  # How states evolve over time
        "wealth": next_wealth,  # Deterministic transition
        "education": fixed_transition("education"),  # Fixed state (identity law)
    },
    actions={"action_name": Grid},  # Action grids (can be empty)
    functions={  # Must include "utility"; other functions optional
        "utility": utility_function,
        "name": helper_func,
    },
    constraints={"name": constraint_func},  # Optional: constraint functions
    koopmans_aggregator=CESAggregator(),  # Optional: overrides the model-level one
    certainty_equivalent=PowerMean(),  # Optional: overrides the model-level one
)

# Terminal regime (no outgoing edges, no state_transitions)
Regime(
    functions={"utility": terminal_utility},
    states={"wealth": LinSpacedGrid(...)},
)

# Target-dependent transitions (keyed by target regime name)
Regime(
    states={"health": DiscreteGrid(category_class=Health)},
    state_transitions={
        "health": {
            "working": StochasticTransition(func=health_probs_working),
            "retired": StochasticTransition(func=health_probs_retired),
        },
    },
    # Additional configuration may follow.
)

# Regime transitions: structure and law, declared on the model
Model(
    edges={
        # Several destinations at some source age: a `Transition` carries the law
        "working": Transition(
            targets={"working": AgeRange(start=25, exclusive_stop=65), "retired": 64},
            law=next_regime_func,
        ),
        # One destination at every source age: the graph is the law
        "retired": {"dead": AgeRange(start=65, exclusive_stop=90)},
        # "dead" has no outgoing edges, so it is terminal
    },
    # Additional configuration may follow.
)
```

**Regime Requirements:**

- `Regime` takes no regime transition. `Model(edges=...)` declares every regime
  transition, structure and law. A source maps to a plain `{target: source_ages}`
  mapping when every source age has exactly one destination (the graph is the law), or
  to `Transition(targets={target: source_ages, ...}, law=..., gates=...)` when some
  source age has several or a destination is gated. A regime with no outgoing edges is
  terminal. A `Transition` law is a regime
  name, plain deterministic function, `DeterministicTransition(func=...)`, full-vector
  `StochasticTransition(func=...)`, per-target scalar probability mapping, `ByAge`
  selecting complete laws, or `Phased` of those. `targets` is optional when the law
  names its targets (per-target mapping, regime name, or `ByAge` / `Phased` of those):
  it is then derived — each key at the non-final ages its case covers, each gate's route
  fallback regimes at the gated target's ages — and a supplied `targets` must equal it
  exactly (`ModelInitializationError` otherwise). A law over all targets requires
  `targets`. A `ByAge` law must select every age with several outgoing edges. A law is
  evaluated at every source age with outgoing edges, including single-destination ages,
  where it must put unit mass on that destination; its parameter slots do not depend
  on the horizon. Ordinary scalar probability cells require `StochasticTransition`.
- An argument of a regime function, constraint, state law, joint transition, composition
  action function or regime law that names a state or action only other regimes declare
  raises `ModelInitializationError` at model build (naming regime, function, argument
  and owning regimes), also when `fixed_params` supplies it. Gate predicates and route
  projections are exempt: they run on the target's grid, so such a name is an edge
  parameter there.
- An argument that names a state or action of its regime, in that phase, is annotated
  with the alias for its role and grid kind: `ContinuousState`, `DiscreteState`,
  `ContinuousAction`, `DiscreteAction` (`DiscreteGrid` is discrete, any other grid or
  process continuous). `Model(...)` refuses any other annotation, or none, in one
  `ModelInitializationError` listing regime, function, argument, found and expected
  (`src/lcm/_role_annotations.py`, called in `Model._init_declarations` after
  pruning). It covers functions, constraints, state and regime
  laws, joint-transition parts, Pareto weights, and gate predicates and route
  projections, which are checked against the TARGET's states and actions. Return
  annotations, parameters and derived values are not covered; a role alias on a name
  that is no state or action is allowed. A function shared by two regimes in which one
  name has different kinds is refused: write two functions (a union of aliases is not
  accepted). Functions the engine builds take the same aliases from
  `_lcm.argument_annotations.role_alias`; any other name they read takes the
  annotation its readers agree on (`agreed_annotation`); only an unread
  joint-transition node (`Any`) and a runtime parameter a condition reads
  (`FloatND`) take a fixed annotation.
  The check reads the functions the user wrote: a callable object the engine
  defines names them in `__lcm_source__`, `__lcm_sources__` (empty for a function
  the engine writes itself) or `__wrapped__`, and one that names none is refused
  with `ModelInitializationError`. A new engine wrapper declares its sources.
- Edge parameters belong to the edges: the parameter path of an edge-declared callable
  is its declaration path under `params["edges"]` — `[source][arg]` for a law over all
  targets, `[source][target][arg]` for a per-target cell (gated or not), and
  `[source][target]["predicate"][arg]`,
  `[source][target]["routes"][route]["fallback"][state][arg]` for a target's `Gate`.
  Values resolve from that path, `params["edges"][source][arg]` or the model level; a
  regime-level value never reaches an edge callable. Per-target state laws stay under
  their source regime.
- `koopmans_aggregator` and `certainty_equivalent` are optional: `None` means the regime
  takes the model-level value. Declaring either at the regime level requires declaring
  it in *every* non-terminal regime — no mixing with the model-level broadcast. Terminal
  regimes take neither and declaring one is an error. A household may key either slot
  by member (`{"f": CESAggregator(), "m": LinearAggregator()}`), every member named;
  member `m`'s params then live under `koopmans_aggregator_<m>` /
  `certainty_equivalent_<m>`. A bare declaration is shared by every member under the
  single key. `Decoupled` is declared for the household as a whole, never per member.
- `functions` must contain a `"utility"` entry (the utility function); checked when the
  model finalizes its regimes, not at `Regime` construction. In a model with stages, a
  regime that is not terminal may omit it when, at every age, a regime linked to it
  within the period declares one, by its edges or by a composition action that enters it
  (see `docs/user_guide/period_time.md`)
- `state_transitions` maps state names to transition functions. Every non-process state
  in a non-terminal regime must have an entry (checked at model build). An entry for a
  state outside the regime's own states must reach a target that carries it; one that
  no target carries is refused at model build.
  `fixed_transition(state_name)` marks a fixed state (identity law; its argument must
  match the dict key). `None` is rejected. Wrap in `StochasticTransition` for stochastic
  transitions.
- Per-target dicts in `state_transitions` map target regime names to transition
  functions — every reachable target carrying the state must be listed, and no
  unreachable or unknown target may be (checked at model build; narrow reachability with
  `Model.edges`). Within a per-target dict, stochasticity must be
  consistent (all `StochasticTransition` or none).
- Stochastic processes have intrinsic transitions and must NOT appear in
  `state_transitions`.
- Terminal regimes must have empty `state_transitions`.
- Regime, state, action, function, constraint, member and route
  names, and parameter arguments of model functions, cannot contain the reserved
  separator `__` and cannot start or end with `_`. `edges` is reserved as a regime, function
  and argument name

### Model Creation

```python
from lcm import AgeGrid, InitialNodes, categorical


@categorical(ordered=False)
class RegimeId:
    working: ScalarInt
    retired: ScalarInt


Model(
    regimes={  # Required: dict mapping names to Regime instances
        "working": working_regime,
        "retired": retired_regime,
    },
    ages=AgeGrid(
        start=25, inclusive_stop=75, step="Y"
    ),  # Or n_periods=...; exactly one
    regime_id_class=RegimeId,  # Required: dataclass mapping names to indices
    edges={"working": {"retired": 25}},  # Source → destination → source ages
    initial_nodes=InitialNodes(by_age={25: "working"}),  # Required: admissible starts
    description="Optional description",
    enable_jit=True,  # Control JAX compilation (default: True)
)
```

**Model-level regime slots (broadcast):**

`Model(functions=..., constraints=..., states=..., state_transitions=..., actions=...)`
accepts exactly what the regime-level slot accepts (incl. `Phased`, stochastic
processes, per-target dicts, `fixed_transition`). Each entry is merged into every regime
under the exactly-one-level rule — a name is defined at model level or regime level,
never both (ambiguity errors); a regime-level `None` masks the model entry (masking a
state also drops its broadcast law; an unbound mask errors). Broadcast laws are not
merged into terminal regimes.

**Model-level continuation slots:**

`Model(koopmans_aggregator=..., certainty_equivalent=...)` default to
`LinearAggregator()` and `LinearExpectation()`. Unlike the mapping slots above these are
single values, so the rule is all-or-nothing rather than per-name: declare each here, or
in every regime that has a continuation, never some of each (a mixed declaration
errors). Terminal regimes receive neither, and declaring either on one is an error.

Broadcast states and actions are pruned per regime by DAG reachability: a broadcast
variable survives only where a root computation (utility, the Koopmans aggregator,
constraints, derived categoricals, the regime transition, or a law of motion toward a
reachable target that keeps the state) transitively reads it. The two phase slices are
closed *jointly* to one least fixed point, not pruned one slice at a time, so a
simulation-side read can keep a solution-side entry law alive. Regime-level declarations
are never pruned. `model.pruned_variables` records the result per regime.

Declare device axes with `Model(execution_config=ExecutionConfig(sharded_states=...))`,
using model-level discrete states or the narrow continuous GridSearch route described in
`docs/user_guide/tuning.md`: one grid with nodes fixed at model build (`LinSpacedGrid`,
`LogSpacedGrid`, `PiecewiseLinSpacedGrid`, `PiecewiseLogSpacedGrid`, or
`IrregSpacedGrid(points=...)`; never `IrregSpacedGrid(n_points=...)`), the sole sharded
state, retained in every regime. Sharding follows pruning, regime by regime: a regime
that prunes the sharded state simply runs single-device, and only a state that *every*
regime prunes is refused. The narrow continuous route keeps the stricter rule — there
the state must be retained in every regime. Grids define outcome spaces only;
planner-owned widths live in `ExecutionConfig(axis_widths=...)` and name axes the
model's actual core programs declare.

**Model-level shock groups:**

`Model(shocks={group: ShockGroup(...)})` declares current IID shocks; a regime names the
groups it reads in `Regime(shocks=(...))`. A group with two or more shocks names their
order in `ShockGroup.order`, a tuple of shock names, in the same shape as
`CollectiveUtility.tie_order`. That order sets the base columns, the rows of
`correlation` and the column order of the node rule; the order of the `shocks` keys
means nothing. A single shock fills `order` itself. `Product` rules stay keyed by name.

```python
ShockGroup(
    shocks={"bonus": Normal(mu=0.0, sigma=0.1), "income": Normal(mu=0.0, sigma=0.2)},
    order=("income", "bonus"),
    correlation=((1.0, 0.4), (0.4, 1.0)),
    nodes=Product(income=GaussHermite(5), bonus=GaussHermite(3)),
)
```

**Model Requirements:**

- `edges` is required: `{source: {target: source_age_selector}}` for a source with one
  destination per source age, `{source: Transition(targets={target: selector, ...},
  law=..., gates=...)}` for a source with several at some age or a gated destination,
  or `Phased(solve=..., simulate=...)` with one such mapping per phase. `model.edges`
  keeps them as declared, laws included; `model.graph.edges` is law-free. Selectors are
  exact ages, nonempty tuples, integer ranges, or
  `AgeRange(start=..., exclusive_stop=...)`. An edge lands at the next `AgeGrid`
  coordinate. Terminal regimes have no outgoing edges.
- `initial_nodes` is required with no default. Use `InitialNodes(by_age={25: "working"})`
  or `InitialNodes(by_period={0: "working"})`, matching the model's clock. Values are a
  regime name or a nonempty sequence or set of names. For an age clock a bare mapping
  `{25: ("single", "couple")}` is the short form of `InitialNodes(by_age=...)`; nothing
  else is accepted. `model.initial_nodes` is a normalized
  immutable `InitialNodes`, mapping exact coordinates to sorted, unique regime tuples;
  `model.graph.initial_nodes` contains expanded pairs. Overlapping initial selectors
  union. Solve demand includes realized visits and their perceived value dependencies.
- Wrappers and decorator factories are targetless and shared by state and regime laws:
  `DeterministicTransition(func=...)`, `StochasticTransition(func=...)`,
  `@deterministic_transition()`, and `@stochastic_transition()`.
- `ByAge` selects numerical laws; it never declares roots or connectivity.
- `model.graph` is an immutable inspection result, not a user-constructed graph class.
  `graph.edges.solve` / `.simulate` retain declared edges with exact source ages;
  `.solution` / `.simulation` expose effective period-indexed graphs. `.nodes` contains
  valued age–regime pairs and `.visited_nodes` contains realized reachable pairs.
  `.pruned_edges["solve" or "simulate"]` maps `(source_age, source, target)` to
  `"fixed_zero_probability"` for construction-fixed zero proofs.
- `regime_id_class` must be a dataclass with fields matching regime names (use
  `@categorical`)
- Field values are consecutive `ScalarInt` (0-d `jnp.int32`) scalars starting from 0,
  auto-assigned by `@categorical`

### Core Methods

- `model.solve(params=params, log_level="debug")` - Solve the model and return a
  `SolutionResult`; value arrays live in `solution.values`
- `model.simulate(params=params, initial_conditions=initial_conditions, solution=solution, log_level="debug")`
  \- Simulate forward from the complete result. Omit `solution` to solve automatically.
- `log_level` is **required** on both `solve()` and `simulate()`
  (`off < warning < progress < debug`) and controls console output.
- `runtime_checks=True` is the default on both calls. Enabled numerical checks raise
  at every log level, including `"off"`; set `runtime_checks=False` explicitly to skip
  them. Construction, parameter schema, initial-condition structure and solution
  identity checks remain active. Use `"debug"` for additional diagnostic statistics.
- `model.validate_initial_conditions(initial_conditions=..., params=...)` and
  `model.initial_conditions_feasibility(initial_conditions=..., params=...)` check a
  population without solving or simulating; the second returns a per-subject boolean
  mask in caller order. They take the `simulate` input forms (mapping or DataFrame), no
  `log_level`, apply every initial-condition check `simulate` applies (including the
  `own_member` declaration of a collective start) and always raise on malformed
  structure. At present they run in one eager pass on one device without memory
  admission or padding; the verdict does not depend on that. Unsupported checks
  (age-specialized constraint ancestors with subjects at several ages) raise
  `UnsupportedOperationError`.

`model.validate_transitions(params=params)` runs the transition preflight used by
`solve(runtime_checks=True)` without backward induction. It returns `None` on success
and raises the same first diagnostic for invalid regime probabilities, stochastic state
laws or joint transition supports and probabilities. It checks active periods and phase
grids with numerical checks always enabled and no console output. Utilities, solver
outputs and general deterministic next-state finiteness are outside this preflight.

### Discrete values and codes

`DiscreteGrid(values=jnp.array([0, 5, 10]))` declares a discrete variable by its numbers;
`values` is always a one-dimensional NumPy or JAX array, never a list or tuple; the
same holds for `IrregSpacedGrid(points=...)` and `TauchenAR1Process.on_nodes(nodes=...)`. A user
function reading `experience` receives the value (pandas: the category); reading
`experience_code` receives the int32 position (pandas: the code). `<name>_code` exists
for every discrete state and action, and for a category class equals `<name>`. Index
parameter arrays with the code, `wage_premium[experience_code]`, and label the
`pd.Series` level `experience` with the values; pylcm aligns it to grid order.
`table[experience]` on a value grid is refused at model build, and no state, action,
function or constraint may be named `<name>_code` for a discrete `<name>`.

### Derived Categoricals

When parameters are indexed by a DAG function output (not a model state/action), declare
`derived_categoricals={"name": DiscreteGrid(category_class=CategoryClass)}` on the `Regime` that uses
it. For convenience, model-level `derived_categoricals` on `Model(...)` are broadcast to
all regimes under the exactly-one-level rule — a name is declared at model level or
regime level, never both (ambiguity errors, also when the grids match). Functions used
as derived categoricals must return **integer** types, not booleans — JAX cannot use
booleans as array indices inside JIT. Use `jnp.int32(...)` to cast.

### Collective regimes and value-dependent choice

Every regime has **members**: `Regime.members` is `("self",)` for a regime declared
with a plain utility function, and the `utilities` keys of a `CollectiveUtility`, in
the order its `tie_order` names (required with two or more members), for a household;
that order fixes the trailing axis of `V` and of every published array and breaks ties
in the joint choice. The order of the `utilities` mapping means nothing. A household may not name a member `"self"`. Everything is declared in a
slot that already exists: the regime's utility, its `composition_action`, and the `Transition` on its
`Model(edges=...)` entry:

```python
Regime(
    functions={
        "utility": CollectiveUtility(
            utilities={"f": u_f, "m": u_m}, tie_order=("f", "m")
        )
    },
)

# The gate lives on the source's edges, beside the law, keyed by TARGET
Model(
    edges={
        "couple": Transition(
            # targets derived: the law's keys plus each route's fallback regime
            law={"couple": StochasticTransition(func=stays_married)},
            gates={
                "couple": Gate(
                    predicate=above_wealth_floor,  # Boolean, on the target's states
                    routes={
                        "f": MemberRoute(target_member="f", fallback=alone_f)
                    },
                    off_grid="pointwise",  # or "reject"
                )
            },
        ),
    },
    # Additional configuration may follow.
)
```

- `Transition(roles={"couple": "f"})` is the plain edge from a singleton source into a
  collective target: the row continues as member `f`, and a landing with no
  feasible action raises `NoFeasibleActionError`. It is lowered into the always-open
  gate whose fallback is the target itself in that role, so the source has a gated
  source's scope. Refused at build, naming source, target and role: a non-collective
  target, an unknown role, a collective source, a target the transition never reaches,
  a target with a gate as well.
- **The transition key is always the GATE-OPEN target.** An edge that may dissolve a
  couple is keyed by the *continuing* collective regime. Keying it by the singleton
  would send both partners there whenever the couple stays together.
- `routes` is keyed by **source** member; a singleton source declares exactly one
  route. Each route owns four destinations: the open regime (the dict key) and role
  (`target_member`), and the closed regime and role (`fallback.regime`,
  `fallback.member`).
- One `Gate` per target, valid at every age the target is reached and in both phases;
  never inside `ByAge` / `Phased` (only a route `fallback` may be `Phased`). With
  `Phased` edges, a target reached in both phases carries the equal `Gate` in both or
  none. A gate on a target the `Transition` never reaches is refused.
- A gate predicate reads target states, params, `period` and `age`, never a value: an
  argument named `V_target`, `V_target_<s>` or `D_target` raises `GateReadsValueError`
  when the `Gate` is declared, and `Gate` takes no `references`. A move decided by
  comparing values is a `CompositionAction` in `Regime(composition_action=...)` of the regime that decides:
  formation with a `Consent` rule on the single's regime, dissolution with `PCOnActions`
  or `MutualConsent` on the household's. The Boolean-dtype requirement is checked **at
  evaluation**, i.e. on the first `solve()`, not at build.
- For a destination in the same stage, the payoff of a composition action is the
  destination's problem value at the projected state, without the destination's own
  composition action; under `Consent` it is the staying value of the formed regime with several members. A
  destination in a later stage of the period contributes its value at that stage, which
  includes its own composition action: an agent changes its composition at most once per
  step, and the limit holds within the step of departure only. Within one step a rule read through a staying value reads problem values only;
  a longer chain is refused. See
  `docs/adr/0004-one-noun-members-and-the-rule-of-the-deciding-regime.md`.
- A household admits `taste_shocks` only when exactly one member has a positive Pareto
  weight (the decider), and not with a `composition_action`, with `shocks`, or when another regime's
  exit reads its decision.
- `ParetoObjective(weights=...)` scalarizes the household; a weight may read the
  regime's states and `period`/`age`, never an action. Its other arguments become free
  parameters under the `pareto_objective` key. Omit it for equal weights.
- An edge projection's free arguments become that edge's params, under
  `params["edges"][source][target]`.
- Member identity is **per row**: seed `initial_conditions["own_member"]`
  whenever the starting regime's forward closure contains a collective regime declaring
  a transition with more than one route or an exit with targets for more than one
  member. A row keeps its role across an ordinary regime transition, so such a
  transition or exit it runs into later demands the seed, while one in a regime the
  cohort can never reach demands nothing. It is published as an
  `own_member` column, missing for singleton rows.
- `GatedEdge` and `gated_edges` are the **lowered** form these
  declarations decompose into. Write the declarations.

See `docs/user_guide/collective_regimes.md` and `docs/reference/collective_regimes.md`.

### Case-piece solver (NB-EGM)

`NBEGM` (from `lcm.solvers`) is the endogenous-grid solver for a 1-D consumption-saving
regime whose budget is split by a binary case boundary on the liquid state (e.g. a
Medicaid asset test). The model author exposes the split with metadata-only decorators
(`lcm.case_boundary`, `lcm.piece`); the solver runs EGM per case,
NaN-dead masks each case to the region where its predicate is consistent with the
recovered state, and merges the cases on the liquid grid with the branch-aware upper
envelope.

```python
import jax.numpy as jnp

import lcm
from lcm.typing import FloatND

# Medicaid asset test: eligible while liquid wealth is below the limit.
medicaid_eligible = lcm.case_boundary(
    condition=lcm.ref("liquid") < lcm.ref("medicaid_asset_limit"),
    kind="jump",
)


@lcm.piece(output="subsidy", when=medicaid_eligible)
def subsidy_medicaid(subsidy_high: float) -> FloatND:
    """Subsidy into market resources for the Medicaid-eligible (low-asset) case."""
    return jnp.asarray(subsidy_high)


@lcm.piece(output="subsidy", otherwise=medicaid_eligible)
def subsidy_private(subsidy_low: float) -> FloatND:
    """Subsidy into market resources for the private (high-asset) case."""
    return jnp.asarray(subsidy_low)


# The kernels form cash-on-hand themselves, so the regime declares pylcm's own
# node rather than a local spelling of the same arithmetic.
resources = lcm.cash_on_hand_with_subsidy
```

- `lcm.case_boundary(*, condition, kind)` declares one executable, inspectable split.
  `condition` is exactly one `<`, `<=`, `>` or `>=` comparison built from `lcm.ref`;
  conjunctions, unions, equality tests and opaque callables are rejected, because they
  do not identify one ordered split with unambiguous ownership. Ownership of the exact
  boundary point falls out of the operator — `<` leaves equality to the `otherwise`
  side, `<=` gives it to `when` — and is not a separate argument. `kind` is
  `"continuous_kink"`, `"jump"`, or `"hard_constraint"`.
- `lcm.piece(output=…, when=…|otherwise=…)` marks the smooth formula for one side of an
  output. The decorator only attaches metadata and returns the function unchanged, so
  the model still solves identically under `GridSearch`.
- The case-piece route is scoped narrowly, and everything outside it is refused at model
  build. A case-piece regime must split exactly one output, named `subsidy`, on a
  boundary that is `equality="otherwise"`, `kind="jump"`, and declared on the liquid
  state; each piece reads only flat params, never a state or action; and the regime
  declares no discrete action and no taste shocks. Kinks, floors, and every other
  bracket shape go through `lcm.piecewise_affine` instead — see
  `docs/methods/nonconvex_budgets.md` for the choice between the two declaration forms
  and `docs/reference/piecewise_affine.md` for the decorator contract.
- The case-piece kernels form cash-on-hand themselves rather than calling the regime's
  budget node, so the route accepts pylcm's own declaration of that form by identity:
  `lcm.cash_on_hand_with_subsidy`. A budget they cannot form goes through a
  `lcm.piecewise_affine` schedule with a `post_decision_function`, or `GridSearch`.
- The liquid law is read, not assumed: NBEGM takes the landing points the declared law
  reaches on the savings grid and their derivative, so any term the modeller writes is
  solved. The law states them as a function of a post-decision savings node — named
  `savings` by default, otherwise named to `NBEGM(post_decision_function=...)` — and a
  law in displacement form (`next_liquid(resources, consumption, ...)`) is refused at
  build. `lcm.liquid_law_from_savings` is the conventional form and stays an ordinary
  executable function, so the same model solves identically under `GridSearch`.
- The solver's `validate` runs an AST + JAXPR smoothness gate over the user economic
  nodes reachable in each case (rejecting hidden `if`/`where`/`searchsorted` branching);
  mark a reviewed numerical `clip`/`max`/`abs` helper with `@lcm.smooth_helper` to
  exempt it.

### SimulationResult

`simulate()` returns a `SimulationResult` object:

```python
result = model.simulate(
    params=params,
    initial_conditions=initial_conditions,
    log_level="debug",
)

# Convert to DataFrame (deferred computation)
df = result.to_dataframe()

# With additional computed targets (utility, functions, constraints)
df = result.to_dataframe(additional_targets=["utility", "consumption"])

# All available targets
df = result.to_dataframe(additional_targets="all")

# Integer codes instead of categorical labels
df = result.to_dataframe(use_categorical_codes=True)

# Keep the frozen post-entry terminal-regime rows (absorbing representation);
# the default (terminal_rows="first") emits each subject's terminal entry row only
df = result.to_dataframe(terminal_rows="all")

# Access metadata
result.regime_names  # tuple[str, ...], in the order of the regime ids
result.state_names  # tuple[str, ...], declared order, first occurrence by regime id
result.action_names  # tuple[str, ...], declared order, first occurrence by regime id
result.n_periods  # int
result.n_agents  # int
result.available_targets  # tuple[str, ...], sorted - computable additional targets

# Access raw data for advanced users
result.raw_results  # dict[RegimeName, dict[int, PeriodRegimeSimulationData]]
result.flat_params  # FlatParams
result.period_to_regime_to_V_arr  # dict[int, dict[RegimeName, FloatND]]

# Persistence: writes `arrays/` (orbax), `V_arr/` (the solved values),
# `metadata.pkl` (cloudpickle), and `simulated_data.arrow` (feather of
# `to_dataframe`).
# `directory` is a pathlib.Path, not a str.
from pathlib import Path

result.save(directory=Path("path/to/dir"))
loaded = SimulationResult.load(directory=Path("path/to/dir"))
```

### SolutionResult

`model.solve()` returns an `lcm.solver_api.SolutionResult` that keeps values, artifacts,
metadata, and explicit omission reasons separate. Its default retention keeps replay
artifacts, while persistence-oriented retention keeps exactly those artifacts whose
declared policy permits serialization. `model.simulate(solution=...)` checks the durable
model fingerprint, solution-relevant canonical parameters, compatibility versions, and
all required artifact descriptors before consuming the result. Descriptors are owned by
the canonical model and include exact container structure, leaf dtypes and shapes,
ordered axes, state and action roles, categorical domains, and consumer routing.
`SolutionResult.save()` and `lcm.persistence.load_solution()` use the versioned,
non-executable solution archive format; non-persisted artifacts remain explicit
omissions. Solver plugins can be written against `lcm.solvers`, `lcm.solver_api`,
`lcm.typing`, and `lcm.grids`, and can validate their boundary implementation with the
published out-of-tree conformance suite. The solver API and archive format remain
explicitly versioned experimental interfaces rather than stable compatibility promises.

### Initial Conditions Format

Initial conditions use a flat dictionary with state names plus `"regime_id"`:

```python
initial_conditions = {
    "wealth": jnp.array([1.0, 2.0, 3.0]),
    "health": jnp.array([0.5, 0.8, 0.3]),
    "regime_id": jnp.array([RegimeId.working, RegimeId.working, RegimeId.retired]),
}
```

### Key Attributes

- `model.get_params_template()` - Mutable copy of the parameter template (dict by regime
  name, plus an `"edges"` root for edge-declared callables)
- `model.user_regimes` - Immutable mapping of regime names to plain `Regime` objects:
  the regimes as the model runs them, finalized at model build (model-level slots
  merged, Koopmans aggregator injected, completeness validated), still in user
  vocabulary
- `model._regimes` - Immutable mapping of regime names to canonical `Regime` objects
  (`_lcm.engine.Regime`) produced by `process_regimes`. Private — the canonical form is
  engine-internal; user code should read `user_regimes`.
- `model.pruned_variables` - Immutable mapping of regime names to the broadcast
  states/actions pruned from that regime by DAG reachability
- `model.ages` - The AgeGrid defining the lifecycle, or `None` in period mode
- `model.n_periods` - Number of computational slots, including explicit terminal slots
- `model.regime_names_to_ids` - Immutable mapping from regime names to integer indices

Period models use `InitialNodes(by_period={0: "working"})`, `PeriodRange` and `Periods`
in graph declarations, and `period` in simulation inputs. `ByPeriod` and
`PeriodSpecializedFunction` / `PeriodSpecializedGrid` preserve their age counterparts'
contracts while taking integer periods. Never infer an age from an integer period.
See [period time](../docs/user_guide/period_time.md) for temporal parameters and the
mandatory distinction between computational stages and economic time.
