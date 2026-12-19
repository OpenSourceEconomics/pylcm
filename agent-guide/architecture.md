## Architecture

The full source map — every package under `src/lcm` and `src/_lcm` with its
responsibility, the execution-planning layer, and the forward-simulation vocabulary —
is [Internal Architecture](../docs/explanations/architecture.md). This page is the
short form an agent needs before editing.

### Core Components

**Model Definition (`src/lcm/model.py`, `src/lcm/regime.py`)**

- `Model`: User-facing class for defining dynamic choice models
- `Regime` (from `lcm.regime`): User-facing regime definition with utility, constraints,
  functions, actions, states, and state transitions (the `state_transitions` field).
  `Regime` takes no regime transition; that lives in `Model.edges`.
- `Phased(solve=..., simulate=...)`: phase-specific variants of a regime-slot value
  (functions, states, state transitions) or of `Model.edges`. A bare value broadcasts
  to both phases.
- `Model.edges` is mandatory and declares every regime transition, structure and law.
  A source maps to a plain `{target: source_ages}` mapping when every source age has one
  destination (the graph is the law), or to `Transition(targets=..., law=...)` when some
  source age has several. A regime with no outgoing edges is terminal. The whole mapping
  may be `Phased(solve=..., simulate=...)`. Each edge lands at the next grid age.
- `initial_nodes` is mandatory: `InitialNodes(by_age=...)` or `InitialNodes(by_period=...)`,
  or for an age clock the bare mapping `{age_selector: regime_names}`, which means
  `InitialNodes(by_age=...)`. These admissible starts are normalized to immutable exact
  pairs and carry no probability weights.
- Targetless `DeterministicTransition` / `StochasticTransition` and their decorator
  factories mark numerical laws shared by state and regime transitions. Plain functions
  are deterministic. `ByAge` selects laws, while graph edges own support.
- `model.graph` snapshots immutable declared phase edges, effective period-indexed
  `.solution` / `.simulation` graphs, valued `.nodes`, realized `.visited_nodes`, and
  phase-specific `.pruned_edges` with fixed-zero proof reasons. There is no public graph
  constructor. Fixed-zero pruning retains declared edges for inspection.

**Canonical Processing (`src/_lcm/engine.py`)**

- The pipeline from user input to engine form: `Regime` → finalized `Regime` (same
  class, post-merge) → `PhasedRegimeSpec` (phase split + canonical laws) →
  `_lcm.engine.Regime` (compiled function sets).
- Capture state, action and constraint names before freezing declarations at the
  `Model` and `Regime` boundaries. Model slots precede regime slots after masking.
  `state_order`, `action_order` and `constraint_order` carry those layouts. State
  axes may still group by topology and sharding, and action order breaks ties.
  Use `Regime.replace` for newly authored slots and `Regime.rebuild` for internal
  transformations. Rebuilding retains surviving names in order. When adding or
  renaming entries, supply the complete new layout before validation.
- `finalize_regimes` (`src/_lcm/regime_building/finalize.py`): finalizes each user
  `Regime` at model build into the form the model actually runs — model-level
  `derived_categoricals` merged in, the model-level Koopmans aggregator and certainty
  equivalent injected, completeness validated (a `utility` entry, state-transition
  coverage, state/action overlap, distributed-grid rules). The result is a plain
  `lcm.regime.Regime`, still user vocabulary, so the params template reads the user's
  coarseness off it. Internal signatures mark the post-merge form with
  `FinalizedUserRegime` (defined in `finalize.py`) — an alias the type checker treats as
  plain `Regime`; it enforces nothing and only documents that finalization has happened.
  A bare `Regime` validates only local, value-shape properties at construction —
  completeness may be satisfied only at the model level.
- `canonicalize_phased_regimes` (`src/_lcm/regime_building/canonicalize.py`): the model-level
  canonicalization stage. Rewrites every phase slice's laws into the canonical
  target-granular form `Mapping[RegimeName, law]` over exactly the reachable targets
  carrying the state in that phase — bare laws broadcast, per-target dicts pass through,
  `fixed_transition` entries desugar into per-target identities. Reachability has a
  single source of truth — each phase's resolved `Model.edges` declaration —
  and is resolved once; the engine-side extraction is a pure
  transpose. Rule: the params template reads the user (finalized) spec, the engine reads
  the canonical spec.
- `Regime` (from `_lcm.engine`): Canonical representation produced by `process_regimes`
  from a user-facing `Regime`. Internal engine code threads this form. Inside boundary
  files that import both, alias the user form as
  `from lcm.regime import Regime as UserRegime`.
- The canonical `Regime` carries only phase-invariant data plus two frozen phase
  namespaces — every phase-dependent read names its phase in the access path:
  - `regime.solution` (`SolutionPhase`): solve variables and grids (a carried state
    contributes no axis; productmap order), compiled solve function sets,
    `state_action_space()`.
  - `regime.simulation` (`SimulationPhase`): per-subject variables (solve states plus
    carried-only states, appended — not a productmap order), grids including each
    carried state's domain, `carried_only_state_names` / `carried_grids`, compiled
    simulate function sets. Its published `functions` are imputation-free (carried
    states are leaves fed with carried values); only the decision functions (Q_and_F /
    argmax) keep the solve imputation.
- `normalize_regime_phases` (`src/_lcm/regime_building/phases.py`) is the single
  phase-resolution boundary: it expands every regime slot into per-phase
  `RegimePhaseSpec` slices (`PhasedRegimeSpec.solution` / `.simulation`) and applies the
  phase grammar. Phase is a broadcast dimension of the user spec — a bare slot value
  applies to both phases, `Phased(solve=..., simulate=...)` specifies each phase
  explicitly:
  - `functions` and `state_transitions` accept `Phased` (per-phase implementations /
    laws of motion). `Model.edges` accepts `Phased`, each phase with its own
    `Transition` laws; a `Transition` law may itself be `Phased` with matching forms.
    Ordinary per-target mappings may have different target sets. Each phase
    supplies probabilities and handoffs for its own edges; gated targets retain
    shared gates and routes.
  - `states` accept `Phased(solve=callable, simulate=Grid)` — the carried state: derived
    (no grid axis) during backward induction, a genuine seeded-and-evolved state in
    simulation, with its law of motion in the regular `state_transitions` slot. All
    other solve/simulate combinations are rejected.
  - `constraints`, `actions`, `active`, and `derived_categoricals` are phase-invariant;
    `Phased` is rejected there with an explanation. `Phased` is outermost-only (never
    inside a per-target dict) and never nested.
- `StateActionSpace`: Manages state-action combinations for solution/simulation
- Physical demand follows simulate edges from admitted roots. Each visited node
  is solved using its solve edges and value reads; value-only nodes recursively
  contribute solve dependencies without creating realized visits.
- `prune_fixed_regime_support` removes ordinary scalar per-target cells proved
  exactly zero through construction-fixed dependency provenance before demand
  and lowering. State/action/time/free and coordinate-indexed fixed dependencies
  retain edges. Removed explicit handoffs and consumed fixed-key provenance are
  handled together; mass is never renormalized. Invalid and all-zero laws retain
  their probability validation obligations.
- `PeriodRegimeSimulationData`: Raw simulation results for one period in one regime

**Koopmans Aggregation (`src/lcm/koopmans_aggregation.py`)**

- `LinearAggregator()`: the aggregator `U + β · CE`, and the model-level default. Called
  with `(utility, CE, discount_factor)`.
- `CESAggregator()`: the CES form, called with
  `(utility, CE, discount_factor, intertemporal_elasticity_of_substitution)`; pair with
  `certainty_equivalent=PowerMean()` for the full Epstein-Zin recursion. Neither name
  states a preference class — the form alone is not Epstein-Zin, and
  `LinearAggregator()` is time-additive only alongside `LinearExpectation()`. Both are
  weighted power means over the same kernel (`_lcm.power_mean.weighted_power_mean`) —
  the aggregator averages `(utility, CE)` at weights `(1-β, β)` and exponent `1 - 1/ψ`,
  the certainty equivalent the continuation lottery at exponent `1 - risk_aversion` — so
  a range one survives the other survives too. The naive `**` form of either loses the
  value entirely at small inputs and reverses action rankings near its unit-exponent
  limit.
- Both subclass `KoopmansAggregator`, which is a marker and a place to state the
  contract — it deliberately declares no parameter-name property, because an
  aggregator's signature is the sole declaration of what it consumes. The slot takes any
  callable with the same convention, so a form neither class covers stays a plain
  function.
- A regime's aggregator lives in the `koopmans_aggregator` slot, not in `functions`; its
  parameters beyond `utility` and `CE` surface in the params template under the
  pseudo-function key `koopmans_aggregator`. `Phased(solve=..., simulate=...)` gives the
  two phases different aggregators.

**Value Function Representation (`src/_lcm/regime_building/V.py`)**

- `VInterpolationInfo`: Metadata for working with function outputs on state spaces

**Solution (`src/_lcm/solution/`)**

- `backward_induction.py`: the backward-induction loop that drives whichever solver each
  regime declares. It dispatches that solver's core programs, rolls published values and
  continuation artifacts up a period, and releases a buffer once its last declared
  consumer has returned.
- `contract.py`: the seam every solver meets the loop through. The shipped solvers are
  GridSearch, EGM, DC-EGM, NEGM, NB-EGM and N-NB-EGM (`shipped_solvers.py`).
- Entry point: `model.solve()` method

**Simulation (`src/_lcm/simulation/`)**

- `simulate.py`: Forward simulation of solved models
- `programs.py` / `runtime.py`: the per-regime work declared as planner-owned programs,
  and the lowering and dispatch of it. Subject parallelism is an explicit
  `SubjectShardable` declaration, never inferred from a leading extent: a gate fold
  declares no subject argument and is replicated, a gate route declares five and is
  partitioned.
- `SimulationResult` (`src/lcm/result.py`): result object with deferred DataFrame
  computation
- Entry point: Model methods (`solve()`, `simulate()`)

**Execution planning (`src/_lcm/execution/`)**

- Resolves the public `ExecutionConfig` against what the model declares, before anything
  compiles: per-regime submesh placement, the six-kind transfer catalogue for declared
  value reads, remaining-consumer liveness and donation, the wave schedule, the
  device-memory budget (request capped by each device's pool limit less its headroom
  fraction), and the workspace widths that fit inside it.

**Grid System (`src/lcm/grids.py`, `src/lcm/processes.py`)**

The public classes below are defined in `lcm.grids` and `lcm.processes`; their abstract
bases, validators, coordinate helpers and quadrature machinery live in `src/_lcm/grids/`
and `src/_lcm/processes/`, which never import the public modules at load time.

- `DiscreteGrid`: Categorical variables with string labels (pure outcome space).
- `LinSpacedGrid`: Linearly spaced grid (start, stop, n_points).
- `LogSpacedGrid`: Logarithmically spaced grid (start, stop, n_points).
- `IrregSpacedGrid`: Irregularly spaced grid (points tuple).
- `PiecewiseLinSpacedGrid`: Piecewise linearly spaced grid with breakpoints.
- `PiecewiseLogSpacedGrid`: Piecewise logarithmically spaced grid with breakpoints.
- `AgeGrid`: Lifecycle age grid (start, stop, step or exact_values)
- `@categorical(ordered=...)`: Decorator factory for creating categorical classes with
  auto-assigned `ScalarInt` (0-d `jnp.int32`) codes. Requires explicit `ordered=True` or
  `ordered=False`. Every field must be annotated as `ScalarInt` (from `lcm.typing`) —
  other annotations raise `CategoricalDefinitionError` at decoration time.
- **Stochastic processes** (in `src/lcm/processes.py`): `UniformIIDProcess`,
  `NormalIIDProcess`, `LogNormalIIDProcess`, `NormalMixtureIIDProcess`,
  `TauchenAR1Process`, `RouwenhorstAR1Process`, `TauchenNormalMixtureAR1Process`. These
  bundle a discretized grid and its transition mechanism — they go in `states` and must
  NOT appear in `state_transitions`. Import directly from `lcm`
  (`from lcm import NormalIIDProcess`).

Grid class hierarchy: `Grid` is the base class. `ContinuousGrid(Grid)` is the base for
continuous grids with `get_coordinate` method. `UniformContinuousGrid(ContinuousGrid)`
is for grids with start/stop/n_points (LinSpacedGrid, LogSpacedGrid inherit from it).
Other continuous grids (IrregSpacedGrid, PiecewiseLinSpacedGrid, PiecewiseLogSpacedGrid)
inherit directly from ContinuousGrid. `_ContinuousStochasticProcess(ContinuousGrid)` is
the base for the stochastic process classes. `DiscreteGrid` supports stochastic
transitions via `StochasticTransition`-wrapped callables in `state_transitions`.

Grids are pure outcome-space definitions — they define what values a variable can take.
**State transitions** live on the `Regime` via the `state_transitions` field, which maps
state names to transition functions (`fixed_transition(state_name)` for fixed states).
Wrap in `StochasticTransition` for stochastic transitions. Per-target dicts map target
regime names to transition functions for target-dependent transitions.

### Processing Pipeline

1. User defines `Regime`(s) with grids, functions, states/actions
1. User creates `Model` from a dict of regimes with `ages` and `regime_id_class`
1. `finalize_regimes()` merges the model-level slots into each regime, injects the
   Koopmans aggregator and certainty equivalent, and validates completeness; the result
   is still a plain `lcm.regime.Regime`, which the params template reads
1. `prune_broadcast_variables()` weeds the broadcast states and actions per regime by
   DAG reachability, closing both phase slices jointly to one fixed point
1. `normalize_regime_phases()` expands every slot into per-phase `RegimePhaseSpec`
   slices, then `canonicalize_phased_regimes()` rewrites each slice's laws and regime
   transition into the canonical target-granular form
1. `process_regimes()` converts the canonical spec into `_lcm.engine.Regime` objects and
   pre-compiles optimization functions
1. Execution planning (`_lcm/execution/`) resolves `ExecutionConfig` into placement,
   transfers, the device-memory budget and the workspace widths admission allows
1. `model.solve()` performs backward induction using dynamic programming
1. `model.simulate()` performs forward simulation using solved policy functions
1. `SimulationResult.to_dataframe()` creates flat DataFrame output

### Key Numerical Components

- **Value Functions**: Computed via backward induction
- **Policy Functions**: Optimal actions given states
- **Q Functions**: Action-value functions for discrete choices
- **State Transitions**: Next period state computation
- **Constraints**: Feasibility filtering for state-action combinations

### Testing Structure

- `tests/test_models/`: Shared test models (deterministic, stochastic variants)
- `tests/solution/`: Tests for solution algorithms
- `tests/simulation/`: Tests for simulation functionality
- `tests/regime_building/`: Tests for regime compilation pipeline
- `tests/execution/`: Tests for placement, transfers, liveness and admission
- `tests/egm/`: Tests for the EGM family's kernels, envelopes and outer search
- `tests/constraints/`: Tests for declared constraints and their routes
- `tests/params/`: Tests for params templating and canonicalization
- `tests/ci/`: The collection-time execution-policy markers and their validation
- `tests/candidate_certificate/`: Source seals and the certificate corridors
- `tests/conformance_solver/`: The out-of-tree solver exercising the public contract
- `tests/data/`: Analytical solutions and regression test data
