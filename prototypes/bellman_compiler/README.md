# Bellman compiler prototype

A small, self-contained prototype of the factored solver proposed in EP-01 (`pylcm_ideas/ep-01-bellman-compiler.md`). It compiles a pylcm regime into a
plan of small dense steps instead of the brute-force search over states × actions × draws, and checks every result against `GridSearch`.

It is a prototype: it lives outside `src/`. Its simulation reads decision inputs pylcm hands to replay readers that ask for them
(`ReplayInputs`, an extension of pylcm's solver API made alongside it); everything else uses pylcm as it is. It runs two ways:

- **As a pylcm solver**: `Regime(..., solver=FactoredGridSearch())`, solved by `model.solve()` like `GridSearch`
  (`bellman_compiler/pylcm_solver.py`). `FactoredGridSearch` subclasses `GridSearch`: a regime the IR cannot lower gets GridSearch's own
  kernels, and `model.simulate()` decides with the solve's own plan (see *Simulation*). At `Model(...)` the solver decides
  per regime and builds one program per period group; when pylcm first lowers a program inside `model.solve()`, the program lowers the
  IR from pylcm's build context (on a thread of its own, outside pylcm's trace), plans it, compiles its candidate schedules and admits
  one by XLA's memory analysis. Regimes with shocks, age/period-specialized declarations, or targets whose state grid comes from the
  parameters use GridSearch's kernels for now.
- **Standalone**: `bellman_compiler.solver.solve(model, params, FactoredGridSearch(...))` runs its own backward induction from
  pylcm's internals (resolved parameters, grids, the regime-transition function); the demo and the coverage report use it.

## Run it

As a pylcm solver (the package is not installed, so put `prototypes/bellman_compiler` on the path):

```python
import sys
sys.path.insert(0, "prototypes/bellman_compiler")
from bellman_compiler.solver import FactoredGridSearch

regime = Regime(..., solver=FactoredGridSearch())  # or FactoredGridSearch(memory_budget=..., verbose=True)
model.solve(params=params)
```

The standalone demo on Mahler-Yum:

```bash
pixi run -e tests-cuda13 python prototypes/bellman_compiler/run_mahler_yum.py
```

Sections can be run on their own: `ir`, `program`, `solve`, `overrides`, `schedules`, `admission`, `rules`, `semiring`, `numerics`. GridSearch solutions are
cached in `prototypes/bellman_compiler/.cache/`.

## Pipeline

```
regime DAG ──lower──▶ IR ──rewrite──▶ IR' ──plan──▶ BellmanPlan ──codegen──▶ one JAX function per regime and period group
 frontend.py      facts.py   rules.py       planner.py               codegen.py, tables.py        solver.py drives it
```

| Proposal feature | Where | What the prototype does |
| --- | --- | --- |
| Two-level IR | `ir.py`, `facts.py` | Factor graph (variables, factors with scopes and facts, semiring reductions) over traced bodies (one jaxpr per function). |
| Facts from bodies | `facts.py` | Abstract interpretation over each jaxpr: dependence, additive terms, monotonicity, predicates/bounds, select (`where(a != l, d, 0)`), table lookups, identity laws. Whitelisted primitives; anything else keeps dependence only (e.g. `reduce_or` in the regime-transition function). |
| Infer everything | `frontend.py` | Scopes, additive pieces, identity laws (`next_wealth = saving` on the same grid), IID vs Markov processes and the stay/switch structure all come from the bodies and the regime, never from names. |
| Fallback for everything else | `opaque.py` | Unrepresentable regimes run pylcm's own period kernel (see below), bit-identical to GridSearch. |
| Continuation reads | `frontend.py`, `tables.py` | An identity law onto the same grid is a substitution. Any other law of motion is read with pylcm's own interpolation: the grid's `get_coordinate` and `_lcm.regime_building.ndimage.map_coordinates` (linear with extrapolation, zero-safe corners, −∞ under any nonzero weight makes the read −∞), called over the interpolated axes only and vmapped over the rest. Two equivalent forms, chosen by the cost model: one joint read of all interpolated axes, as GridSearch reads (same rounding, one step agrees to 2e-16), or the `split_reads` rule, one read per axis, so the expectation sums can run first (cheaper tables, different association). |
| Rules decide legality only | `rules.py` | `scopes` (each factor over the variables its body reads, from the jaxpr; checked to lie within the declared scope, which holds for all 413 factors of the verification models), `declared_scopes` (the baseline without `scopes`: the variables a factor's functions declare through the DAG, fed draws included, known when the model is built; with it off too, the full state-action product plus the draws a factor reads, as GridSearch evaluates), `additive_split` (through the DAG and into bodies: `consumption_utility` splits into two pieces), `early_expectation`, `elimination_order`, `stay_switch_split`, `shared_draws` (target regimes' draws over equal grids share one name, and factors that trace to the same jaxpr, constants and runtime keys are built once: in ACA `nongroup_dimc` and `nongroup_nomc` share their asset and AIME coordinates), `target_mixing` (P_a E[x_a] + P_b E[x_b] = E[P_a x_a + P_b x_b] for targets that share every expectation table but their own; a cost-model choice, since mixing targets whose regime probabilities depend on different states can enlarge the shared chain). Each records applied / refused / disabled with a reason. |
| Cost model, admission, fallback | `planner.py`, `solver.py` | Every legal action order is a candidate plan; each gets schedule templates. Memory is estimated per step: the live tables plus each step's workspace while it runs (a read's linear index and finalized input, a contraction's input copy, a chunked build's padded output and chunk workspace, measured once with XLA), modelled on what codegen allocates and checked against XLA's buffer assignment. The first XLA compile of a plan calibrates its other schedules' estimates (XLA reorders independent steps, which the model does not follow); candidates are dropped by the calibrated estimate, then by XLA's own report, down to the brute-force plan. |
| Inspect and override | `planner.py`, `solver.py` | `BellmanPlan.pretty()`; `FactoredGridSearch(elimination_order=..., store=..., disable_rules=..., opaque=..., schedule=...)`. Illegal overrides raise `IllegalOverride` naming the violated condition. |
| Emit JAX functions, not jaxprs | `codegen.py` | Closures over the plan. Untouched factors run the user's function mapped over exactly their scope with `vmap`; split functions run the piece of their traced body. |
| Constraints as masks | `tables.py` | Every table carries a feasibility mask; GridSearch's value contract (NaN only from a feasible candidate) holds through the rewrites. |
| Max-plus product | `planner.py`, `codegen.py` | Detected and labelled; lowered to XLA's fused broadcast + max, or streamed over the reduced action (`Schedule.stream`). |
| Numerical contract (float64) | `tables.py` | As GridSearch: masks with the feasible-NaN rule, zero weights ignore ±∞, mass normalization `Σw·v / Σw` (NaN at zero mass), regime mixture `Σ P·E / Σ P` (NaN unless within 1e-3 of unit mass, no negative P). Changed as proposed: support tracked apart from the weight's value (an underflowed weight still carries a −∞), no subnormal magnitude handling, so expectations are plain `einsum`s. |
| Schedules, no outer state loop | `planner.py`, `codegen.py` | Loops over any state axis (nested), placed per step: a step is inside a loop only if it reads that axis; everything else runs once. `store=` forces a table out of the loops. `BellmanPlan.program()` prints the emitted computation with its loop nest. |
| Automatic scheduling | `planner.auto_schedules` | Memory-driven, greedy: while the estimate exceeds the budget, add the loop (any state axis, any width) that lowers it most; among the schedules that fit, take the one with the fewest iterations. A time model (`BellmanPlan.time_estimate`) exists but is not used for ranking: fitted to 20 measured Mahler-Yum schedules it misses by 19% median and ranks the fastest wrong, because XLA's per-shape fusion dominates. |
| Generic over semirings | `ir.py`, `tables.py` | Max-plus and log-sum-exp over actions; stay/switch is refused for log-sum-exp because it needs an idempotent sum. |

## Results through `model.solve()`

With every regime that declares `GridSearch` switched to `FactoredGridSearch`, solved by pylcm's own `model.solve()` and compared with a
`GridSearch` solve (RTX 3050, 8 GB, float64; cold times include compilation):

| Model | Result | Time (factored / GridSearch, cold) |
| --- | --- | --- |
| 38 verification models (processes, shocks, taste shocks, pieces, `Phased`, `off_grid`, specialized edges, collective, Epstein–Zin, …) | all match | – |
| Mahler-Yum, 3 regimes | max rel diff 2.4e-15 | 6.5 s / 38.3 s |
| ACA baseline on reduced grids (`xla_memory_aca.SMALL_GRIDS`), 19 regimes, 45 periods, all 37 period groups factored | max rel diff 4.6e-14 | 100 s / 482 s; peak host RAM 9.2 GB / 12.3 GB |

Regimes whose construct the pylcm path does not lower (see Limits) get GridSearch's kernels and match trivially. Fourteen verification
models were not checked this way because their factories return cached models, which the solver switch cannot reach.

## ACA

Comparison scripts kept off the branch solve aca-model's baseline on reduced grids: AIME 8 points, health-cost shocks and the wage
residual 2 points each. GridSearch's compilation of the benchmark grids does not fit 15 GB of host RAM, so the benchmark and production grids
have not been run against GridSearch. On the reduced grids the standalone solve matches GridSearch to 4.6e-14 in all 19 regimes (119 s vs
482 s cold, 5.7 GB vs 12.3 GB host RAM); `XLA_FLAGS=--xla_gpu_autotune_level=0` (as pylcm's benchmark) and one solver per process keep the
reference within RAM.

On the production grids the planner and XLA's memory analysis (compile only, nothing run) put the heaviest regime at 1.2e11 work per period;
with one loop over `aime` and one over `claimed_ss` XLA admits it at 4.65 GiB, so an 8 GB GPU can hold every regime's program. Verifying
production results needs a machine whose RAM holds GridSearch's compilation.

## Results on Mahler-Yum (RTX 3050, float64)

From `run_mahler_yum.py` (full log in `results.txt`). Every comparison covers all 76 value arrays (39 periods × regimes) unless noted.

| Check | Result |
| --- | --- |
| Full model, default plan vs `GridSearch` | same finite/NaN pattern, max rel diff 2.4e-15 |
| Working-regime plan found by the compiler | labor → effort (stay/switch) → saving (max-plus product); 153M work per period vs 490G brute force |
| Backward induction, all 39 periods | 0.61 s (compile ≈ 2 s cold, 0.4 s with a warm compilation cache) vs 38.5 s for `GridSearch` `model.solve` |
| `opaque=("adjustment_cost_penalty",)` | stay/switch refused (no select fact), 203M work, still matches |
| Illegal overrides | expectation moved outside a max; loop over an action: both rejected with the reason |
| Six schedules (wealth loops, `store=`, streamed max-plus, nested loops) | all bit-identical to the unlooped plan; streamed max-plus is fastest (17 ms vs 28 ms per period) |
| 128 MiB budget | 7 candidates dropped by estimate, 1 by XLA's report; a loop over `lagged_effort` is admitted (115 MiB) and matches |
| Small model, each rule disabled in turn, and all disabled (brute force) | all match `GridSearch` (max rel diff ≤ 3.0e-15); work 0.6M (all rules) to 231M (none) |
| Log-sum-exp semiring, factored vs brute force | match (1.6e-15); stay/switch refused as not idempotent |
| Automatic scheduling, working regime (`admission` section) | 512 MiB: no loops, 235 MiB, 35 ms/period · 64 MiB: loop over `lagged_effort`, 56 MiB, 41 ms · 24 MiB: three nested loops, 23 MiB, 86 ms · 16 MiB: refused (the output alone is 13.7 MiB); full solve at 32 MiB matches GridSearch |
| Weights 1e-200 · 1e-200 meeting −∞ | plain einsum gives NaN; the support-tracked expectation gives −∞ |

## Fallback: every GridSearch model

The brute-force plan is always legal, so the compiler never refuses a model. A regime the IR cannot represent (`frontend.unsupported` is a
whitelist; `NotRepresentable` names the construct) is solved by pylcm's own period kernel (`opaque.py`), as one opaque factor over its states:

- the kernel is called through the engine's protocol, `kernel(compiled_cores=..., next_regime_to_V_arr=..., next_regime_to_continuation=...)`,
  so it covers a single GridSearch core (taste shocks, current-period shocks, nonlinear certainty equivalents, Decoupled) and kernels that are
  graphs of programs (collective policy queries, exits, participation checks);
- continuation payloads are rolled from period to period with `consume_kernel_output`, as backward induction does, so participation checks
  see their producer-date payloads;
- a single-program core gets its tile widths (cells, action blocks) from admission against the memory budget with XLA's own report, halving
  one axis at a time;
- a model mixes freely: compiled regimes read fallback values and the other way round. `FactoredGridSearch(force_fallback=(...))` forces it.

Not covered: gated edges (they need pylcm's edge fold) and invariant-block schedules of a single regime (they are executed as a kernel graph,
untested here).

## Other models

`survey_models.py` (output in `survey_results.txt`) solves every example model and three GridSearch-only ones with `FactoredGridSearch()`
and compares with `GridSearch` (two runs each; warm times):

| Model | Compiled / fallback regimes | Max rel diff | Warm (factored / GridSearch) |
| --- | --- | --- | --- |
| `tiny` | all compiled | 2.1e-16 | 0.01 s / 0.02 s |
| `mortality` | all compiled | 0 | 0.02 s / 0.03 s |
| `iskhakov_et_al_2017` | all compiled | 0 | 0.02 s / 0.05 s |
| `precautionary_savings` | all compiled | 2.1e-16 | 0.02 s / 0.03 s |
| `precautionary_savings_health` | all compiled | 4.2e-11 | 2.5 s / 6.6 s |
| `mahler_yum_2024` | all compiled | 3.3e-15 | 0.87 s / 30.2 s |
| `stochastic_volatility` | fallback (current-period shocks) | 0 | 0.01 s / 0.04 s |
| `epstein_zin` (PowerMean, expected utility, CARA, user certainty equivalent) | all compiled | 1.9e-16 | – |
| `collective_household` | fallback (several members, composition actions); terminal singles compiled | 0 | 0.61 s / 2.0 s |
| `taste_shocks_toy` (tests) | fallback (EV1 taste shocks) | 0 | 0.01 s / 0.01 s |

Mixed Mahler-Yum solves also match: working compiled with retirement on the fallback 2.4e-15, the other way round 1.4e-15, everything on the
fallback at a 256 MiB budget bit-identical (the working core is admitted at 375-action blocks and 100k-cell tiles, 189 MiB instead of 1032 MiB).

## The compiled program and its inputs

Per regime and period group the compiler produces one XLA executable. It takes the same inputs as GridSearch's `CoreProgram`, as one
mapping (`codegen.arguments`): the state and action grids, `next_regime_to_V_arr`, pylcm's `flat_params` (all regimes and edges, so process
laws and regime transitions read their runtime parameters), `period` and `age`. Fixed params are constants, as GridSearch binds them. The
user's functions keep their signatures; their parameters are read from the flat parameters current while the program is traced
(`params.runtime`).

`solve` caches the executables (and the fallback's cores) per model, regime, period group, options and parameter shapes. A solve with a new
parameter vector reuses them: on Mahler-Yum the first solve takes 3.9 s (3.1 s lowering, planning and compiling), every later one 0.8 s, of
which 0.66 s is the backward induction; with a new discount factor and effort elasticity it still matches a fresh GridSearch solve (3.7e-15).
Passing parameters as inputs instead of folding them in moves Mahler-Yum's agreement from 2.4e-15 to 3.3e-15 (rounding of a few operations
XLA no longer constant-folds).

`precautionary_savings_health` extrapolates far (`next_health` reaches 2 on a health grid ending at 1, so corner weights reach about ±100). From
GridSearch's own V′, one period agrees to 2.2e-16 with the joint read and to 2e-14 with split reads (reassociation, amplified by the extrapolation
weights). Over the full backward induction these one-ulp differences grow to 2.1e-11 (joint, `disable_rules=("split_reads",)`, 6.2 s) and 4.2e-11
(split, the cost model's choice, 2.6 s).

## Simulation: decisions from the solve's plan

`model.simulate()` decides with the plan that produced V, so a simulated action is the one that attained the solve's maximum, not
GridSearch's recomputation of it (which rounds differently and can turn near-ties). Each regime's kernels carry a replay route
(`FactoredReplayRoute`); pylcm calls its reader at the agents' states with `ReplayInputs`: the stored next-period values, the
engine's parameters, under taste shocks the noise of every discrete combination, and under current-period shocks each agent's
realised shocks, both drawn from pylcm's own keys as grid recomputation draws them.

- **Decision mode** (`codegen.emit(plan, decide=True)`, `codegen.decision_program`): every max and stay/switch step keeps its argmax
  (first index, as `jnp.max`), and the actions are read back from the outermost max inwards. Under taste shocks the logsum steps keep
  the discrete axes: the conditional values plus the noise give the drawn discrete choice, the back-pointers the continuous actions.
  Under current shocks the shock axis is one row whose physical values are the agent's realisation (`params.realised`, read by the
  front end's `realise`), and the outer expectation over the shocks is dropped: the shock is known when the agent decides.
- **At an agent's state**: the plan runs on one-point state grids, vmapped over agents in blocks sized by XLA's memory analysis.
  Reads that index V' by a current state look it up (discrete states, process nodes) or interpolate (a continuous identity law).
  Process states leave their nodes in simulation; pylcm's linear extension of the continuation beyond the outer nodes
  (`EdgeRows`: `w + d (w - neighbour)`, `d = 0` on the nodes) applies to the weights.
- **Exactness**: on the grid the decision run reproduces the solve's V bit for bit (jitted; un-jitted it differs in the last bit),
  and on Mahler-Yum its actions equal the solve's argmax at all 3.5 M grid states. Simulated through `model.simulate()` with the
  default `ExecutionConfig` (memory admission profiles the reader), tiny, mortality, Epstein-Zin, Mahler-Yum and the taste-shock toy
  take the same actions as GridSearch's replay in every agent-period (34,555); so do six current-shock models (lognormal, uniform,
  qmc, two groups, user nodes, discrete; 1,200 agent-periods each).
- **Persistence**: each period retains a 0-d marker artifact (`MODEL_VERIFIABLE`); a solution saved in one process and loaded in a
  fresh one simulates with the same actions (Epstein-Zin, the taste-shock toy, Mahler-Yum with fixed parameters).

## Coverage of pylcm's building blocks

`bellman_compiler/coverage.py` classifies every name pylcm exports (and the `lcm.shocks` declarations); `coverage_report.py` solves the
verification models (the survey, `verification_models.py` and test models) with both solvers, detects which blocks each regime uses, and
writes `coverage.md`. Of 94 modelling blocks, 68 (72%) are lowered natively, all verified on a model that matches GridSearch; 24 (26%) run
on the fallback; 2 (`Gate`, `MemberRoute`) are unsupported. The report also lists exports the registry does not classify and
registry entries pylcm no longer exports.

The prototype runs on pylcm's main. `frontend.unsupported` names every `lcm.Regime` field: a field the IR does not read must hold its
default, so a field pylcm adds or renames sends the regime to the fallback instead of being ignored. Values carry pylcm's trailing
axis of the regime's members; the compiled programs read a target's states and the adapter strips and restores that axis (regimes
with several members run on the fallback).

The front end reads pylcm's finalized regime (`solution.functions`, `solution.transitions[target]` and the `weight_<target>__<law>`
functions), so case pieces, `Phased` variants and per-target laws arrive resolved. On top of that the IR has:

- **age/period specialization**: period groups split by the specialized objects' signatures; period grids are program inputs;
- **per-action semirings**: EV1 taste shocks are pylcm's smoothed max over the discrete actions after the max over the continuous ones;
- **fed draws**: a draw whose node value is passed to the functions that read it. Current-period shocks (`ShockGroup`, every law and
  node rule, state-conditioned laws) are a fed draw summed outside every action, with nodes and weights from pylcm's `realise_nodes`;
  post-decision shocks (`AdditiveShockTransition`) and laws reading a realized next state are fed draws inside the expectation;
- **nonlinear aggregation** (Epstein–Zin): a `koopmans` step `W = aggregator(utility, CE, args)` after the sum of the terms and the
  continuation, before the masked max (`CESAggregator`, or `LinearAggregator` under a nonlinear certainty equivalent; its arguments are
  parameters or regime functions). A nonlinear certainty equivalent (`PowerMean`, `QuasiArithmeticMean`, any `CertaintyEquivalent`) is one
  `lottery` step: every target's read and node weights over its draws, flattened to one node axis per target with weight
  `P_r · Π node weights`, laid end to end and reduced by the certainty equivalent's own `aggregate`, as GridSearch's joint lottery
  (zero-weight nodes take the likeliest node's value; NaN unless the `P_r` are a distribution). Since the transform comes before any
  sum, `split_reads`, `early_expectation` and `target_mixing` are refused there (`rules.split_reads_legal`, decisions in the plan); a
  linear certainty equivalent under `CESAggregator` keeps every expectation rule, only β leaves the expectation for the aggregator.

Still on the fallback: joint transitions and joint-normal processes (structured nodes), custom or `Phased` Koopmans aggregators,
`Decoupled`, regimes with several members, composition actions (exits, entries), EGM-family regimes, `CompositeState`, `ConditionalAction` and `off_grid="raise"`.

## Limits

- Regimes with the fallback blocks listed above run pylcm's own kernel: correct, without the factored speed-up.
- In the pylcm path, also on GridSearch's kernels for now: regimes with shocks (pylcm does not expose their timing to solvers), regimes
  with age/period-specialized functions or grids (pylcm hands them over resolved, which the front end does not read yet), and regimes
  reading a target whose state grid comes from the parameters (not known when the model is built).
- Tight memory budgets: on Mahler-Yum at 24–32 MiB the estimate's ratio to XLA drifts (fixed costs dominate) and admission lands on a slow
  schedule or none; ordinary budgets are unaffected.
- No runtime checks (GridSearch's `runtime_checks=True` validates transition probabilities); malformed regime mass shows up as NaN, as in
  GridSearch.
- The standalone path reads pylcm internals (`model._regimes`, `internal.solution`, `_lcm.*`); the pylcm-solver path reads only the build
  context, apart from reusing pylcm's numerical helpers.
- Of the aggregators, `LinearAggregator` and `CESAggregator` are lowered; custom aggregators, `Decoupled` and a nonlinear certainty
  equivalent together with current or taste shocks use the fallback.
- The brute-force plan is the same computation as `GridSearch`, not the same kernel, so it agrees to rounding rather than bit for bit.
- Simulation: a solution loaded from disk simulates through our route only with `ExecutionConfig(device_memory_bytes=None)`: pylcm's
  memory admission does not account for an external route's artifacts in a loaded solution. Taste shocks with several discrete
  actions are not verified on a model.
- Results, coverage and timings in this README and in `results.txt` / `coverage.md` were produced on one machine (RTX 3050 8 GB, 15 GB RAM).
