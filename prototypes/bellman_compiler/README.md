# Bellman compiler prototype

A small, self-contained prototype of the factored solver proposed in EP-01 (`pylcm_ideas/ep-01-bellman-compiler.md`). It compiles a pylcm regime into a
plan of small dense steps instead of the brute-force search over states × actions × draws, and checks every result against `GridSearch`.

It is a prototype: it lives outside `src/`, runs its own backward induction, and reads a few pylcm internals (resolved parameters, grids, the
regime-transition function). Nothing in pylcm is changed.

## Run it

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
| Continuation reads | `frontend.py`, `tables.py` | An identity law onto the same grid is a substitution. Any other law of motion is read with pylcm's own interpolation: the grid's `get_coordinate` and `_lcm.regime_building.ndimage.map_coordinates` (linear with extrapolation, zero-safe corners, −∞ under any nonzero weight makes the read −∞), called over the interpolated axes only and vmapped over the rest. Two equivalent forms, chosen by the cost model: one joint read of all interpolated axes, as GridSearch reads (same rounding, one step agrees to 2e-16), or the `split_reads` rule, one read per axis, so the expectation sums can run first (cheaper tables, different association). |
| Rules decide legality only | `rules.py` | `scopes`, `additive_split` (through the DAG and into bodies: `consumption_utility` splits into two pieces), `early_expectation`, `elimination_order`, `stay_switch_split`. Each records applied / refused / disabled with a reason. |
| Cost model, admission, fallback | `planner.py`, `solver.py` | Every legal action order is a candidate plan; each gets schedule templates. Candidates are dropped by estimated memory, then by XLA's own memory report after compiling, down to the brute-force plan. |
| Inspect and override | `planner.py`, `solver.py` | `BellmanPlan.pretty()`; `FactoredGridSearch(elimination_order=..., store=..., disable_rules=..., opaque=..., schedule=...)`. Illegal overrides raise `IllegalOverride` naming the violated condition. |
| Emit JAX functions, not jaxprs | `codegen.py` | Closures over the plan. Untouched factors run the user's function mapped over exactly their scope with `vmap`; split functions run the piece of their traced body. |
| Constraints as masks | `tables.py` | Every table carries a feasibility mask; GridSearch's value contract (NaN only from a feasible candidate) holds through the rewrites. |
| Max-plus product | `planner.py`, `codegen.py` | Detected and labelled; lowered to XLA's fused broadcast + max, or streamed over the reduced action (`Schedule.stream`). |
| Numerical contract (float64) | `tables.py` | As GridSearch: masks with the feasible-NaN rule, zero weights ignore ±∞, mass normalization `Σw·v / Σw` (NaN at zero mass), regime mixture `Σ P·E / Σ P` (NaN unless within 1e-3 of unit mass, no negative P). Changed as proposed: support tracked apart from the weight's value (an underflowed weight still carries a −∞), no subnormal magnitude handling, so expectations are plain `einsum`s. |
| Schedules, no outer state loop | `planner.py`, `codegen.py` | Loops over any state axis (nested), placed per step: a step is inside a loop only if it reads that axis; everything else runs once. `store=` forces a table out of the loops. `BellmanPlan.program()` prints the emitted computation with its loop nest. |
| Automatic scheduling | `planner.auto_schedules` | Memory-driven: while the liveness-based estimate exceeds the budget, add the loop (any state axis, any width) that lowers it most, widest blocks first; then tighten further whenever XLA's report still exceeds the budget. |
| Generic over semirings | `ir.py`, `tables.py` | Max-plus and log-sum-exp over actions; stay/switch is refused for log-sum-exp because it needs an idempotent sum. |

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

## Other models

`survey_models.py` (output in `survey_results.txt`) compiles every example model in `lcm_examples` and compares with `GridSearch` (two runs each; warm times):

| Model | Result | Warm time (factored / GridSearch) |
| --- | --- | --- |
| `tiny` | matches, max rel diff 2.9e-16 | 0.10 s / 0.02 s |
| `mortality` | matches exactly | 0.15 s / 0.03 s |
| `iskhakov_et_al_2017` | matches exactly | 0.18 s / 0.05 s |
| `precautionary_savings` (Rouwenhorst, runtime process params) | matches, 2.1e-16 | 0.08 s / 0.03 s |
| `precautionary_savings_health` (2-D interpolated reads) | matches, 4.2e-11 | 2.6 s / 6.1 s |
| `mahler_yum_2024` | matches, 2.4e-15 | 1.30 s / 30.3 s |
| `stochastic_volatility` | refused: current-period shocks (`ShockGroup`) | – |

The factored "warm" time re-lowers, re-plans and re-traces every regime on each `solve` (only XLA's compilation cache is reused), which dominates
on the small models; those also have little structure to exploit (their work is close to brute force).

`precautionary_savings_health` extrapolates far (`next_health` reaches 2 on a health grid ending at 1, so corner weights reach about ±100). From
GridSearch's own V′, one period agrees to 2.2e-16 with the joint read and to 2e-14 with split reads (reassociation, amplified by the extrapolation
weights). Over the full backward induction these one-ulp differences grow to 2.1e-11 (joint, `disable_rules=("split_reads",)`, 6.2 s) and 4.2e-11
(split, the cost model's choice, 2.6 s).

## Limits

- Current-period shocks (`ShockGroup`), taste shocks, nonlinear certainty equivalents, collective and gated readers are refused.
- No runtime checks (GridSearch's `runtime_checks=True` validates transition probabilities); malformed regime mass shows up as NaN, as in GridSearch.
- The memory estimate is 2–3× below XLA's number for looped schedules (transients, the loop's stacked output); admission catches it.
- Continuation reads must land on the target's grid (identity laws). Interpolated reads raise `NotRepresentable`.
- Only the default aggregator `W = utility + discount_factor · E[V']`.
- No taste shocks, collective or gated readers, participation checks; no simulation.
- The cost model counts work as the size of the union scope of a step and memory as the sum of stored tables; XLA's memory report is the
  real check.
- No custom max-plus kernel; the XLA formulations only.
- The brute-force plan is the same computation as `GridSearch`, not the same kernel, so it agrees to rounding rather than bit for bit.
