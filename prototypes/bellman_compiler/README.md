# Bellman compiler prototype

A small, self-contained prototype of the factored solver proposed in EP-01 (`pylcm_ideas/ep-01-bellman-compiler.md`). It compiles a pylcm regime into a
plan of small dense steps instead of the brute-force search over states × actions × draws, and checks every result against `GridSearch`.

It is a prototype: it lives outside `src/`, runs its own backward induction, and reads a few pylcm internals (resolved parameters, grids, the
regime-transition function). Nothing in pylcm is changed.

## Run it

```bash
pixi run -e tests-cuda13 python prototypes/bellman_compiler/run_mahler_yum.py
```

Sections can be run on their own: `ir`, `solve`, `overrides`, `schedules`, `admission`, `rules`, `semiring`, `numerics`. GridSearch solutions are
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
| Rules decide legality only | `rules.py` | `scopes`, `additive_split` (through the DAG and into bodies: `consumption_utility` splits into two pieces), `early_expectation`, `elimination_order`, `stay_switch_split`. Each records applied / refused / disabled with a reason. |
| Cost model, admission, fallback | `planner.py`, `solver.py` | Every legal action order is a candidate plan; each gets schedule templates. Candidates are dropped by estimated memory, then by XLA's own memory report after compiling, down to the brute-force plan. |
| Inspect and override | `planner.py`, `solver.py` | `BellmanPlan.pretty()`; `FactoredGridSearch(elimination_order=..., store=..., disable_rules=..., opaque=..., schedule=...)`. Illegal overrides raise `IllegalOverride` naming the violated condition. |
| Emit JAX functions, not jaxprs | `codegen.py` | Closures over the plan. Untouched factors run the user's function mapped over exactly their scope with `vmap`; split functions run the piece of their traced body. |
| Constraints as masks | `tables.py` | Every table carries a feasibility mask; GridSearch's value contract (NaN only from a feasible candidate) holds through the rewrites. |
| Max-plus product | `planner.py`, `codegen.py` | Detected and labelled; lowered to XLA's fused broadcast + max, or streamed over the reduced action (`Schedule.stream`). |
| Numerical contract (float64) | `tables.py` | Support tracked separately from the weight's value; expectations are plain `einsum`s; an underflowed weight still carries a −∞. |
| Schedules, no outer state loop | `planner.py`, `codegen.py` | Loops over any state axis (nested), placed per step: a step is inside a loop only if it reads that axis; everything else runs once. `store=` forces a table out of the loops. |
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
| Weights 1e-200 · 1e-200 meeting −∞ | plain einsum gives NaN; the support-tracked expectation gives −∞ |

## Limits

- Continuation reads must land on the target's grid (identity laws). Interpolated reads raise `NotRepresentable`.
- Only the default aggregator `W = utility + discount_factor · E[V']`.
- No taste shocks, collective or gated readers, participation checks; no simulation.
- The cost model counts work as the size of the union scope of a step and memory as the sum of stored tables; XLA's memory report is the
  real check.
- No custom max-plus kernel; the XLA formulations only.
- The brute-force plan is the same computation as `GridSearch`, not the same kernel, so it agrees to rounding rather than bit for bit.
