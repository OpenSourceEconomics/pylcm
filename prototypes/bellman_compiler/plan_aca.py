"""Lower and plan the ACA model without running it (no compilation, no solve).

    JAX_PLATFORMS=cpu pixi run -e benchmarks-cuda12 python prototypes/bellman_compiler/plan_aca.py [--production] [regime ...]

Prints every regime's IR, the cheapest plan and its estimated work and peak memory. With
regime names it also ranks that regime's steps by work. --production uses aca-model's
production grids (GRID_CONFIG, 3 pref types) instead of the benchmark grids.
"""

import sys
import traceback
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "prototypes/bellman_compiler"))
sys.path.insert(0, str(root))
from aca_model.agent.preferences import BenchmarkPrefType
from aca_model.benchmark import create_benchmark_model, get_benchmark_params

from bellman_compiler import rules as R
from bellman_compiler.frontend import NotRepresentable, lower, model_context
from bellman_compiler.planner import candidate_plans
from bellman_compiler.solver import FactoredGridSearch
from lcm import DiscreteGrid

production = "--production" in sys.argv
if production:
    from aca_model.agent.preferences import PrefType
    from aca_model.config import GRID_CONFIG

    model = create_benchmark_model(
        pref_type_grid=DiscreteGrid(category_class=PrefType),
        grid_config=GRID_CONFIG,
        lottery_contraction=True,
    )
else:
    model = create_benchmark_model(
        pref_type_grid=DiscreteGrid(category_class=BenchmarkPrefType),
        lottery_contraction=True,
    )
params = get_benchmark_params(model=model)[2]
ctx = model_context(model, params)
enabled = FactoredGridSearch().enabled
only = [a for a in sys.argv[1:] if not a.startswith("--")]
for regime in ctx.regimes:
    if only and regime not in only:
        continue
    groups = ctx.period_groups(regime)
    print(
        f"\n{'#' * 90}\n# {regime}: period groups {[(min(p), max(p)) for p, _ in groups]}"
    )
    periods, targets = groups[0]
    # plan only: no XLA compilation, no admission, nothing runs
    plans, ir2 = [], None
    for split in (True, False):
        try:
            ir2 = lower(ctx, regime, periods, targets, split_reads=split)
            if split:
                print(ir2.pretty())
            if not ir2.actions:
                print("terminal")
                break
            dec = (
                R.apply_shared_draws(ir2, "shared_draws" in enabled, ctx.flat)
                + R.apply_scopes(ir2, True)
                + R.apply_additive_split(ir2, True)
            )
            plans += candidate_plans(ir2, enabled, dec)
        except NotRepresentable as e:
            print(f"not lowered -> UnsupportedModelError ({e})")
            break
        except Exception as e:
            print(f"ERROR (split={split}) {type(e).__name__}: {e}")
            traceback.print_exc()
            break
    if not plans:
        continue
    print(
        "\n--- IR' after scopes and additive split\n"
        + ir2.pretty().split("\n  factors\n")[1]
    )
    plans.sort(key=lambda p: (p.work, p.peak_bytes()))
    best = plans[0]
    print("\n--- program (cheapest plan)\n" + best.program())
    print(
        f"\n  work per period {best.work:.3g} (brute force {best.brute_work():.3g}), "
        f"peak {best.peak_bytes() / 2**20:.1f} MiB"
    )

    if only:
        tot = sum(s.work for s in best.steps)
        print("\n--- steps by work (including builds)")
        for s in sorted(best.steps, key=lambda s: -s.work)[:25]:
            print(
                f"  {s.id:5s} {s.kind:9s} {s.label if hasattr(s, 'label') else '':10.10s} {s.work / tot:6.1%}  work {s.work:.3g}  "
                f"{best.ir.size(s.axes):.3g} entries {best.bytes(s) / 2**20:7.1f} MiB  {len(s.axes)} axes"
            )
        print(f"  steps total work {tot:.3g}")
