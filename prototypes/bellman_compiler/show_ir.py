"""Print the IR of example models: lowered, after the factor-graph rules, and the program.

pixi run -e tests-cuda13 python prototypes/bellman_compiler/show_ir.py [model ...]
"""

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[2]))
from bellman_compiler import rules as R
from bellman_compiler.frontend import NotRepresentable, lower, model_context
from bellman_compiler.solver import FactoredGridSearch, compile_group
from survey_models import models


def main(names):
    for name, model, params in models():
        if names and not any(n in name for n in names):
            continue
        print(f"\n{'#' * 100}\n# {name}\n{'#' * 100}")
        ctx = model_context(model, params)
        for regime in ctx.regimes:
            periods, targets = ctx.period_groups(regime)[0]
            try:
                ir = lower(ctx, regime, periods, targets)
            except NotRepresentable as e:
                print(
                    f"\n{regime}: not lowered -> fallback to GridSearch's kernel ({e})"
                )
                continue
            if not ir.actions:
                print(
                    f"\n{regime}: terminal, V = {', '.join(f.source for f in ir.factors)}"
                )
                continue
            print("\n--- lowered IR (full scopes, utility one term)\n")
            print(ir.pretty())
            R.apply_scopes(ir, True)
            R.apply_additive_split(ir, True)
            print("\n--- IR' after scopes and additive split (factors only)\n")
            print(
                "\n".join(
                    ir.pretty()
                    .split("\n  factors\n")[1]
                    .split("\n  equation")[0]
                    .splitlines()
                )
            )
            g = compile_group(ctx, regime, periods, targets, FactoredGridSearch())
            print("\n--- the emitted program\n")
            print(g.plan.program())
            print(
                f"\n  work per period {g.plan.work:.3g} (brute force {g.plan.brute_work():.3g})"
            )


if __name__ == "__main__":
    main(sys.argv[1:])
