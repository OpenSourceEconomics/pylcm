"""Run the compiler on every example model and compare with GridSearch.

    pixi run -e tests-cuda13 python prototypes/bellman_compiler/survey_models.py

A model either matches GridSearch, or the front end refuses it with the construct it
cannot represent (the prototype never falls back to GridSearch silently).
"""

import sys
import time
import traceback
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(
    0, str(Path(__file__).parents[2])
)  # the pylcm root, for tests.test_models
from bellman_compiler.frontend import NotRepresentable
from bellman_compiler.solver import FactoredGridSearch, solve
from lcm.solver_api import ResultRetention


def models():
    import lcm_examples.mahler_yum_2024 as my
    from lcm_examples import (
        iskhakov_et_al_2017,
        mortality,
        precautionary_savings,
        precautionary_savings_health,
        stochastic_volatility,
        tiny,
    )

    yield "tiny", tiny.get_model(), tiny.get_params()
    yield (
        "mortality",
        mortality.get_model(n_periods=4),
        mortality.get_params(n_periods=4),
    )
    yield (
        "iskhakov_et_al_2017",
        iskhakov_et_al_2017.get_model(n_periods=6),
        iskhakov_et_al_2017.get_params(n_periods=6),
    )
    yield (
        "precautionary_savings",
        precautionary_savings.get_model(n_periods=4, shock_type="rouwenhorst"),
        precautionary_savings.get_params(shock_type="rouwenhorst", sigma=0.1, rho=0.9),
    )
    yield (
        "precautionary_savings_health",
        precautionary_savings_health.get_model(),
        precautionary_savings_health.get_params(),
    )
    yield (
        "stochastic_volatility",
        stochastic_volatility.get_model(),
        stochastic_volatility.get_params(),
    )
    params, _ = my.create_inputs(
        seed=0, n_simulation_subjects=4, params=my.START_PARAMS
    )
    yield "mahler_yum_2024", my.create_model(), params
    from lcm import PowerMean
    from lcm_examples import collective_household, epstein_zin
    from tests.test_models import taste_shocks_toy

    yield (
        "epstein_zin (PowerMean)",
        epstein_zin.get_model(certainty_equivalent=PowerMean()),
        epstein_zin.get_params(risk_aversion=2.0),
    )
    yield (
        "epstein_zin (expected utility)",
        epstein_zin.get_model(certainty_equivalent=None),
        epstein_zin.get_params(risk_aversion=None),
    )
    yield (
        "collective_household",
        collective_household.get_model(),
        collective_household.get_params(),
    )
    yield (
        "taste_shocks_toy (tests)",
        taste_shocks_toy.get_model(),
        taste_shocks_toy.get_params(scale=0.5),
    )


def main():
    rows = []
    for name, model, params in models():
        try:
            fac = []
            for _ in range(2):  # first run compiles, second is warm
                t0 = time.perf_counter()
                sol = solve(model, params, FactoredGridSearch())
                fac.append(time.perf_counter() - t0)
        except NotRepresentable as e:
            rows.append((name, "refused", str(e)))
            continue
        except Exception as e:
            rows.append((name, "error", f"{type(e).__name__}: {e}"[:300]))
            traceback.print_exc()
            continue
        grid = []
        for _ in range(2):
            t0 = time.perf_counter()
            gs = model.solve(
                params=params,
                log_level="off",
                runtime_checks=False,
                retention=ResultRetention.VALUES,
            )
            grid.append(time.perf_counter() - t0)
        worst = 0.0
        same = True
        for p, vs in sol.values.items():
            for r, v in vs.items():
                ref = np.asarray(gs.values[p][r])
                same &= np.array_equal(np.isfinite(v), np.isfinite(ref))
                same &= np.array_equal(np.isnan(v), np.isnan(ref))
                fin = np.isfinite(ref)
                if fin.any():
                    worst = max(
                        worst,
                        float(
                            np.max(
                                np.abs(v[fin] - ref[fin])
                                / np.maximum(1, np.abs(ref[fin]))
                            )
                        ),
                    )
        status = "matches" if same and worst < 1e-10 else "DIFFERS"
        fb = sorted({f.regime for f in sol.fallbacks})
        planned = sorted({g.regime for g in sol.groups if g.plan.ir.actions})
        rows.append(
            (
                name,
                status,
                f"max rel diff {worst:.1e}, finite/NaN pattern "
                f"{'equal' if same else 'differs'}; warm {fac[1]:.2f} s vs "
                f"GridSearch {grid[1]:.2f} s; compiled {planned or '-'}, "
                f"fallback {fb or '-'}",
            )
        )
        for r in fb:
            f = next(f for f in sol.fallbacks if f.regime == r)
            rows.append(("", "", f.describe()))
    print()
    for name, status, detail in rows:
        print(f"{name:30s} {status:8s} {detail}")


if __name__ == "__main__":
    main()
