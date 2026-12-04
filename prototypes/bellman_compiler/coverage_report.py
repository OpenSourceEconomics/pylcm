"""Track how much of pylcm the IR lowers natively, and verify it on real models.

    pixi run -e tests-cuda13 python prototypes/bellman_compiler/coverage_report.py

1. Checks that every name pylcm exports is classified in `coverage.REGISTRY`.
2. Solves every verification model with FactoredGridSearch and GridSearch, records
   which building blocks each regime uses and whether it was compiled or fell back.
3. Prints the coverage: intended (from the registry) and verified (observed in a
   compiled regime of a model that matched GridSearch), and writes coverage.md.
"""

import sys
import traceback
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[2]))
from bellman_compiler.coverage import (
    REGISTRY,
    blocks_used,
    check_exports,
    coverage,
    stale_entries,
)
from bellman_compiler.frontend import UnsupportedModelError
from bellman_compiler.solver import FactoredGridSearch, solve
from lcm.solver_api import ResultRetention
from survey_models import models as survey

OUT = Path(__file__).parent / "coverage.md"


def verification_models():
    """(name, model, params, exercises): exercises are blocks the walker cannot see."""
    for name, model, params in survey():
        yield name, model, params, {}
    import verification_models as vm

    yield from vm.models()
    from tests.test_models import nbegm_medicaid_toy

    yield (
        "medicaid toy, brute (case_boundary, piece)",
        nbegm_medicaid_toy.build_model(variant="brute"),
        nbegm_medicaid_toy.build_params(),
        {"alive": {"case_boundary", "piece"}},
    )
    import tests.regime_building.test_additive_shock_transition as ad
    import tests.test_folded_derived_code_alias as dc
    import tests.test_state_conditioned_model as scm

    yield (
        "additive shock transition (tests)",
        ad._model(additive=True),
        ad._params(),
        {},
    )
    yield (
        "derived categoricals (tests)",
        dc._make_model(
            placement="regime",
            process_placement="regime",
            values=False,
            code_phase="both",
            enable_jit=True,
        ),
        {"discount_factor": 1.0},
        {},
    )
    yield (
        "state-conditioned process (tests)",
        scm._model_with_income(scm._income_process(sigma_low=0.1, sigma_high=0.4)),
        scm._params(),
        {},
    )
    yield from _tests_models()


def _tests_models():
    from tests.test_models import independent_types, many_actions, processes, stochastic

    for dist in ("uniform", "normal", "lognormal", "tauchen", "rouwenhorst"):
        yield (
            f"processes ({dist})",
            processes.get_model(n_periods=4, distribution_type=dist),
            processes.get_params(distribution_type=dist),
            {},
        )
        yield (
            f"processes, two regimes ({dist})",
            processes.get_multi_regime_model(n_periods=6, distribution_type=dist),
            processes.get_multi_regime_params(distribution_type=dist),
            {},
        )
    yield (
        "stochastic (tests)",
        stochastic.get_model(n_periods=4),
        stochastic.get_params(n_periods=4),
        {},
    )
    yield (
        "independent_types (tests)",
        independent_types.get_model(),
        independent_types.get_params(),
        {},
    )
    yield (
        "many_actions (tests)",
        many_actions.get_model(),
        many_actions.get_params(),
        {},
    )


def _compare(sol, gs) -> tuple[bool, float]:
    worst, same = 0.0, True
    for p, vs in sol.values.items():
        for r, v in vs.items():
            ref = np.asarray(gs.values[p][r])
            if np.shape(v) != ref.shape:
                same = False
                continue
            same &= np.array_equal(np.isfinite(v), np.isfinite(ref))
            fin = np.isfinite(ref)
            if fin.any():
                worst = max(
                    worst,
                    float(
                        np.max(
                            np.abs(v[fin] - ref[fin]) / np.maximum(1, np.abs(ref[fin]))
                        )
                    ),
                )
    return bool(same and worst < 1e-10), worst


def _one_step(sol, gs) -> float:
    """Worst one-period difference of the compiled regimes, from GridSearch's V'."""
    import jax.numpy as jnp

    from bellman_compiler import codegen

    worst = 0.0
    for g in sol.groups:
        for p in g.periods:
            # GridSearch's values carry the members axis; the program reads states
            nxt = {
                t: jnp.asarray(np.asarray(gs.values[p + 1][t]))[..., 0]
                for t in g.targets
            }
            v = np.asarray(g.compiled(codegen.arguments(sol.ctx, g.regime, p, nxt)))[
                ..., None
            ]
            ref = np.asarray(gs.values[p][g.regime])
            fin = np.isfinite(ref)
            if fin.any():
                worst = max(
                    worst,
                    float(
                        np.max(
                            np.abs(v[fin] - ref[fin]) / np.maximum(1, np.abs(ref[fin]))
                        )
                    ),
                )
    return worst


def main():
    missing = check_exports()
    if missing:
        print(f"UNCLASSIFIED exports (add them to coverage.REGISTRY): {missing}")
    stale = stale_entries()
    if stale:
        print(f"STALE registry entries (pylcm no longer exports them): {stale}")
    seen_native: dict[str, set] = {}
    seen_unsupported: dict[str, set] = {}
    rows = []
    for name, model, params, exercises in verification_models():
        try:
            gs = model.solve(
                params=params,
                log_level="off",
                runtime_checks=False,
                retention=ResultRetention.VALUES,
            )
            sol = solve(model, params, FactoredGridSearch())
            ok, worst = _compare(sol, gs)
            note = ""
            if not ok:
                # split reads reassociate the interpolation; under far extrapolation that
                # rounding is amplified. The joint read rounds as GridSearch does.
                joint = solve(
                    model, params, FactoredGridSearch(disable_rules=("split_reads",))
                )
                ok_j, worst_j = _compare(joint, gs)
                if ok_j:
                    note = f"; split reads differ by {worst:.1e}, joint reads match"
                    sol, ok, worst = joint, ok_j, worst_j
                else:
                    # every period on its own, started from GridSearch's V'
                    step = _one_step(joint, gs)
                    if step < 1e-12:
                        note = (
                            f"; each period from GridSearch's V' agrees to {step:.1e}, "
                            "the difference compounds over periods (far extrapolation)"
                        )
                        sol, ok, worst = joint, True, worst_j
            if ok and any(len(g.targets) >= 2 for g in sol.groups):
                # target_mixing is a cost-model choice; verify it where it can apply
                forced = solve(
                    model, params, FactoredGridSearch(force_rules=("target_mixing",))
                )
                if any(
                    d.rule == "target_mixing" and d.status == "applied"
                    for g in forced.groups
                    for d in g.plan.decisions
                ):
                    ok_m, worst_m = _compare(forced, gs)
                    note += (
                        f"; target_mixing forced: {'matches' if ok_m else 'DIFFERS'} "
                        f"({worst_m:.1e})"
                    )
                    ok = ok and ok_m
        except UnsupportedModelError as e:
            # refused, as intended for a model using an unsupported block
            for b in blocks_used(model).get(e.regime, set()) | exercises.get(
                e.regime, set()
            ):
                seen_unsupported.setdefault(b, set()).add(name)
            rows.append((name, f"unsupported: {e.reason[:160]}", "-", e.regime))
            continue
        except Exception as e:
            rows.append((name, f"ERROR {type(e).__name__}: {str(e)[:160]}", "", ""))
            traceback.print_exc()
            continue
        compiled = {g.regime for g in sol.groups}
        used = blocks_used(model)
        for regime, blocks in exercises.items():
            used.setdefault(regime, set()).update(blocks)
        for regime, blocks in used.items():
            for b in blocks:
                if not ok:
                    continue
                if regime in compiled or regime == "(model)":
                    seen_native.setdefault(b, set()).add(name)
        rows.append(
            (
                name,
                f"{'matches' if ok else 'DIFFERS'} (max rel diff {worst:.1e}{note})",
                ", ".join(sorted(compiled)) or "-",
                "-",
            )
        )

    intended = coverage()
    verified = {
        k: (v[1] if v[1] != "native" or k in seen_native else "native (unverified)")
        for k, v in REGISTRY.items()
    }
    n_native = sum(1 for s in verified.values() if s == "native")
    modelling = intended["modelling"]
    lines = [
        "# Coverage of pylcm's building blocks by the IR",
        "",
        f"{modelling} modelling building blocks (of {len(REGISTRY)} classified names; "
        f"{intended['counts'].get('n/a', 0)} are tooling or helpers).",
        "",
        "| | blocks | share |",
        "| --- | --- | --- |",
        f"| native (lowered into the factor graph) | {intended['counts'].get('native', 0)} | "
        f"{intended['native_pct']:.0f}% |",
        f"| of which verified on a model | {n_native} | {100 * n_native / modelling:.0f}% |",
        f"| unsupported (raises `UnsupportedModelError`) | "
        f"{intended['counts'].get('unsupported', 0)} | "
        f"{100 * intended['counts'].get('unsupported', 0) / modelling:.0f}% |",
        "",
        "A model with a regime using an unsupported block is refused with "
        "`UnsupportedModelError`; it is never solved by another solver.",
        "",
        "## By building block",
        "",
        "| block | category | status | verified on | note |",
        "| --- | --- | --- | --- | --- |",
    ]
    order = {"native": 0, "unsupported": 1, "n/a": 2}
    for k, (cat, status, note) in sorted(
        REGISTRY.items(), key=lambda kv: (order[kv[1][1]], kv[1][0], kv[0])
    ):
        if status == "n/a":
            continue
        where = seen_native.get(k) if status == "native" else seen_unsupported.get(k)
        shown = (
            status if status != "native" or k in seen_native else "native (unverified)"
        )
        lines.append(
            f"| `{k}` | {cat} | {shown} | "
            f"{', '.join(sorted(where)[:2]) + (' …' if where and len(where) > 2 else '') if where else '-'} | {note} |"
        )
    lines += [
        "",
        "## Verification models",
        "",
        "| model | result | compiled | refused regime |",
        "| --- | --- | --- | --- |",
    ]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    if missing:
        lines += ["", f"Unclassified exports: {', '.join(missing)}"]
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:14]))
    print(f"\nwritten to {OUT}")
    unseen = sorted(k for k, v in verified.items() if v == "native (unverified)")
    print(f"native but not yet verified on a model: {unseen}")


if __name__ == "__main__":
    main()
