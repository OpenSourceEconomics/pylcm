"""Coverage of pylcm's building blocks by the IR.

Every public modelling building block of pylcm is listed in `REGISTRY` with the status
the compiler intends for it:

- native:      lowered into the factor graph (the compiled, factored solve);
- fallback:    the regime runs pylcm's own period kernel (correct, no factored speed-up);
- unsupported: neither (the solve raises);
- n/a:         not a modelling construct (tooling, persistence, helpers).

Coverage is native / (native + fallback + unsupported). `blocks_used` finds the blocks
a model actually uses, per regime, so a verification run can confirm each status: a
block is verified native once it appeared in a compiled regime of a model that matched
GridSearch. `check_exports` fails if pylcm exports a name the registry does not classify.
"""

import dataclasses
import types
from collections import defaultdict

N, F, U, X = "native", "fallback", "unsupported", "n/a"

# name -> (category, intended status, note)
REGISTRY: dict[str, tuple[str, str, str]] = {
    # regimes and the time axis
    "Regime": ("regime", N, "the plain regime"),
    "AgeGrid": ("regime", N, "the time axis"),
    "ConsumptionSavingsRegime": (
        "regime",
        F,
        "EGM-family declaration; solved by its kernel",
    ),
    "NestedConsumptionSavingsRegime": ("regime", F, "EGM-family declaration"),
    # grids
    "DiscreteGrid": ("grid", N, "codes; one-hot reads off the grid"),
    "LinSpacedGrid": ("grid", N, "get_coordinate + map_coordinates"),
    "LogSpacedGrid": ("grid", N, "get_coordinate + map_coordinates"),
    "IrregSpacedGrid": ("grid", N, "get_coordinate + map_coordinates"),
    "PiecewiseLinSpacedGrid": ("grid", N, "get_coordinate + map_coordinates"),
    "PiecewiseLogSpacedGrid": ("grid", N, "get_coordinate + map_coordinates"),
    "ConditionalAction": ("grid", F, "action grid that depends on a discrete action"),
    "off_grid clip": (
        "grid",
        N,
        "clip_lookup / clip_state: the value is clipped before the "
        "coordinate, as GridSearch",
    ),
    "off_grid raise": ("grid", F, "needs GridSearch's landing counts"),
    "AgeSpecializedGrid": (
        "grid",
        N,
        "built per period group; period grids are program inputs",
    ),
    "PeriodSpecializedGrid": (
        "grid",
        N,
        "built per period group; period grids are program inputs",
    ),
    # processes
    "RouwenhorstAR1Process": ("process", N, "weight factor (state, state')"),
    "TauchenAR1Process": ("process", N, "weight factor (state, state')"),
    "TauchenNormalMixtureAR1Process": ("process", N, "weight factor (state, state')"),
    "UniformIIDProcess": ("process", N, "weight factor (state'), reads no state"),
    "NormalIIDProcess": ("process", N, "weight factor (state')"),
    "LogNormalIIDProcess": ("process", N, "weight factor (state')"),
    "NormalMixtureIIDProcess": ("process", N, "weight factor (state')"),
    "JointNormalIIDProcess": ("process", F, "several jointly normal states"),
    "StateConditioned": (
        "process",
        N,
        "pylcm's weight function / shock realisation reads the state",
    ),
    # laws of motion
    "function law": ("law", N, "identity substitution or interpolated read"),
    "StochasticTransition": ("law", N, "weight factor over the next state"),
    "DeterministicTransition": ("law", N, "as a function law"),
    "fixed_transition": ("law", N, "identity substitution"),
    "deterministic_transition": (
        "law",
        N,
        "decorator producing DeterministicTransition",
    ),
    "stochastic_transition": ("law", N, "decorator producing StochasticTransition"),
    "AdditiveShockTransition": (
        "law",
        N,
        "post-decision shock: a fed draw inside the expectation",
    ),
    "JointTransition": ("law", F, "one lottery shared by several laws"),
    "Phased": ("law", N, "the solve variant, from the finalized regime"),
    "per-target laws": ("law", N, "each target block reads its own finalized laws"),
    # edges between regimes
    "Transition": ("edge", N, "regime weights"),
    "ByAge": ("edge", N, "regime weights (pylcm's resolved transition)"),
    "ByPeriod": ("edge", N, "regime weights (pylcm's resolved transition)"),
    "AgeRange": ("edge", N, "edge target declaration"),
    "PeriodRange": ("edge", N, "edge target declaration"),
    "Periods": ("edge", N, "edge target declaration"),
    "Gate": ("edge", U, "gated edges need pylcm's edge fold"),
    "MemberRoute": ("edge", U, "part of a gated edge"),
    # aggregation
    "LinearAggregator": ("aggregation", N, "W = u + beta * E[V']"),
    "LinearExpectation": ("aggregation", N, "the weighted expectation"),
    "CESAggregator": ("aggregation", N, "Epstein-Zin: W(u, CE) after the continuation"),
    "Decoupled": ("aggregation", F, "choose by one objective, store another"),
    "PowerMean": ("aggregation", N, "one lottery step over every node of every target"),
    "QuasiArithmeticMean": (
        "aggregation",
        N,
        "one lottery step over every node of every target",
    ),
    "CertaintyEquivalent": ("aggregation", N, "its own aggregate, in the lottery step"),
    # shocks
    "ExtremeValueTasteShocks": (
        "shock",
        N,
        "log-sum-exp semiring on the discrete actions, after the max over the continuous ones",
    ),
    "ShockGroup": (
        "shock",
        N,
        "a fed draw summed outside the actions (current) or inside the expectation (post-decision); nodes from pylcm's realise_nodes",
    ),
    "Normal": ("shock", N, "shock law"),
    "LogNormal": ("shock", N, "shock law"),
    "Uniform": ("shock", N, "shock law"),
    "NormalMixture": ("shock", N, "shock law"),
    "Discrete": ("shock", N, "shock law"),
    "GaussHermite": ("shock", N, "node rule"),
    "EqualSpaced": ("shock", N, "node rule"),
    "EqualSpacedUniform": ("shock", N, "node rule"),
    "MonteCarlo": ("shock", N, "node rule"),
    "QuasiMonteCarlo": ("shock", N, "node rule"),
    "Product": ("shock", N, "node rule"),
    "UserNodes": ("shock", N, "node rule"),
    # collective regimes, exits
    "CollectiveUtility": ("collective", F, "several members"),
    "CompositionAction": (
        "collective",
        F,
        "the members' composition decision (exit, entry)",
    ),
    "Destination": ("collective", F, "where a leaving member lands"),
    "PCOnActions": ("collective", F, "divorce with participation constraints"),
    "PCOnWeight": ("collective", F, "divorce with participation constraints"),
    "Transfer": ("collective", F, "divorce transfer under mutual consent"),
    "ParetoObjective": ("collective", F, "Pareto scalarization"),
    "ProjectedRegimeValue": ("collective", F, "reads another regime's current value"),
    "Consent": ("collective", F, "exit consent rule"),
    "Counterparty": ("collective", F, "exit consent rule"),
    "MutualConsent": ("collective", F, "exit rule"),
    # states, functions, parameters
    "DAG function": ("function", N, "traced, facts from its body"),
    "CompositeState": ("state", F, "one axis over reachable tuples"),
    "derived_categoricals": ("state", N, "read from the finalized functions"),
    "AgeSpecializedFunction": (
        "function",
        N,
        "built per period group (split by its signature)",
    ),
    "PeriodSpecializedFunction": (
        "function",
        N,
        "built per period group (split by its signature)",
    ),
    "piecewise_affine": ("function", N, "traced like any function"),
    "affine_breakpoint": ("function", N, "part of piecewise_affine"),
    "case_boundary": (
        "function",
        N,
        "read from pylcm's finalized functions (pieces composed)",
    ),
    "piece": ("function", N, "read from pylcm's finalized functions"),
    "smooth_helper": ("function", N, "traced like any function"),
    "TimeVarying": ("parameter", N, "resolved into flat parameters"),
    "time_varying_params": ("parameter", N, "resolved into flat parameters"),
    "liquid_law_from_resources": ("function", N, "a plain law function"),
    "liquid_law_from_savings": ("function", N, "a plain law function"),
    "cash_on_hand_with_subsidy": ("function", N, "a plain function"),
    "LiquidMargin": ("egm", F, "part of an EGM-family regime"),
    "OuterContinuousMargin": ("egm", F, "part of an EGM-family regime"),
    "NetOfAdjustmentCost": ("egm", F, "part of an EGM-family regime"),
    "post_decision_lower_bound": ("egm", F, "part of an EGM-family regime"),
    "outer_unchanged": ("egm", F, "part of an EGM-family regime"),
    # not modelling constructs
    "Condition": ("facts", X, "declared fact, does not change values"),
    "implies": ("facts", X, "declared fact"),
    "ref": ("facts", X, "declared fact"),
    "GridBreakpoint": ("helper", X, "part of a piecewise grid"),
    "categorical": ("helper", X, "builds a category class"),
    "category_with": ("helper", X, "category lookup"),
    "characteristics": ("helper", X, "category table"),
    "FunctionDeclaration": ("helper", X, "signature declaration"),
    "InitialNodes": ("simulation", X, "simulation start"),
    "PolicyLookup": ("simulation", X, "policy query"),
    "SimulationResult": ("simulation", X, ""),
    "Model": ("tooling", X, ""),
    "ModelDeclarations": ("tooling", X, ""),
    "ExecutionConfig": ("tooling", X, ""),
    "InvariantBlockSchedule": ("tooling", X, ""),
    "PeriodCandidate": ("tooling", X, ""),
    "LoweredPeriodCandidate": ("tooling", X, ""),
    "SimulateSnapshot": ("tooling", X, ""),
    "SolveSnapshot": ("tooling", X, ""),
    "save_solution": ("tooling", X, ""),
    "load_solution": ("tooling", X, ""),
    "load_legacy_solution": ("tooling", X, ""),
    "load_snapshot": ("tooling", X, ""),
    "UnlabelledTimeParameterWarning": ("tooling", X, ""),
    "EULER_GAMMA": ("tooling", X, ""),
    "__version__": ("tooling", X, ""),
    "shocks": ("tooling", X, "module; its declarations are listed under shock"),
}

# internal class names -> registry names
_ALIASES = {
    "_IdentityTransition": "fixed_transition",
    "function": "DAG function",
    "partial": "DAG function",
}
_SHOCK_EXPORTS = (
    "ShockGroup",
    "Normal",
    "LogNormal",
    "Uniform",
    "NormalMixture",
    "Discrete",
    "GaussHermite",
    "EqualSpaced",
    "EqualSpacedUniform",
    "MonteCarlo",
    "QuasiMonteCarlo",
    "Product",
    "UserNodes",
)


def check_exports() -> list[str]:
    """Names pylcm exports that the registry does not classify."""
    import lcm
    import lcm.shocks

    names = set(lcm.__all__) | {n for n in _SHOCK_EXPORTS if hasattr(lcm.shocks, n)}
    return sorted(names - set(REGISTRY))


def stale_entries() -> list[str]:
    """Registry names pylcm no longer exports (descriptive entries excluded)."""
    import lcm
    import lcm.shocks

    names = set(dir(lcm)) | set(dir(lcm.shocks))
    return sorted(
        n for n in REGISTRY if n[0].isupper() and " " not in n and n not in names
    )


def coverage(statuses: dict[str, str] | None = None) -> dict:
    """Counts and percentage over the modelling blocks (n/a excluded)."""
    statuses = statuses or {k: v[1] for k, v in REGISTRY.items()}
    counts = defaultdict(int)
    for s in statuses.values():
        counts[s] += 1
    modelling = counts[N] + counts[F] + counts[U]
    return {
        "counts": dict(counts),
        "modelling": modelling,
        "native_pct": 100 * counts[N] / modelling if modelling else 0.0,
    }


# --------------------------------------------------------------------------- detection


def _walk(obj, found: set, seen: set, depth: int = 0) -> None:
    if depth > 12 or id(obj) in seen:
        return
    seen.add(id(obj))
    t = type(obj)
    name = _ALIASES.get(t.__name__, t.__name__)
    module = getattr(t, "__module__", "") or ""
    if name in REGISTRY and (
        module.startswith(("lcm", "_lcm")) or name == "DAG function"
    ):
        found.add(name)
    # a user's own subclass of an extension point counts as that extension point
    if not module.startswith(("lcm", "_lcm")) and any(
        b.__name__ == "CertaintyEquivalent" and b.__module__.startswith(("lcm", "_lcm"))
        for b in t.__mro__[1:]
    ):
        found.add("CertaintyEquivalent")
    if isinstance(obj, (types.FunctionType, str, bytes, int, float, bool, type(None))):
        return
    if isinstance(obj, dict) or (hasattr(obj, "items") and callable(obj.items)):
        try:
            for v in obj.values():
                _walk(v, found, seen, depth + 1)
        except Exception:
            pass
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            _walk(v, found, seen, depth + 1)
        return
    if dataclasses.is_dataclass(obj) and module.startswith(("lcm", "_lcm")):
        for f in dataclasses.fields(obj):
            _walk(getattr(obj, f.name, None), found, seen, depth + 1)


def blocks_used(model) -> dict[str, set]:
    """Registry names each regime of a model uses (its own declarations and its edges)."""
    out: dict[str, set] = {}
    shock_groups = getattr(getattr(model, "_shock_registry", None), "groups", {}) or {}
    for name, user in model._user_regimes.items():
        found: set = set()
        _walk(user, found, set())
        found.add(_ALIASES.get(type(user).__name__, type(user).__name__))
        for law in user.state_transitions.values():
            if isinstance(law, types.FunctionType):
                found.add("function law")
            elif isinstance(law, dict) or type(law).__name__ == "mappingproxy":
                found.add("per-target laws")
        for grid in {**user.states, **user.actions}.values():
            mode = getattr(grid, "off_grid", "extrapolate")
            if mode in ("clip_lookup", "clip_state"):
                found.add("off_grid clip")
            elif mode == "raise":
                found.add("off_grid raise")
        if getattr(user, "derived_categoricals", None):
            found.add("derived_categoricals")
        for g in getattr(user, "shocks", ()) or ():
            if g in shock_groups:
                _walk(shock_groups[g], found, set())
        _walk(model._declared_transitions.get(name, ()), found, set())
        out[name] = {f for f in found if f in REGISTRY}
    out["(model)"] = (
        {"AgeGrid", "Transition"} if model._declared_transitions else {"AgeGrid"}
    )
    return out
