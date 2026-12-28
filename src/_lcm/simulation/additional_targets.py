"""Optional `additional_targets` computation for `SimulationResult.to_dataframe`."""

import inspect
import math
from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
from dags import concatenate_functions, get_ancestors
from dags import dag as dags_dag

from _lcm.egm.budget import DCEGM_BUDGET_CONSTRAINT_NAME
from _lcm.engine import Regime
from _lcm.typing import (
    FlatRegimeParams,
    QualifiedName,
    RegimeName,
    TransitionFunctionName,
    TransitionFunctionsMapping,
)
from _lcm.utils.containers import in_message_order
from _lcm.utils.dispatchers import vmap_1d
from lcm.exceptions import InvalidAdditionalTargetsError
from lcm.typing import BoolND, FloatND, FunctionName, IntND, UserFunction


def _resolve_targets(
    *,
    additional_targets: tuple[FunctionName, ...] | str | None,
    available_targets: tuple[FunctionName, ...],
) -> tuple[FunctionName, ...] | None:
    """Resolve and validate additional targets.

    Args:
        additional_targets: User-provided targets specification, a sequence frozen
            to a tuple at the public entry; a string is `"all"` or refused.
        available_targets: Tuple of all available target names.

    Returns:
        Resolved tuple of target names, or None if no targets requested.

    Raises:
        InvalidAdditionalTargetsError: If any target is not available.

    """
    if additional_targets is None:
        return None
    if isinstance(additional_targets, str):
        if additional_targets == "all":
            return available_targets
        raise InvalidAdditionalTargetsError(
            "Provide a sequence of target names, 'all', or None; "
            f"got bare string {additional_targets!r}."
        )

    resolved_targets = tuple(additional_targets)
    invalid = set(resolved_targets) - set(available_targets)
    if invalid:
        raise InvalidAdditionalTargetsError(
            f"Targets {sorted(invalid)} not found in any regime. "
            f"Available targets: {available_targets}"
        )

    return resolved_targets


def _collect_all_available_targets(
    regimes: frozendict[RegimeName, Regime],
) -> frozenset[str]:
    """Collect all available target names across all regimes."""
    all_targets: set[FunctionName] = set()
    for regime in regimes.values():
        all_targets.update(_get_available_targets_for_regime(regime))
    return frozenset(all_targets)


def _get_available_targets_for_regime(regime: Regime) -> frozenset[str]:
    """Get available target names for a single regime.

    Internal machinery is excluded: synthesized internal functions, stochastic
    weight functions, and the budget mask synthesized for DC-EGM regimes (an
    implementation detail of the simulate-phase argmax, not a user-declared
    constraint). A regime that solves from a continuation also excludes
    `inverse_marginal_utility` — its `marginal_continuation` argument exists only
    inside the Euler inversion, so it is not computable from simulation data;
    the exclusion is gated on the `solves_from_continuation` capability, not the
    solver type.

    The two names (`DCEGM_BUDGET_CONSTRAINT_NAME`, `"inverse_marginal_utility"`)
    are name-based couplings to the EGM step's internal functions — the one spot
    the generic simulation layer must know them. Synthesized functions instead
    carry the internal marker, so a new adapter inherits the exclusion without
    adding another name coupling here.
    """
    sim = regime.simulation
    excluded = (
        {DCEGM_BUDGET_CONSTRAINT_NAME}
        | _get_stochastic_weight_function_names(regime)
        | {
            name
            for pool in (sim.functions, sim.constraints)
            for name, func in pool.items()
            if getattr(func, "_lcm_internal_no_params", False)
            or getattr(func, "_lcm_joint_normal_output", False)
        }
    )
    if regime.solution.solves_from_continuation:
        excluded.add("inverse_marginal_utility")
    candidates = {name for name in sim.functions if name not in excluded} | {
        name for name in sim.constraints if name not in excluded
    }
    return frozenset(candidates) - _decision_only_target_names(
        regime=regime, candidates=frozenset(candidates)
    )


def _decision_only_target_names(
    *, regime: Regime, candidates: frozenset[str]
) -> frozenset[str]:
    """Names whose realized recomputation would not be the decision's quantity.

    Reading a chosen `next_<state>` does not by itself make a function
    decision-only. A deterministic, phase-invariant transition is a function of
    the row's own state and action, so recomputing it from a realized row
    reproduces exactly the value that entered the argmax — the NEGM/DC-EGM
    durable pattern, where the budget constraint cuts on the next durable stock,
    is realized and publishable.

    Two ancestries are not:

    - **A transition the pool cannot produce.** `_build_functions_pool` carries
      the deterministic producers only; a stochastic `next_<state>` is drawn, not
      computed, so a target reading one has no realized value to report.
    - **A phase-split transition.** When the law is `Phased`, the perceived
      (solve) law prices the decision while the true (simulate) law governs the
      realized draw. Recomputing from the simulate-phase pool yields a
      well-defined number under the *objective* law — but that is not the
      quantity the agent decided on, and publishing it as the realized target
      would be quietly wrong.

    Excluding these means `additional_targets="all"` skips them and an explicit
    request gets a clean "not available" error rather than a confusing
    missing-argument failure deep in the target DAG, or a plausible wrong number.
    """
    unpublishable = _unresolvable_transition_names(
        regime
    ) | _phase_split_transition_names(regime)
    if not unpublishable or not candidates:
        return frozenset(set())
    pool = _build_functions_pool(regime)
    dag = dags_dag.create_dag(functions=pool, targets=sorted(candidates))

    # DAG edges point from an input to the functions that consume it. Starting at
    # every unpublishable transition and walking successors therefore finds all
    # candidate targets whose ancestry contains one. Build and traverse the graph
    # once per regime; rebuilding it separately for every candidate dominates
    # SimulationResult construction in function-rich models.
    reached = set(unpublishable) & set(dag)
    pending = list(reached)  # noqa: MOR006 - worklist of a closure; the result is a set
    while pending:
        node = pending.pop()
        for dependent in dag.successors(node):
            if dependent not in reached:
                reached.add(dependent)
                pending.append(dependent)
    return frozenset(candidates & reached)


def _unresolvable_transition_names(regime: Regime) -> frozenset[str]:
    """Transition names the realized-target pool cannot produce."""
    pool = _build_functions_pool(regime)
    return frozenset(
        {
            transition_name
            for bundle in regime.simulation.transitions.values()
            for transition_name in bundle
            if transition_name not in pool
        }
    )


def _phase_split_transition_names(regime: Regime) -> frozenset[str]:
    """Transition names whose perceived (solve) law differs from the true one.

    Compared per target and on the *unwrapped* function: canonicalization renames
    a law into a distinct per-target wrapper, so wrapper identity would report a
    split for every coarse-broadcast law. `inspect.unwrap` recovers the raw user
    source, which is identical across phases exactly when the law is bare.
    """
    solve_laws = _laws_by_target(regime.solution.transitions)
    simulate_laws = _laws_by_target(regime.simulation.transitions)
    return frozenset(
        {
            transition_name
            for transition_name in set(solve_laws) & set(simulate_laws)
            if solve_laws[transition_name] != simulate_laws[transition_name]
        }
    )


def _laws_by_target(
    transitions: TransitionFunctionsMapping,
) -> frozendict[TransitionFunctionName, frozendict[RegimeName, UserFunction]]:
    """Map each transition name to its unwrapped law per target regime."""
    laws: dict[TransitionFunctionName, dict[RegimeName, UserFunction]] = {}
    for target_regime_name, bundle in transitions.items():
        for transition_name, law in bundle.items():
            laws.setdefault(transition_name, {})[target_regime_name] = inspect.unwrap(
                law
            )
    return frozendict({name: frozendict(by_target) for name, by_target in laws.items()})


def _get_stochastic_weight_function_names(regime: Regime) -> frozenset[str]:
    """Get names of internal stochastic weight functions.

    These are functions named `weight_{transition_name}` that return probability arrays
    for stochastic state transitions. They should not be exposed as available targets.
    """
    transition_plans = regime.simulation.transition_plans
    return frozenset(
        {
            f"weight_{target_regime_name}__{transition_name}"
            for target_regime_name, bundle in (regime.simulation.transitions.items())
            for transition_name in bundle
            if transition_plans[target_regime_name].is_lottery(transition_name)
        }
    )


def _filter_targets_for_regime(
    *,
    targets: tuple[FunctionName, ...],
    regime: Regime,
) -> tuple[str, ...]:
    """Filter targets to only those available in this regime."""
    available = _get_available_targets_for_regime(regime)
    return tuple(t for t in targets if t in available)


def _compute_targets(
    *,
    data: frozendict[str, np.ndarray | FloatND | IntND | BoolND | tuple[str, ...]],
    targets: tuple[FunctionName, ...],
    regime: Regime,
    regime_params: FlatRegimeParams,
    agent_batch_size: int | None = None,
) -> frozendict[str, FloatND | IntND | BoolND | np.ndarray]:
    """Compute additional targets for a regime.

    The target DAG is vmapped over independent in-regime agent-period rows.
    A positive `agent_batch_size` uses that saved extent for every chunk: a
    partial chunk repeats its last actual row, then trims its outputs on host.
    Each chunk's outputs reach host before the next runs. This bounds the row
    workspace and preserves shapes as regime membership changes; it does not
    admit the target DAG against a device-byte budget. `0`/`None` and empty data
    retain the single-pass path. Values are identical on the original rows.
    """
    functions_pool = _build_functions_pool(regime)
    _fail_if_targets_depend_on_age_specialized(
        targets=targets, functions_pool=functions_pool, regime=regime
    )
    target_func = _create_target_function(
        functions_pool=functions_pool, targets=targets
    )
    # Merge resolved fixed params with runtime params so that the target
    # function (built from raw user functions) receives all needed arguments.
    all_params = {**regime.resolved_fixed_params, **regime_params}
    flat_param_names = frozenset(all_params.keys())
    variables = _get_function_variables(func=target_func, param_names=flat_param_names)
    vectorized_func = vmap_1d(func=target_func, variables=variables)

    inputs = {k: v for k, v in data.items() if k in variables}
    n_rows = len(data["period"])

    if not agent_batch_size or n_rows == 0:
        kwargs = {k: jnp.asarray(v) for k, v in inputs.items()}
        result = vectorized_func(**all_params, **kwargs)
        _fail_if_a_target_is_not_scalar(
            result=result, has_row_axis=bool(variables), regime=regime
        )
        return frozendict(
            {k: _one_value_per_row(values=v, n_rows=n_rows) for k, v in result.items()}
        )

    # Slice the (host-resident) inputs and move only one chunk to the device at a
    # time, so the fused DAG's workspace is bounded by the chunk.
    host_inputs = {name: np.asarray(values) for name, values in inputs.items()}
    chunk_outputs: list[frozendict[str, np.ndarray]] = []
    for start in range(0, n_rows, agent_batch_size):
        stop = min(start + agent_batch_size, n_rows)
        chunk_kwargs = {}
        for name, values in host_inputs.items():
            chunk = values[start:stop]
            if stop - start < agent_batch_size:
                chunk = np.concatenate(
                    (
                        chunk,
                        np.repeat(
                            chunk[-1:], agent_batch_size - (stop - start), axis=0
                        ),
                    )
                )
            chunk_kwargs[name] = jnp.asarray(chunk)
        chunk_result = vectorized_func(**all_params, **chunk_kwargs)
        _fail_if_a_target_is_not_scalar(
            result=chunk_result, has_row_axis=bool(variables), regime=regime
        )
        chunk_outputs.append(
            frozendict(
                {
                    k: np.asarray(
                        _one_value_per_row(values=v, n_rows=agent_batch_size)
                    )[: stop - start]
                    for k, v in chunk_result.items()
                }
            )
        )

    return frozendict(
        {name: np.concatenate([out[name] for out in chunk_outputs]) for name in targets}
    )


def _fail_if_a_target_is_not_scalar(
    *,
    result: frozendict[FunctionName, FloatND | IntND | BoolND],
    has_row_axis: bool,
    regime: Regime,
) -> None:
    """Refuse targets that return more or less than one number per row.

    Without a row axis, an array with as many entries as there are rows would
    otherwise pass as one number per row.
    """
    shapes = frozendict(
        {
            name: jnp.shape(values)[1:] if has_row_axis else jnp.shape(values)
            for name, values in result.items()
        }
    )
    offending = in_message_order(
        frozenset({name for name, shape in shapes.items() if math.prod(shape) != 1})
    )
    if offending:
        listed = ", ".join(f"{name!r} (shape {shapes[name]})" for name in offending)
        raise InvalidAdditionalTargetsError(
            f"Additional targets must return one number per agent and period. In "
            f"regime {regime.name!r}, these functions return arrays: {listed}. "
            f"Request the other targets by name instead of 'all'. To report an "
            f"entry of an array, add a function to the regime that returns it."
        )


def _one_value_per_row(
    *, values: FloatND | IntND | BoolND | np.ndarray | float, n_rows: int
) -> FloatND | IntND | BoolND:
    """Return a target's values shaped as exactly one entry per row.

    A target that reads no per-agent variable — a terminal regime's constant
    `utility` is the ordinary case — comes back from the vectorized DAG without
    a row axis, and a single row's chunk comes back with one of length one that
    a squeeze would remove. Either shape put into a `DataFrame` gives a column
    of array objects rather than numbers, which then compares by identity and
    carries no dtype. An array with a single entry counts as that entry.
    """
    arr = jnp.asarray(values)
    if arr.size == 1:
        return jnp.full((n_rows,), arr.reshape(()))
    return arr.reshape(n_rows)


def _fail_if_targets_depend_on_age_specialized(
    *,
    targets: tuple[FunctionName, ...],
    functions_pool: frozendict[str, UserFunction],
    regime: Regime,
) -> None:
    """Reject targets whose DAG reads a policy-specialized function.

    The rejected functions are those specialized via `AgeSpecializedFunction`.

    The published simulation functions hold each specialized function resolved at
    the regime's representative age only; computing a period-specific target from
    them would silently use the wrong age's policy closure.
    """
    specialized = regime.simulation.age_specialized_function_names
    if not specialized:
        return
    consumed = (
        get_ancestors(functions_pool, targets=targets, include_targets=True)
        & specialized
    )
    if consumed:
        raise InvalidAdditionalTargetsError(
            f"Targets {sorted(set(targets))} depend on the policy-specialized "
            f"(`AgeSpecializedFunction`) function(s) {sorted(consumed)}. Published "
            f"simulation functions hold one representative-age closure, so a "
            f"period-specific value computed from them would use the wrong age's "
            f"policy. Compute such quantities inside the model (as a state or a "
            f"logged function) instead."
        )


def _build_functions_pool(regime: Regime) -> frozendict[str, UserFunction]:
    """Build pool of available functions for target computation."""
    sim = regime.simulation
    pool: dict[str, UserFunction] = {**sim.functions, **sim.constraints}
    if sim.compute_regime_transition_probs is not None:
        pool["regime_transition_probs"] = sim.compute_regime_transition_probs
    return frozendict(pool)


def _create_target_function(
    *,
    functions_pool: frozendict[str, UserFunction],
    targets: tuple[FunctionName, ...],
) -> Callable[..., frozendict[FunctionName, FloatND | IntND | BoolND]]:
    """Create combined function for computing targets, keyed by target name."""
    return concatenate_functions(
        functions=functions_pool,
        targets=targets,
        return_type="dict",
        return_immutables=True,
        set_annotations=True,
    )


def _get_function_variables(
    *,
    func: UserFunction,
    param_names: frozenset[QualifiedName],
) -> tuple[str, ...]:
    """Get variable names from signature, excluding flat param names."""
    return tuple(p for p in inspect.signature(func).parameters if p not in param_names)
