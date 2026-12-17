"""Run the solver preconditions that need real parameter values.

A solver's scope condition is sometimes a property of the *evaluated* model
rather than of its structure: whether the budget is affine in the liquid state
between declared breakpoints, whether a carried state's law is constant within
an interval. Deciding either requires the tax schedules, tables, and
coefficients that only exist once the user supplies params, so the check cannot
run in `Solver.validate`, which the engine calls while building kernels at
`Model` construction.

Such a solver publishes its checks as `SolutionKernels.param_checks`, and `Model`
hands every published check every parameter draw. How many of those draws a check
actually evaluates is the solver's own decision: a precondition established for
one draw need not hold for another, but for many models the declarations that
decide it do not move with the parameters, and re-deriving the same verdict on
every criterion evaluation is the dominant cost of the solve. NB-EGM exposes that
choice as `NBEGM.probe_schedule`.
"""

from typing import cast

import jax.numpy as jnp

from _lcm.engine import Regime
from _lcm.materialization import DatedGenerationMaterializer
from _lcm.params.edges import regime_kernel_params
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.regime_building.collective import PARETO_OBJECTIVE_ENTRY, ParetoWeights
from _lcm.time import TimeAxis, coordinate_at
from _lcm.typing import FlatParams, FlatRegimeParams, RegimeName
from lcm.exceptions import InvalidParamsError
from lcm.typing import FloatND
lazy from _lcm.solution.nbegm import _DeferredProbe


def check_solver_params[M: DatedGenerationMaterializer | None](
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    materializer: M,
) -> M:
    """Run every regime solver's parameter-dependent preconditions.

    Returns the materializer, which holds what the deferred probes placed.

    Each check receives the regime's *complete* parameter vector — the params
    supplied to `solve` overlaid on the ones fixed at model construction. A
    precondition is a statement about the model's functions, and a schedule the
    author declared fixed is still what the budget reads; handing over only the
    free params would leave the fixed ones to be synthesized, which is the
    situation running at solve time exists to avoid.

    Args:
        regimes: Immutable mapping of regime names to regimes.
        flat_params: Immutable mapping of regime names to flat parameter mappings.

    Raises:
        Exception: Whatever a failing check raises — each solver owns its own
            error type and message.

    """
    complete = frozendict(
        {
            name: frozendict(
                {
                    **regime.resolved_fixed_params,
                    **regime_kernel_params(flat_params=flat_params, regime_name=name),
                }
            )
            for name, regime in regimes.items()
        }
    )
    for regime in regimes.values():
        for check in regime.solution.param_checks:
            if materializer is None:
                check(flat_params=complete)
                continue
            if type(check) is _DeferredProbe:
                materializer = check.evaluate(
                    flat_params=complete, materializer=materializer
                )
            else:
                check(flat_params=complete)
    return materializer


def check_pareto_weights(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    ages: TimeAxis,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> None:
    """Check every collective regime's Pareto weights against its parameters.

    What a Pareto weighting is — one finite, non-negative weight per
    member, with a strictly positive total — is a property of the *values*
    when a weight is declared as a function of a parameter or a state. A
    declaration that is admissible for one draw is not for the next, so this
    runs on every solve, on the regime's own grid, at every age the regime is
    active.

    Args:
        regimes: Immutable mapping of regime names to regimes.
        flat_params: Immutable mapping of regime names to flat parameter
            mappings.
        ages: The model's age grid, read for the age of each active period.

    Raises:
        InvalidParamsError: On the first inadmissible weighting, naming the
            regime, the member, and the parameter entry it comes from.

    """
    for regime_name, regime in regimes.items():
        weights = regime.solution.pareto_weights
        if weights is None:
            continue
        regime_params = frozendict(
            {
                **regime.solution.resolved_fixed_params,
                **regime_kernel_params(
                    flat_params=flat_params, regime_name=regime_name
                ),
            }
        )
        _check_one_regimes_weights(
            regime_name=regime_name,
            regime=regime,
            regime_params=regime_params,
            ages=ages,
            process_grid_resolver=process_grid_resolver,
        )


def _check_one_regimes_weights(
    *,
    regime_name: RegimeName,
    regime: Regime,
    regime_params: FlatRegimeParams,
    ages: TimeAxis,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> None:
    """Evaluate one regime's declared weights over its grid and judge them.

    Raises:
        InvalidParamsError: On the first inadmissible weighting.

    """
    weights = cast("ParetoWeights", regime.solution.pareto_weights)
    states = regime.solution.state_action_space(
        regime_params=regime_params, process_grid_resolver=process_grid_resolver
    ).states
    read_states = [name for name in weights.arg_names if name in states]
    mesh = (
        dict(
            zip(
                read_states,
                jnp.meshgrid(*(states[name] for name in read_states), indexing="ij"),
                strict=True,
            )
        )
        if read_states
        else {}
    )
    for period in regime.active_periods:
        supplied = {
            **mesh,
            **regime_params,
            "period": jnp.int32(period),
            "age": jnp.asarray(coordinate_at(ages=ages, step=period)),
        }
        declared = weights.declared(
            **{name: supplied[name] for name in weights.arg_names}
        )
        _fail_if_not_a_pareto_weighting(
            regime_name=regime_name, declared=declared, period=period
        )
        if regime.has_taste_shocks:
            _fail_if_not_one_decider(
                regime_name=regime_name, declared=declared, period=period
            )


def _fail_if_not_a_pareto_weighting(
    *,
    regime_name: RegimeName,
    declared: frozendict[str, FloatND],
    period: int,
) -> None:
    """Judge one period's declared weights.

    Raises:
        InvalidParamsError: If a weight is non-finite or negative anywhere, or
            if the total is not strictly positive somewhere.

    """
    where = f"regime {regime_name!r} at period {period}"
    for name, weight in sorted(declared.items()):
        arr = jnp.asarray(weight)
        if not bool(jnp.all(jnp.isfinite(arr))):
            msg = (
                f"The Pareto weight of member {name!r} in {where} is not "
                f"finite everywhere on the regime's grid (min {float(jnp.min(arr))}, "
                f"max {float(jnp.max(arr))}). Check the "
                f"'{PARETO_OBJECTIVE_ENTRY}' entry of this regime's params."
            )
            raise InvalidParamsError(msg)
        if bool(jnp.any(arr < 0)):
            msg = (
                f"The Pareto weight of member {name!r} in {where} is "
                f"negative somewhere on the regime's grid (min "
                f"{float(jnp.min(arr))}). A Pareto weighting is non-negative; "
                f"check the '{PARETO_OBJECTIVE_ENTRY}' entry of this regime's "
                "params."
            )
            raise InvalidParamsError(msg)
    total = sum(jnp.asarray(weight) for weight in declared.values())
    if not bool(jnp.all(jnp.asarray(total) > 0)):
        msg = (
            f"The Pareto weights in {where} do not sum to a positive total "
            "everywhere on the regime's grid, so the Pareto-weighted objective "
            "is identically zero there and its argmax is undefined. Check the "
            f"'{PARETO_OBJECTIVE_ENTRY}' entry of this regime's params."
        )
        raise InvalidParamsError(msg)


def _fail_if_not_one_decider(
    *,
    regime_name: RegimeName,
    declared: frozendict[str, FloatND],
    period: int,
) -> None:
    """Require one positive Pareto weight per cell of a collective taste-shock regime.

    Under EV1 taste shocks the members' choice is the smoothed choice of the
    one member whose weight is positive, so a cell with two such members, or
    none, has no deciding member.

    Raises:
        InvalidParamsError: If the number of members with a positive weight is
            not one somewhere on the regime's grid.

    """
    n_positive = sum(
        jnp.asarray(weight > 0, dtype=jnp.int32) for weight in declared.values()
    )
    if not bool(jnp.all(jnp.asarray(n_positive) == 1)):
        msg = (
            f"The Pareto weights in regime {regime_name!r} at period {period} do "
            "not give exactly one member a positive weight everywhere on the "
            f"regime's grid (between {int(jnp.min(n_positive))} and "
            f"{int(jnp.max(n_positive))} members). Under EV1 taste shocks the "
            "member with the positive weight decides, so every other member's "
            f"weight must be 0. Check the '{PARETO_OBJECTIVE_ENTRY}' entry of "
            "this regime's params."
        )
        raise InvalidParamsError(msg)
