"""Metadata and discrete-output dtypes for `SimulationResult`."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from _lcm.engine import PeriodRegimeSimulationData, Regime
from _lcm.processes.joint_normal_lowering import (
    coordinate_names,
    joint_normal_declarations,
)
from _lcm.regime_building.processing import compute_merged_discrete_categories
from _lcm.time import TimeAxis, stages_per_period, step_count
from _lcm.typing import ActionName, ProcessName, RegimeName, RegimeNamesToIds, StateName
from _lcm.utils.containers import by_position, unique_in_order
from lcm.grids import DiscreteGrid
from lcm.phased import Phased
from lcm.processes import JointNormalIIDProcess
from lcm.regime import Regime as UserRegime
from lcm.shocks import Discrete, ShockGroup, ShockGroupName

# A category of a published discrete column: a label, or the number of a value grid.
type CategoryValue = str | int | float


@dataclass(frozen=True)
class ResultMetadata:
    """Pre-computed metadata about a `SimulationResult`."""

    regime_names: tuple[RegimeName, ...]
    """Names of all regimes in the model."""

    state_names: tuple[StateName, ...]
    """State names of all regimes, in declared order.

    Each regime lists its states as it declares them (`Regime.state_order`); the
    regimes are read in `regime_names` order and a name keeps its first place.
    """

    action_names: tuple[ActionName, ...]
    """Action names of all regimes, in declared order (`Regime.action_order`).

    The regimes are read in `regime_names` order and a name keeps its first place.
    """

    n_periods: int
    """Number of periods in the simulation."""

    n_agents: int
    """Number of agents simulated."""

    regime_to_states: frozendict[RegimeName, tuple[StateName, ...]]
    """Immutable mapping of regime names to their state variable names."""

    regime_to_actions: frozendict[RegimeName, tuple[ActionName, ...]]
    """Immutable mapping of regime names to their action variable names."""

    regime_to_publishes_nested_policy: frozendict[RegimeName, bool]
    """Whether each regime can publish a nested continuous-outer policy read.

    True exactly for regimes solved by NNBEGM, the only solver that constructs a
    `NestedEGMSimPolicy`. The `nested_policy_fallback` column is emitted only
    for those regimes: elsewhere it would be a constant-False column in every
    user's dataframe.
    """

    discrete_categories: frozendict[str, tuple[CategoryValue, ...]]
    """Immutable mapping of discrete variable names to their categories.

    A category-class grid's string labels, or a value grid's numbers.
    """

    discrete_ordered: frozendict[str, bool]
    """Immutable mapping of discrete variable names to their ordered flag."""

    regime_discrete_categories: frozendict[
        tuple[RegimeName, str], tuple[CategoryValue, ...]
    ]
    """Immutable mapping of (regime_name, var_name) to per-regime categories."""

    regime_to_members: frozendict[RegimeName, tuple[str, ...]] = frozendict({})
    """Immutable mapping of regime names to their ordered member names.

    Captured at `SimulationResult.__init__` time (when `regimes` is always fully
    populated) so `to_dataframe` can split a regime's recorded `value` into its
    members' columns even after `save()` has dropped the `Regime` objects
    themselves — see `_lcm.simulation.result_dataframe._process_regime`.
    """

    member_names_to_ids: frozendict[str, int] = frozendict({})
    """The model's role vocabulary: every member name, as a code.

    One mapping for the whole model rather than one per regime, so the
    `own_member` column means the same thing in every row and a role can
    be compared across regimes. Empty for a model with no collective regime,
    and for a saved artifact whose metadata payload predates the field — the
    column is then published as raw codes rather than labels.
    """

    regime_to_joint_normals: frozendict[
        RegimeName, frozendict[ProcessName, JointNormalIIDProcess]
    ] = frozendict({})
    """Physical-output laws, independent of compiled regime workspaces.

    Fixed parameter leaves are frozen into each declaration. Runtime leaves are
    read from the result's flat parameters. Empty for artifacts predating joint laws.
    """

    randomness: frozendict[str, str] = frozendict({})
    """Address version, PRNG implementations and floating precision of this run.

    Empty for an archive that did not record its random experiment.
    """


def _get_output_dtypes(
    *,
    user_regimes: frozendict[RegimeName, UserRegime],
    regime_names_to_ids: RegimeNamesToIds,
    shocks: frozendict[ShockGroupName, ShockGroup],
) -> frozendict[str, pd.CategoricalDtype]:
    """Compute pandas CategoricalDtype for all discrete output columns.

    Merge ordered categories across regimes via topological sort. This must be
    called after model validation (which guarantees merges succeed). A variable
    declared with `values` has the same values wherever it appears, and they are
    its categories: integers or floats, in ascending order.

    Args:
        user_regimes: Mapping of regime names to user-provided `Regime` instances.
        regime_names_to_ids: Mapping of regime names to integer IDs.
        shocks: Model-level current-IID laws supplying physical-output codecs.

    Returns:
        Immutable mapping of variable name to `pd.CategoricalDtype`. Includes
        all discrete state/action/current-shock variables and `"regime_name"`.

    """
    merged_categories, ordered_flags = compute_merged_discrete_categories(user_regimes)
    declared_values = {
        var_name: grid.values  # noqa: PD011
        for user_regime in user_regimes.values()
        for var_name, entry in {**user_regime.states, **user_regime.actions}.items()
        for grid in (entry.simulate if isinstance(entry, Phased) else entry,)
        if isinstance(grid, DiscreteGrid) and grid.values is not None  # noqa: PD011
    }

    dtypes: dict[str, pd.CategoricalDtype] = {}
    for var_name, categories in {**merged_categories, **declared_values}.items():
        dtypes[var_name] = pd.CategoricalDtype(
            categories=list(categories),
            ordered=ordered_flags.get(var_name, True),
        )

    for group in shocks.values():
        for var_name, law in group.shocks.items():
            if isinstance(law, Discrete):
                grid = DiscreteGrid(category_class=law.categories)
                dtypes[var_name] = pd.CategoricalDtype(
                    categories=list(grid.categories), ordered=grid.ordered
                )

    dtypes["regime_name"] = pd.CategoricalDtype(
        categories=list(
            by_position(
                items=regime_names_to_ids, position=regime_names_to_ids.__getitem__
            )
        ),
        ordered=False,
    )

    return frozendict(dtypes)


def _compute_metadata(
    *,
    regimes: frozendict[RegimeName, Regime],
    raw_results: frozendict[RegimeName, frozendict[int, PeriodRegimeSimulationData]],
    simulation_output_dtypes: frozendict[str, pd.CategoricalDtype],
    ages: TimeAxis,
    nested_policy_regimes: frozenset[RegimeName] = frozenset(),
    randomness: frozendict[str, str] = frozendict({}),
) -> ResultMetadata:
    """Compute metadata from canonical regimes, raw results, and output dtypes.

    `nested_policy_regimes` names the regimes whose solve published a
    `NestedEGMSimPolicy`. It is a property of the solved MODEL, not of the
    simulated agents, so the dataframe schema it gates stays data-independent.
    """
    # The regime ids, not the written order of `regimes`, fix the output layout.
    regime_names = tuple(simulation_output_dtypes["regime_name"].categories)

    if regimes.keys() != set(regime_names):
        msg = (
            f"The simulated regimes {sorted(regimes)} are not the regimes of the "
            f"`regime_name` column, {sorted(regime_names)}."
        )
        raise ValueError(msg)
    regime_to_declared_states: dict[RegimeName, tuple[StateName, ...]] = {}
    regime_to_declared_actions: dict[RegimeName, tuple[ActionName, ...]] = {}
    regime_to_states: dict[RegimeName, tuple[StateName, ...]] = {}
    regime_to_actions: dict[RegimeName, tuple[ActionName, ...]] = {}

    regime_to_publishes_nested_policy: dict[RegimeName, bool] = {}

    for regime_name, regime in regimes.items():
        regime_to_states[regime_name] = regime.simulation.state_names
        regime_to_actions[regime_name] = regime.simulation.action_names
        regime_to_declared_states[regime_name] = _in_declared_order(
            declared=_declared_public_states(regime),
            published=_public_state_names(regime),
            kind="state",
            regime_name=regime_name,
        )
        regime_to_declared_actions[regime_name] = _in_declared_order(
            declared=regime.declared_action_order,
            published=frozenset(regime.simulation.action_names),
            kind="action",
            regime_name=regime_name,
        )
        regime_to_publishes_nested_policy[regime_name] = (
            regime_name in nested_policy_regimes
        )

    # Extract categories and ordered flags from simulation_output_dtypes
    discrete_categories: dict[str, tuple[CategoryValue, ...]] = {}
    discrete_ordered: dict[str, bool] = {}
    for var_name, dtype in simulation_output_dtypes.items():
        if var_name == "regime_name":
            continue
        discrete_categories[var_name] = tuple(dtype.categories)
        discrete_ordered[var_name] = bool(dtype.ordered)

    # Per-regime discrete categories for correct code→label mapping. The
    # simulation grids include carried pair states, so a discrete pair's
    # output column gets labels like any other discrete state.
    regime_discrete_categories: dict[
        tuple[RegimeName, str], tuple[CategoryValue, ...]
    ] = {}
    for regime_name, regime in regimes.items():
        for var_name, grid in regime.simulation.discrete_grids.items():
            values = grid.values  # noqa: PD011
            regime_discrete_categories[(regime_name, var_name)] = (
                grid.categories if values is None else values
            )

    regime_to_members = {
        regime_name: regime.members for regime_name, regime in regimes.items()
    }
    member_names_to_ids = (
        regimes[regime_names[0]].member_names_to_ids if regime_names else frozendict()
    )

    n_agents = _get_n_agents(raw_results)

    return ResultMetadata(
        regime_names=regime_names,
        state_names=unique_in_order(
            tuple(
                name
                for regime_name in regime_names
                for name in regime_to_declared_states[regime_name]
            )
        ),
        action_names=unique_in_order(
            tuple(
                name
                for regime_name in regime_names
                for name in regime_to_declared_actions[regime_name]
            )
        ),
        n_periods=step_count(ages) // stages_per_period(ages),
        n_agents=n_agents,
        regime_to_states=frozendict(regime_to_states),
        regime_to_actions=frozendict(regime_to_actions),
        regime_to_publishes_nested_policy=frozendict(regime_to_publishes_nested_policy),
        discrete_categories=frozendict(discrete_categories),
        discrete_ordered=frozendict(discrete_ordered),
        regime_discrete_categories=frozendict(regime_discrete_categories),
        regime_to_members=frozendict(regime_to_members),
        member_names_to_ids=member_names_to_ids,
        regime_to_joint_normals=frozendict(
            {name: _output_joint_laws(regime) for name, regime in regimes.items()}
        ),
        randomness=frozendict(randomness),
    )


def _public_state_names(regime: Regime) -> frozenset[StateName]:
    """Name the states a regime publishes: a joint law's states, not its coordinates."""
    names = set(regime.simulation.state_names)
    for group, process in joint_normal_declarations(regime.simulation.grids).items():
        names.difference_update(coordinate_names(group=group, process=process))
        names.update(process.states)
    return frozenset(names)


def _declared_public_states(regime: Regime) -> tuple[StateName, ...]:
    """List a regime's declared states, a joint law's states where it is declared."""
    joint_states = {
        coordinate: process.states
        for group, process in joint_normal_declarations(regime.simulation.grids).items()
        for coordinate in coordinate_names(group=group, process=process)
    }
    return unique_in_order(
        tuple(
            public
            for name in regime.declared_state_order
            for public in joint_states.get(name, (name,))
        )
    )


def _in_declared_order[Name: str](
    *,
    declared: tuple[Name, ...],
    published: frozenset[Name],
    kind: str,
    regime_name: RegimeName,
) -> tuple[Name, ...]:
    """Return the published names in the order the regime declares them.

    Raises:
        ValueError: The regime publishes a name its declared order does not hold.
    """
    undeclared = published.difference(declared)
    if undeclared:
        msg = (
            f"Regime '{regime_name}' publishes the {kind} names {sorted(undeclared)}, "
            f"which its declared {kind} order {declared} does not hold."
        )
        raise ValueError(msg)
    return tuple(name for name in declared if name in published)


def _output_joint_laws(
    regime: Regime,
) -> frozendict[ProcessName, JointNormalIIDProcess]:
    """Capture only the physical laws needed after compiled regimes are released."""
    laws = {}
    for group, process in joint_normal_declarations(regime.simulation.grids).items():
        mean = regime.resolved_fixed_params.get(f"{group}__mean")
        cov = regime.resolved_fixed_params.get(f"{group}__cov")
        laws[group] = replace(
            process,
            mean=tuple(float(value) for value in np.asarray(mean))
            if mean is not None
            else process.mean,
            cov=tuple(tuple(float(value) for value in row) for row in np.asarray(cov))
            if cov is not None
            else process.cov,
        )
    return frozendict(laws)


def _get_n_agents(
    raw_results: frozendict[RegimeName, frozendict[int, PeriodRegimeSimulationData]],
) -> int:
    """Extract number of agents from raw results."""
    counts = {
        len(result.in_regime)
        for regime_results in raw_results.values()
        for result in regime_results.values()
    }
    if not counts:
        return 0
    (n_agents,) = counts
    return n_agents
