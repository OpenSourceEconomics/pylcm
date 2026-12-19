"""Normalize tagged current innovations and gather their original dated rows."""

from dataclasses import dataclass
from typing import Literal

import jax
import numpy as np
import pandas as pd

from _lcm.engine import Regime
from _lcm.shock_overrides import CurrentIIDOverride
from _lcm.simulation.agent_groups import AgentRows, read_only
from _lcm.simulation.composition_actions import query_producing_bindings
from _lcm.time import TimeAxis
from _lcm.typing import (
    ReadOnlyBoolHostArray,
    ReadOnlyHostArray,
    RegimeNamesToIds,
    frozen_host_array,
)
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import InvalidInitialConditionsError, InvalidSimulationInputError
from lcm.shocks import (
    BaseInnovations,
    PhysicalValues,
    ShockName,
    ShockOverride,
    ShockPathsInput,
    SimulationInitialConditionsInput,
)
from lcm.typing import (
    FloatND,
    IntND,
    RegimeName,
    StateName,
    UserInitialConditions,
    UserInitialConditionsInput,
)
lazy from _lcm.simulation.initial_conditions import resolve_initial_periods
lazy from _lcm.simulation.shock_paths import _agent_occupancy

type CurrentIIDOverrideSchema = frozendict[
    ShockName, tuple[Literal["base", "physical"], str]
]


@dataclass(frozen=True, kw_only=True)
class CurrentIIDOverrides:
    """Host-owned call inputs; only gathered cells cross the native boundary."""

    entries: frozendict[ShockName, ShockOverride]
    """Entry-only vectors, with their original scientific tags."""
    paths: frozendict[ShockName, ShockOverride]
    """Common or original-row paths, superseding entry values by name."""
    starts: ReadOnlyHostArray
    """Actual computational entry periods in original caller order."""

    @property
    def schema(self) -> CurrentIIDOverrideSchema:
        """Return array-free tag/dtype identity for exact native prototypes."""
        return frozendict(
            {
                name: (
                    "base" if isinstance(value, BaseInnovations) else "physical",
                    value.values.dtype.str,  # noqa: PD011 - tagged numeric record
                )
                for name, value in (self.entries | self.paths).items()
            }
        )


def split_current_iid_inputs(
    *,
    initial: SimulationInitialConditionsInput | pd.DataFrame,
    paths: ShockPathsInput | None,
    names: frozenset[ShockName],
) -> tuple[
    UserInitialConditionsInput | pd.DataFrame,
    frozendict[ShockName, ShockOverride],
    frozendict[ShockName, ShockOverride],
    frozendict[StateName, jax.Array | np.ndarray],
]:
    """Extract current tags before state encoding, refusing ambiguous raw values.

    A named shock must carry a tag and only a named shock may carry one. Every
    entry refusal is raised before any path refusal.
    """
    entries: frozendict[ShockName, ShockOverride] = frozendict()
    if isinstance(initial, pd.DataFrame):
        if names & set(initial.columns):
            raise InvalidInitialConditionsError(
                "Current-IID entry values require a mapping with BaseInnovations "
                "or PhysicalValues records."
            )
        ordinary = initial
    else:
        entry_errors = tuple(
            f"Current-IID entry {name!r} requires BaseInnovations or PhysicalValues."
            if name in names
            else f"Tagged entry {name!r} is not a named current-IID shock."
            for name in in_message_order(frozenset(initial))
            if (name in names)
            != isinstance(initial[name], BaseInnovations | PhysicalValues)
        )
        if entry_errors:
            raise InvalidInitialConditionsError(format_messages(entry_errors))
        # Past the check, a value carries a tag exactly when it names a shock.
        ordinary = {
            name: value
            for name, value in initial.items()
            if not isinstance(value, BaseInnovations | PhysicalValues)
        }
        entries = frozendict(
            {
                name: value
                for name, value in initial.items()
                if isinstance(value, BaseInnovations | PhysicalValues)
            }
        )
    supplied_paths = paths or frozendict()
    path_errors = tuple(
        f"Current-IID path {name!r} requires BaseInnovations or PhysicalValues."
        if name in names
        else f"Tagged path {name!r} is not a named current-IID shock."
        for name in in_message_order(frozenset(supplied_paths))
        if (name in names)
        != isinstance(supplied_paths[name], BaseInnovations | PhysicalValues)
    )
    if path_errors:
        raise InvalidSimulationInputError(format_messages(path_errors))
    return (
        ordinary,
        entries,
        frozendict(
            {
                name: value
                for name, value in supplied_paths.items()
                if isinstance(value, BaseInnovations | PhysicalValues)
            }
        ),
        frozendict(
            {
                name: value
                for name, value in supplied_paths.items()
                if not isinstance(value, BaseInnovations | PhysicalValues)
            }
        ),
    )


def resolve_current_iid_overrides(  # noqa: C901, PLR0912 - shapes and demanded periods
    *,
    entries: frozendict[ShockName, ShockOverride],
    paths: frozendict[ShockName, ShockOverride],
    initial: UserInitialConditions,
    regimes: frozendict[RegimeName, Regime],
    ages: TimeAxis,
    regime_names_to_ids: RegimeNamesToIds,
) -> CurrentIIDOverrides | None:
    """Validate dated shapes and demanded coverage without uploading full banks."""
    if not entries and not paths:
        return None

    readers = {}
    for regime_name, regime in regimes.items():
        periods = {}
        for period in (
            regime.simulation.programs.decision.keys()
            | regime.simulation.composition_queries.keys()
        ):
            composition_plan = regime.simulation.composition_queries.get(period)
            if composition_plan is not None:
                queries = (
                    ()
                    if composition_plan.full is None
                    else (
                        composition_plan.full,
                        *(
                            composition_plan.participating[name]
                            for name in composition_plan.final_actors
                        ),
                    )
                )
                names = frozenset(
                    shock
                    for query in queries
                    for binding in query_producing_bindings(queries=query).values()
                    for shock in binding.group.shocks
                )
            else:
                draw = regime.simulation.current_iid_draw_plan
                names = frozenset() if draw is None else frozenset(draw.physical_names)
            periods[period] = names
        readers[regime_name] = periods
    consumed = {
        name
        for periods in readers.values()
        for names in periods.values()
        for name in names
    }
    if unused := (entries.keys() | paths.keys()) - consumed:
        raise InvalidSimulationInputError(
            f"Tagged current-IID inputs {sorted(unused)} have no simulation reader."
        )
    if "age" not in initial or "regime_id" not in initial:
        raise InvalidInitialConditionsError(
            "Tagged current-IID inputs require entry time and regime_id."
        )
    count = len(initial["regime_id"])
    _, on_grid = resolve_initial_periods(ages=ages, initial_ages=initial["age"])
    if not np.all(on_grid):
        raise InvalidInitialConditionsError(
            "Current-IID entry times must be on the model clock."
        )
    shape_errors = tuple(
        f"Current-IID {'path' if dated else 'entry'} {name!r} requires shape "
        f"{'(periods,) or (agents, periods)' if dated else '(agents,)'} in original "
        f"row order; got {np.shape(source[name].values)}."
        for source, dated in ((entries, False), (paths, True))
        for name in in_message_order(source)
        if not has_valid_override_shape(
            shape=np.shape(source[name].values), dated=dated, n_rows=count
        )
    )
    if shape_errors:
        raise InvalidSimulationInputError(format_messages(shape_errors))
    normalized_entries, normalized_paths = (
        {
            name: type(item)(values=np.asarray(item.values))
            for name, item in source.items()
        }
        for source in (entries, paths)
    )
    occupancy, starts = _agent_occupancy(
        initial_ages=initial["age"],
        regime_ids=np.asarray(initial["regime_id"]),
        ages=ages,
        regimes=regimes,
        regime_names_to_ids=regime_names_to_ids,
    )
    for name, item in normalized_paths.items():
        values = item.values  # noqa: PD011 - tagged numeric record
        for regime_name, periods in readers.items():
            for period, names in periods.items():
                if (
                    name in names
                    and occupancy[regime_name][:, period].any()
                    and period >= values.shape[-1]
                ):
                    raise InvalidSimulationInputError(
                        f"Current-IID path {name!r} does not cover period {period} "
                        f"in regime {regime_name!r}."
                    )
    return CurrentIIDOverrides(
        entries=frozendict(normalized_entries),
        paths=frozendict(normalized_paths),
        starts=read_only(starts),
    )


def has_valid_override_shape(
    *, shape: tuple[int, ...], dated: bool, n_rows: int
) -> bool:
    """Whether a tagged entry (`dated=False`) or path (`dated=True`) has a valid shape.

    An entry holds one value per original row. A path is a common bank with one value
    per period, or a row-by-period matrix with one row per original row.
    """
    if not dated:
        return shape == (n_rows,)
    return (len(shape) == 1 and shape[0] > 0) or (
        len(shape) == 2  # noqa: PLR2004 - row-by-period path matrix
        and shape[0] == n_rows
        and shape[1] > 0
    )


def gather_current_iid_overrides(
    *,
    bank: CurrentIIDOverrides | None,
    names: frozenset[ShockName],
    period: int,
    agent_slice: slice | AgentRows,
) -> frozendict[ShockName, CurrentIIDOverride]:
    """Gather original rows, repeating the final real row only for inert padding."""
    if bank is None:
        return frozendict({})
    rows = (
        agent_slice.rows
        if isinstance(agent_slice, AgentRows)
        else np.arange(agent_slice.start or 0, agent_slice.stop)
    )
    rows = np.minimum(rows, len(bank.starts) - 1)
    result = {}
    for name in names:
        if name not in bank.entries and name not in bank.paths:
            continue
        if name in bank.paths:
            item = bank.paths[name]
            payload = item.values  # noqa: PD011 - tagged numeric record
            if period < payload.shape[-1]:
                values = (
                    np.full(len(rows), payload[period], dtype=payload.dtype)
                    if payload.ndim == 1
                    else payload[rows, period]
                )
                active = bank.starts[rows] <= period
            else:
                values = np.zeros(len(rows), dtype=payload.dtype)
                active = np.zeros(len(rows), dtype=bool)
        else:
            item = bank.entries[name]
            values = item.values[rows]  # noqa: PD011 - tagged numeric record
            active = bank.starts[rows] == period
        # A host gather is a fresh array; a device gather stays on its device.
        gathered: FloatND | IntND | ReadOnlyHostArray = (
            frozen_host_array(values) if isinstance(values, np.ndarray) else values
        )
        active_rows: ReadOnlyBoolHostArray = frozen_host_array(active)
        result[name] = CurrentIIDOverride(
            kind="base" if isinstance(item, BaseInnovations) else "physical",
            values=gathered,
            active=active_rows,
        )
    return frozendict(result)


def current_iid_override_prototype(
    *,
    schema: CurrentIIDOverrideSchema,
    names: tuple[ShockName, ...],
    n_agents: int,
    sharding: jax.sharding.Sharding,
) -> frozendict[ShockName, CurrentIIDOverride]:
    """Build exact array-free native operands without public input constructors."""
    return frozendict(
        {
            name: CurrentIIDOverride(
                kind=schema[name][0],
                values=jax.ShapeDtypeStruct(
                    (n_agents,), np.dtype(schema[name][1]), sharding=sharding
                ),
                active=jax.ShapeDtypeStruct((n_agents,), np.bool_, sharding=sharding),
            )
            for name in names
            if name in schema
        }
    )
